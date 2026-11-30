# FEATURE_TRACKING_REPORTE_JETSON.md — Tracking en Tiempo Real, Métrica de Suciedad y Reporte `.txt` (Despliegue Jetson)

> **Propósito:** Especificar la implementación de la nueva funcionalidad de **conteo único por tracking en faja en tiempo real**, **normalización por cobertura y avance de fibra** y **generación automática de reporte `.txt`** dentro de la aplicación PyQt5 (`main_tracking.py`), reutilizando el módulo de *tiling* ya implementado según `CONTEXTO_TILING.md`.
>
> **Regla de no regresión:** Mantener completamente intactas las etapas de **Cardado** (Segmentación/Homogeneidad e Imperfecciones), **Hilado** (Calibración PnP + Homografía + Shoelace + `TrackerDefectosHilado`) y el **Control de Motor Arduino/L298N**.

---

## 1. Contexto de Despliegue (Hardware y Cámara)

| Parámetro | Especificación |
| :--- | :--- |
| **Plataforma objetivo** | **NVIDIA Jetson** (Ubuntu Linux / JetPack, CUDA + TensorRT) |
| **Etapa unificada** | **Escarmenado / Lavado** (un solo modelo y flujo para ambas) |
| **Modelo base** | `yolo11n_exp2_aug` (`best.pt` o compilado a `.engine` **en la propia Jetson**) |
| **Resolución de cámara** | **`2448 x 2048` px** (misma cámara industrial usada en la adquisición `FLA_*.png`) |
| **Geometría de tiling** | `tile_size=640`, `overlap=128`, `resize=False`, imágenes **RAW** (sin CLAHE) |
| **Tiles por frame completo** | `5 x 4 = 20` tiles (`xs=[0,512,1024,1536,1808]`, `ys=[0,512,1024,1408]`) |
| **Clases (`nc=2`)** | `0: particle` (BGR Rojo `(0, 0, 255)`), `1: straw` (BGR Azul `(255, 0, 0)`) |
| **Umbrales calibrados** | `base_conf=0.08`, `conf_particle=0.10`, `conf_straw=0.15` (nunca `0.25` ni `0.40` por default) |

### Restricción crítica de cámara en `main_tracking.py`
* Actualmente `USBCamera` en `main_tracking.py` abre a `800x600`, lo cual **rompe el contrato de tiling** (`600 < 640`).
* Para la etapa **Escarmenado / Lavado**, la fuente de captura debe configurarse a **`2448x2048`** (soportando la cámara industrial de 2448×2048 mediante backend configurable: cámara industrial / V4L2-OpenCV, además de **modo video/secuencia de imágenes** para pruebas offline sin cámara física conectada).
* No romper la resolución `800x600` si Cardado o Hilado siguen usando la cámara USB secundaria; gestionar la configuración de cámara por etapa o desde un archivo de configuración externo.

---

## 2. Arquitectura de Rendimiento Obligatoria para NVIDIA Jetson

En una Jetson, inferir `20` tiles de `640x640` por frame dentro del hilo principal de Qt (`QTimer(33)`) congelaría la interfaz y el botón de parada del motor. La implementación **debe** cumplir estas 6 reglas:

1. **Hilo de inferencia desacoplado (Non-blocking UI):**
   * Mover captura + tiling + inferencia + tracking a un `QThread` (o hilo worker con cola de tamaño `1` con política *drop-oldest / latest-frame*).
   * La GUI de PyQt5 solo recibe el frame previsualizable y el diccionario de estado (`signal`) para actualizar contadores, semáforo y visor sin bloquear jamás los botones ni la comunicación serial del motor.
2. **Soporte nativo de TensorRT `.engine` (FP16):**
   * Priorizar carga automática de `.engine` si existe junto al `.pt` (fallback transparente a `.pt` con `half=True`).
   * **Nota de despliegue:** El `.engine` **debe compilarse directamente en la Jetson** (un `.engine` generado en RTX 5080 no es compatible con la arquitectura GPU de la Jetson).
   * Soportar chunking o padding de batch automático si el `.engine` tiene `batch` fijo distinto al número de tiles de la ROI.
3. **ROI configurable antes del tiling:**
   * Soportar `roi: [x1, y1, x2, y2]` en configuración para recortar los bordes laterales vacíos de la faja antes de generar la grilla de tiles (por ejemplo, bajar de 20 tiles a 8–12 tiles duplica los FPS en Jetson sin alterar la escala óptica px/mm).
4. **Deduplicación rápida en GPU durante modo en vivo:**
   * En modo tiempo real (Jetson), usar `torchvision.ops.batched_nms` (o NMS agnóstico opcional) directamente en GPU tras sumar `(x0, y0)`, reservando la fusión `cross_tile_merge` CPU para fotos estáticas / auditoría.
5. **Previsualización reescalada para PyQt5:**
   * Ejecutar detección y tracking sobre el frame completo `2448x2048`, pero **reescalar la copia anotada a máx. `1280 px` de ancho** (con `cv2.INTER_AREA` o `INTER_LINEAR`) antes de convertirla a `QImage`/`QPixmap` para evitar cuellos de botella de CPU en el renderizado Qt.
6. **Warm-up inicial:**
   * Ejecutar 1–2 lotes vacíos al cargar el modelo antes de iniciar el conteo para evitar picos falsos de latencia en los primeros frames.

---

## 3. Diseño del Tracker de Impurezas en Faja (`faja_tracker.py`)

Reutilizar el patrón limpio y autocontenido de `main_tracking.py` (`Kalman2D`, `_hungarian_assignment`, `_bbox_iou`), pero **en espacio de píxeles globales del frame (`2448x2048`)**, sin calibración PnP, sin homografía y sin Shoelace.

### 3.1 Estimación de avance de faja y compensación de movimiento (CRÍTICO en Jetson)
A resoluciones de `2448x2048` en Jetson, los FPS efectivos pueden oscilar entre **5 y 15 FPS**. Si la faja se mueve rápido, una impureza puede desplazarse 60–180 px entre dos frames consecutivos (`IoU = 0`).

* En cada frame `t`:
  1. Reducir el frame (o ROI) a un ancho pequeño (`~320 px`) en escala de grises (`float32`).
  2. Estimar el desplazamiento global de la faja $(\Delta x_{\text{low}}, \Delta y_{\text{low}})$ respecto al frame `t-1` mediante `cv2.phaseCorrelate(prev_gray, curr_gray)` (con ventana Hanning para evitar artefactos de borde; costo `< 1 ms` en CPU).
  3. Escalar $(\Delta x, \Delta y)$ de vuelta a píxeles de la resolución completa (`2448x2048`).
  4. Validar la respuesta de correlación (`response >= 0.15`) y acotar desplazamientos físicamente imposibles; si la correlación no es confiable (ej. faja completamente vacía), usar `(0.0, 0.0)` o el desplazamiento mediano de los tracks emparejados.
* **Compensación en `Kalman2D`:** Sumar $(\Delta x, \Delta y)$ a la posición predicha de cada track activo antes de construir la matriz de costos de `_hungarian_assignment`. Esto mantiene los IDs estables incluso a bajos FPS o al cambiar el PWM del motor.

### 3.2 Asociación en 2 etapas (estilo ByteTrack) contra parpadeo en `conf=0.10`
Como el modelo tiene confianzas comprimidas por omisiones del dataset de entrenamiento, usar un solo umbral provoca parpadeos y doble conteo. Implementar asociación en 2 etapas:

* **Detecciones altas (High):** `particle >= conf_particle` (default `0.10` o `0.12`) y `straw >= conf_straw` (default `0.15`).
* **Detecciones bajas (Low):** `base_conf (0.08) <= conf < umbral_alto`.
* **Paso 1:** Emparejar tracks activos contra detecciones **High** usando `_hungarian_assignment` con costo combinado de distancia compensada de centroides (en píxeles, `max_dist_px` configurable, default `120 px`) e `IoU` de cajas desplazadas. Permitir asociación cross-class solo si `IoU >= 0.50` con penalización de costo.
* **Paso 2:** Los tracks que quedaron sin emparejar en el Paso 1 se intentan emparejar contra detecciones **Low**. **Regla estricta:** las detecciones **Low** solo actualizan tracks existentes para evitar pérdida de ID y **nunca crean tracks nuevos**.
* **Paso 3:** Crear nuevos tracks solo a partir de detecciones **High** no emparejadas. Eliminar tracks con `misses > max_age` (default `max_age = 8`).

### 3.3 Validación de conteo único
* Un track se suma al conteo único **exactamente una vez** cuando alcanza `hits >= min_hits` (default `min_hits = 3`, configurable en UI `1..10`).
* **Por qué `min_hits = 3`:** Filtra automáticamente falsos positivos transitorios (sombras de 1 frame que aparecen a `conf=0.10`) sin sacrificar impurezas reales que cruzan la cámara durante múltiples frames.
* Antes de fijar el conteo único, resolver la clase (`particle` vs `straw`) por **mayoría de votos** acumulados en el track (ponderada por confianza si hay empate).

---

## 4. Métrica de Suciedad Normalizada y Calificación Operativa (`dirtiness_report.py`)

El conteo único bruto por sí solo no indica cuán sucia está la fibra (depende de cuánto tiempo corrió la faja, a qué PWM y cuántos tramos vacíos pasaron). Por ello se combinan **conteo único + cobertura real de fibra + avance de faja**, alineado con estándares ópticos textiles (IWTO-55 / Uster AFIS / USDA HVI):

### 4.1 Máscara rápida de cobertura de fibra ($C_t$)
* Sobre la misma imagen reducida a `~320 px` en escala de grises (o canal `L` / `V` HSV), separar la fibra clara de alpaca del fondo más oscuro de la faja mediante umbral configurable (`fiber_mask_mode`: `"otsu"` o `"fixed_threshold"` con `fiber_min_luma`, más pequeña apertura morfológica para quitar ruido).
* Calcular cobertura $C_t = \frac{\text{píxeles\_fibra}}{\text{píxeles\_ROI}} \in [0, 1]$.
* Si $C_t < C_{\min}$ (default `0.15`), marcar el frame como **`FAJA VACÍA / SIN FLUJO`**:
  * Se contabiliza en el tiempo muerto de faja.
  * No diluye los promedios ni suma área falsa.

### 4.2 Área equivalente de fibra evaluada ($A_{\text{eq}}$) y Densidad Única (`DOI_unico`)
* Sea $L_{\text{eje}}$ la dimensión de la ROI a lo largo del eje de movimiento de la faja (`belt_axis`: `"x"`, `"y"` o `"auto"` usando $\Vert{}\Delta s_t\Vert{}$).
* En cada frame activo ($C_t \ge C_{\min}$):
  * Si hay desplazamiento válido ($\Delta s_t \ge \Delta s_{\min}$, ej. `2.0 px`):
    $$A_{\text{eq}} \mathrel{+}= C_t \cdot \frac{\Delta s_t}{L_{\text{eje}}}$$
  * Si la corrida aún no supera $1.0$ frame-equivalente (p. ej. prueba corta o motor detenido), usar $\max(A_{\text{eq}}, C_{\max})$ como denominador mínimo seguro para evitar explosiones por división cercana a cero.
* **Indicadores principales de la evaluación:**
  * Conteos únicos: $N_{\text{straw}}$, $N_{\text{particle}}$, $N_{\text{total}} = N_{\text{straw}} + N_{\text{particle}}$.
  * Densidades únicas (impurezas únicas por pantalla equivalente de fibra llena):
    $$D_{\text{straw}} = \frac{N_{\text{straw}}}{A_{\text{eq,safe}}}, \qquad D_{\text{particle}} = \frac{N_{\text{particle}}}{A_{\text{eq,safe}}}$$
    $$\text{DOI}_{\text{único}} = \frac{w_p \cdot N_{\text{particle}} + w_s \cdot N_{\text{straw}}}{A_{\text{eq,safe}}}$$
  * **Pesos configurables:** Por defecto `w_particle = 1.0` y `w_straw = 1.0` (conteo puro), dejando `w_straw` editable en JSON (ej. `1.5` o `2.0`) tras validación con el especialista textil del CITE.
* **Indicador auxiliar (respaldo y picos):**
  * Guardar también el `DOI_instantaneo(t) = (w_p * n_p(t) + w_s * n_s(t)) / C_t` por frame activo para calcular **Percentil 90 (`P90`)**, **pico máximo** y registrar los **Top 3 momentos más sucios** (timestamp + conteo + cobertura) en el reporte `.txt`.

### 4.3 Escala de calificación operativa (3 niveles + veto por `straw`)
Orientada a la decisión rápida del operario en planta:

| Estado | Condición | Acción sugerida para el operario |
| :--- | :--- | :--- |
| **`VERDE — APTA`** | $\text{DOI}_{\text{único}} < T_1$ **y** $D_{\text{straw}} < S_1$ | Fibra apta para pasar a la siguiente etapa de transformación. |
| **`AMARILLO — OBSERVADA`** | $(T_1 \le \text{DOI}_{\text{único}} < T_2)$ **o** $(S_1 \le D_{\text{straw}} < S_2)$ *(sin violar Rojo)* | Contaminación moderada; revisar velocidad/parámetros de limpieza. |
| **`ROJO — REPROCESO`** | $\text{DOI}_{\text{único}} \ge T_2$ **o** $D_{\text{straw}} \ge S_2$ | Alta suciedad o exceso de pajilla; recomendar reproceso antes de continuar. |

* **Regla de veto por `straw`:** Aunque las partículas sean bajas, un exceso de pajillas (`D_straw >= S2`) dispara directamente `ROJO — REPROCESO` por su mayor dificultad de eliminación en etapas posteriores.

### 4.4 Archivo de configuración editable (`dirtiness_config.json`)
Cargar todos los umbrales y parámetros desde un JSON externo (con creación automática de valores por defecto si no existe) para que el equipo textil pueda calibrar sin modificar código:

```json
{
  "camera": {
    "width": 2448,
    "height": 2048,
    "fps": 15,
    "roi": null,
    "belt_axis": "auto"
  },
  "detection": {
    "tile_size": 640,
    "overlap": 128,
    "base_conf": 0.08,
    "conf_particle": 0.10,
    "conf_straw": 0.15,
    "nms_iou": 0.45,
    "class_agnostic": false
  },
  "tracking": {
    "min_hits": 3,
    "max_age": 8,
    "max_dist_px": 120.0,
    "min_motion_px": 2.0,
    "phase_corr_min_response": 0.15
  },
  "coverage": {
    "mode": "otsu",
    "fixed_luma_threshold": 110,
    "min_coverage": 0.15
  },
  "scoring": {
    "w_particle": 1.0,
    "w_straw": 1.0,
    "T1_apta": 12.0,
    "T2_reproceso": 25.0,
    "S1_straw_obs": 7.0,
    "S2_straw_reproceso": 15.0,
    "calibrated_note": "Umbrales provisionales; ejecutar script de calibración empírica sobre capturas reales y validar con experto textil."
  },
  "report": {
    "output_dir": "reportes_fibra"
  }
}
```

* **Utilidad recomendada (`calibrate_dirtiness_thresholds.py`):** Script CLI corto que ejecuta el detector *tiled* sobre una carpeta de fotos reales `2448x2048` (`S-*/images/FLA_*.png`), calcula `DOI` y `D_straw` normalizados por cobertura en cada imagen y propone automáticamente `T1 = P40`, `T2 = P75`, `S1 = P40(straw)` y `S2 = P75(straw)` para actualizar `dirtiness_config.json` con base empírica real.

---

## 5. Integración en la Interfaz PyQt5 (`main_tracking.py`)

En la etapa **Escarmenado / Lavado** (reemplazar la etiqueta `"Escarmenado"` por `"Escarmenado / Lavado"` y apuntar su peso a `yolo11n_exp2_aug` / `bestE.engine` o `bestE.pt`):

### 5.1 Panel lateral de control de sesión (estilo consistente con Hilado)
* Reemplazar el antiguo semáforo instantáneo (`count < 5 / <= 20 / > 20`) para esta etapa por un panel dedicado **`faja_panel`** con:
  * **Semáforo operativo grande:** `ESPERANDO` / `FAJA VACÍA` / `APTA` (verde) / `OBSERVADA` (amarillo) / `REPROCESO` (rojo).
  * **Dos tarjetas de conteo único** (igual que `NEPS`/`VELLOSIDADES` en Hilado):
    * `PARTÍCULAS (únicas)` + densidad `D_particle` (`imp/fr-eq`)
    * `PAJILLAS (únicas)` + densidad `D_straw` (`imp/fr-eq`)
  * **Indicadores de flujo:** `DOI único`, `Fibra eval. (fr-eq)`, `Cobertura actual (%)`, `FPS / ms`.
  * **Controles de evaluación por tiempo:**
    * Botón **`Iniciar conteo`** (habilita la acumulación de sesión y registra `start_time`; si la cámara aún no está corriendo, puede avisar o iniciarla).
    * Botón **`Finalizar y guardar .txt`** (cierra la sesión, congela el veredicto final, escribe el archivo `.txt` en `reportes_fibra/` y muestra confirmación con la ruta del reporte).
    * Botón **`Reiniciar`** (limpia tracker y acumuladores sin detener la vista previa de cámara).
    * Control `Valid. (min_hits)` (`QSpinBox`, default `3`).
* **Modo `Probar imagen...` (foto estática):** Seguir soportándolo en esta etapa usando el detector *tiled*, calculando cobertura $C$ y `DOI` instantáneo sobre esa única foto y mostrando el veredicto en el panel (sin requerir tracking ni movimiento).

### 5.2 Overlay en el visor en tiempo real
* Dibujar cajas usando colores estrictos BGR: **`0: particle` = Rojo `(0, 0, 255)`**, **`1: straw` = Azul `(255, 0, 0)`**.
* Mostrar `#ID` pequeño en tracks validados (y gris tenue en tracks aún en validación `hits < min_hits`).
* HUD compacto en esquina superior izquierda (mismo estilo que Hilado):
  * Línea 1: `LAVADO/ESCARMENADO [CONTANDO | ESPERA] | Straw: N | Particle: M | DOI: X.X`
  * Línea 2: `Estado: APTA | Cobertura: XX% | Fibra eval: Y.Y fr-eq | ZZ.Z FPS`

---

## 6. Especificación del Reporte `.txt`

Al presionar **`Finalizar y guardar .txt`** (o al detener el CLI en modo video), generar un archivo plano UTF-8 en `reportes_fibra/reporte_fibra_YYYYMMDD_HHMMSS.txt` con estructura clara y legible por el operario en planta:

```text
======================================================================
REPORTE DE SUCIEDAD DE FIBRA DE ALPACA (ESCARMENADO / LAVADO)
======================================================================
Inicio              : 2026-11-30 14:10:05
Fin                 : 2026-11-30 14:15:05  (Duracion: 05m 00s)
Modelo              : yolo11n_exp2_aug (TensorRT FP16 / PyTorch)
Resolucion / Tiles  : 2448x2048 | 20 tiles (640x640, overlap=128)
Umbrales deteccion  : particle>=0.10 | straw>=0.15 | min_hits=3
----------------------------------------------------------------------
VEREDICTO OPERATIVO : [ AMARILLO - OBSERVADA ]
ACCION SUGERIDA     : Revisar parametros de limpieza; presencia notable de pajilla.
----------------------------------------------------------------------
RESUMEN DE FLUJO EN FAJA
  Frames procesados         : 2410 (FPS promedio: 8.0)
  Frames con fibra (>=15%)  : 2048 (85.0% del tiempo)
  Frames faja vacia (<15%)  :  362 (15.0% del tiempo)
  Cobertura promedio fibra  : 61.4% del encuadre
  Fibra equivalente medida  : 14.8 frames-eq (avance estimado por flujo optico)

CONTEO UNICO Y DENSIDAD NORMALIZADA (TRACKING)
  Total impurezas unicas    : 272
    -> Pajillas (straw)     : 166 unicas  |  11.2 imp/fr-eq (61.0%)
    -> Particulas (particle): 106 unicas  |   7.2 imp/fr-eq (39.0%)
  Indice Global (DOI unico) : 18.4 imp/fr-eq
  DOI instantaneo (P90/Max) : P90 = 26.8  |  Max = 34.0 imp/fr-eq

TRAMOS MAS SUCIOS DETECTADOS (TOP 3)
  1) 14:12:41 -> DOI inst: 34.0 (straw: 12, particle: 8 | cob: 58%)
  2) 14:13:18 -> DOI inst: 29.5 (straw: 11, particle: 6 | cob: 60%)
  3) 14:11:09 -> DOI inst: 26.1 (straw:  9, particle: 5 | cob: 54%)

* Nota tecnica: Indice optico normalizado con umbrales provisionales
  (T1=12.0, T2=25.0, S1=7.0, S2=15.0, w_particle=1.0, w_straw=1.0).
  Editable en dirtiness_config.json sin modificar codigo.
======================================================================
```

---

## 7. Checklist de Pruebas y Criterios de Aceptación

1. **Compilación TensorRT en Jetson:**
   ```bash
   # Ejecutar DIRECTAMENTE EN LA JETSON (ajustar batch al numero de tiles de la ROI; 20 si es 2448x2048 completo)
   yolo export model=best.pt format=engine imgsz=640 half=True batch=20 device=0
   ```
2. **Prueba de motor detenido:** Con la faja quieta frente a la cámara, el conteo único **no debe crecer** con el paso de los segundos y `A_eq` debe permanecer estable.
3. **Prueba de faja vacía:** Sin fibra frente a la cámara ($C_t < 0.15$), el estado debe mostrar `FAJA VACÍA` y no contaminar ni diluir `DOI_unico`.
4. **Prueba de fluidez UI en Jetson:** Durante la detección continua a `2448x2048`, los botones **`Detener motor`**, **`Finalizar y guardar .txt`** y el deslizador PWM deben responder de inmediato sin congelamiento.
5. **Prueba offline reproducible:** Permitir pasar un video `.mp4`/`.avi` o carpeta de frames de `2448x2048` al flujo de tracking + reporte `.txt` para validar todo en escritorio/Jetson antes de montar en la faja real.
6. **No regresión:** Verificar que las pestañas **Cardado**, **Hilado** y los comandos seriales de **Arduino/L298N** siguen funcionando sin cambios.