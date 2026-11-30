# Tracking de Escarmenado / Lavado

`main_tracking.py` conserva los flujos de Cardado, la geometría y tracking de
Hilado y los comandos Arduino/L298N. En Escarmenado / Lavado añade:

- Captura, tiling, modelo, warm-up, tracking y escritura de informes en un worker.
  La previsualización usa un buzón de un solo frame y se reduce a 1280 px.
- Tiling RAW 640 × 640 / solape 128, NMS por clase y asociación High/Low.
  Las detecciones Low mantienen tracks, pero no crean objetos nuevos.
- Conteo validado con `min_hits` y memoria espacial de objetos contados para
  recuperar IDs tras pérdidas de detección. La clase se fija al validar el track.
- Cobertura, avance por correlación de fase y densidad por pantalla equivalente
  de fibra. El denominador incluye la fibra visible al inicio y luego la franja
  nueva que entra por el borde de la ROI. Tras un intervalo sin fibra, se inicia
  un paquete nuevo con su área inicial y memoria de IDs independiente; los
  contadores acumulados de la sesión se conservan. No se debe retirar y reponer
  deliberadamente el mismo paquete durante una evaluación.
- Sesiones con **Iniciar conteo**, **Finalizar y guardar .txt** y **Reiniciar**.
  Finalizar congela el resultado mientras continúa la vista previa. Reiniciar
  descarta la sesión actual y comienza otra si se estaba contando. Detener la
  detección, llegar al final de un archivo o cerrar guarda la sesión activa.

La configuración está en `configs/dirtiness_config.json`. Se puede seleccionar otro
archivo con `ALPACA_DIRTINESS_CONFIG=/ruta/config.json`. Las rutas relativas de
pesos y reportes se resuelven desde la raíz del proyecto. Los parámetros se leen
al iniciar la aplicación; `min_hits` se ajusta en el panel fuera de una sesión.
Los umbrales High son `particle=0.10`, `straw=0.15`; el detector conserva cajas
desde `base_conf=0.08` para el tracker. Los valores no cambian el comportamiento
del detector modular existente cuando no se solicita conservar detecciones Low.

Para una foto estática, **Probar imagen…** usa la fusión de tiles de auditoría,
calcula cobertura y DOI instantáneo y muestra `FOTO` en el panel. No inicia una
sesión de tracking ni genera un conteo acumulado.

### Simulador independiente para laptop

No requiere cámara, MVSDK, Arduino, CUDA ni pesos para la fuente sintética:

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements/laptop.txt
python simulate_lavado.py
```

Pulsa **Iniciar conteo**. El deslizador cambia el avance en px/s; **Faja detenida**
mantiene la captura simulada con el material quieto y **Faja vacía** retira la
fibra. La fuente genera textura y detecciones simuladas, incluidos parpadeos y
confianzas Low, y las pasa por el mismo núcleo de tracking, cobertura y reportes
que producción. No mide la precisión de YOLO. La velocidad negativa permite
verificar el estado de reversa.

Los informes de simulación se guardan en `runtime/reportes_simulacion/`, separados
de los de producción. También se puede usar la terminal sin abrir una ventana:

```bash
python simulate_lavado.py --headless --frames 150
python simulate_lavado.py --headless --speed 0 --frames 150
```

Para probar el detector real con videos o secuencias de imágenes, instala
además `ultralytics` y `torchvision` en la laptop (usan CPU si no hay CUDA):

```bash
python -m pip install ultralytics torchvision
python simulate_lavado.py --source /ruta/video.mp4 --device cpu
python simulate_lavado.py --source /ruta/frames --fps 15 --device cpu
python simulate_lavado.py --source /ruta/video.mp4 --device cpu --headless --frames 300
```

La ventana permite abrir videos y carpetas después de detener la fuente actual.
Las imágenes se ordenan de forma natural (`frame2` antes que `frame10`); cada
imagen debe ser un frame consecutivo de la misma toma para evaluar tracking.
Una colección de fotos independientes debe analizarse como fotos estáticas.
Se procesan todos los frames en orden, aunque el equipo tarde más que el tiempo
del video; el avance utiliza timestamps de la fuente. Los controles de velocidad
y vacío solo afectan la fuente sintética. `--weights`, `--config` y `--output`
permiten seleccionar pesos, configuración y carpeta de informes.

### Prueba del compañero en Jetson

Usar el entorno del equipo con PyTorch/torchvision NVIDIA y MVSDK configurados;
evitar reemplazarlos con paquetes de escritorio. Ejecutar:

```bash
python main_tracking.py
```

En el JSON, `camera.backend` acepta `mindvision` (predeterminado), `uvc`, `video`,
`images` o `synthetic`; `camera.source` indica el dispositivo, video o carpeta.
Para MindVision se usa la cámara industrial; se verifica la resolución realmente
recibida contra 2448 × 2048, sin reescalar. Las otras etapas conservan su captura
USB de 800 × 600. Una ROI debe estar dentro del frame y medir al menos 640 × 640.

Por defecto se usa `models/bestS.pt`, el checkpoint de tiling actual. Puede
cambiarse mediante `detection.weights`. Si existe un `.engine` con el mismo nombre
se intenta primero, con fallback a `.pt` ante incompatibilidad. Compilar el motor
**en la Jetson destino**, por ejemplo con batch 4 para limitar memoria:

```bash
yolo export model=models/bestS.pt format=engine imgsz=640 half=True batch=4 device=0
```

El detector divide los tiles en lotes y rellena el último lote si el motor tiene
batch fijo. `detection.batch_size` permite ajustar memoria/rendimiento. Hay que
medir FPS, estabilidad del tracking y respuesta del control de motor en ese equipo.

### Interpretación y calibración

El DOI es un **índice óptico operativo propio**, no una certificación IWTO/USDA ni
una medida por masa. Los umbrales del semáforo son provisionales y requieren
validación textil. Mantener óptica, iluminación y ROI al comparar evaluaciones:
una pantalla equivalente depende del área de la ROI. La cobertura presupone fibra
más clara que la faja. En modo Otsu, `fixed_luma_threshold` también actúa como piso
de luminosidad para evitar clasificar una faja oscura uniforme como fibra.

Una sesión sin fibra termina como **SIN MUESTRA**. Si se pierde la estimación de
movimiento con fibra presente se marca **MEDICIÓN INCOMPLETA**; no se emite un
veredicto de aptitud. Una reversa sostenida exige reiniciar la medición para evitar
evaluar repetidamente el mismo material. La memoria de IDs reduce duplicados,
pero su exactitud debe comprobarse con videos anotados y velocidades reales.

Proponer percentiles desde fotos representativas (sin modificar el JSON por
defecto), y aplicar solo tras revisar la propuesta:

```bash
python -m alpaca_inspection.lavado.calibrate /ruta/fotos --device cpu
python -m alpaca_inspection.lavado.calibrate /ruta/fotos --device cpu --write
```

Las pruebas offline no requieren cámara ni YOLO:

```bash
python -m unittest discover -s tests -v
```


## Archivos relacionados

- `alpaca_inspection/tracking_gui.py`: interfaz de producción.
- `alpaca_inspection/lavado/`: configuración, tracking, métricas, fuentes, worker, panel y simulación.
- `configs/dirtiness_config.json`: parámetros de la evaluación.
- `tests/lavado/`: pruebas sin periféricos.
- `runtime/reportes_fibra/`: reportes de producción.
- `runtime/reportes_simulacion/`: reportes del simulador.

La [especificación original](contexto_tracking_lavado.md) se conserva como referencia
de diseño; los nombres y rutas operativos son los de esta guía.
