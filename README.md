# Sistema de Inspección de Fibra de Alpaca

Aplicación Python con PyQt5, OpenCV y YOLO para inspeccionar fibra durante
Escarmenado / Lavado, Cardado e Hilado, con control de motor Arduino / L298N.

## Puntos de entrada

Los archivos de la raíz son lanzadores; la implementación está en
`alpaca_inspection/`.

| Comando | Uso |
| --- | --- |
| `python main_tracking.py` | Aplicación con tracking, métricas y reportes de Lavado; conserva Cardado, geometría y tracking de Hilado y control del motor. |
| `python simulate_lavado.py` | Simulador independiente para laptop; la fuente sintética funciona sin cámara, Arduino, CUDA ni YOLO. |
| `python main_usb_camera.py` | Interfaz modular anterior con detección por fotograma. |
| `python infer_tiling.py --help` | Inferencia por tiles sobre imágenes, video o cámara. |

## Probar en la laptop

Desde la raíz del proyecto, con el entorno virtual activado:

```bash
python -m pip install -r requirements/laptop.txt
python simulate_lavado.py
```

Pulsa **Iniciar conteo**. Puedes variar la velocidad y simular parada, vacío o
reversa. Los reportes se guardan en `runtime/reportes_simulacion/`.

```bash
python simulate_lavado.py --headless --frames 150
```

Para probar videos o secuencias con YOLO real, consulta [la guía de lavado](docs/lavado.md).
En Jetson, usa el entorno NVIDIA / JetPack existente con MVSDK y ejecuta
`python main_tracking.py`; la configuración de captura y detección está en
`configs/dirtiness_config.json`.

## Estructura

```text
alpaca_fiber_inspection/
├── main_tracking.py             # Lanzador de la aplicación con tracking
├── main_usb_camera.py           # Lanzador de la interfaz modular
├── simulate_lavado.py           # Lanzador del simulador local
├── infer_tiling.py              # Lanzador de la CLI de inferencia
├── alpaca_inspection/
│   ├── tracking_gui.py          # Aplicación con tracking de Lavado e Hilado
│   ├── inspection_gui.py        # Interfaz modular anterior
│   ├── lavado/
│   │   ├── config.py           # Carga y validación de parámetros
│   │   ├── tracker.py          # Seguimiento y conteo único
│   │   ├── pipeline.py         # Detector, cobertura y movimiento
│   │   ├── report.py           # Métricas y reportes de sesión
│   │   ├── sources.py          # Cámara, archivos y faja sintética
│   │   ├── worker.py           # Procesamiento en segundo plano
│   │   ├── gui.py              # Panel de evaluación compartido
│   │   ├── simulator.py        # Aplicación local y CLI sin interfaz
│   │   └── calibrate.py        # CLI de calibración de umbrales
│   └── ...                     # Cámara, motor, tiling y calibración compartidos
├── configs/
│   └── dirtiness_config.json    # Configuración editable de Lavado
├── docs/
│   ├── lavado.md               # Uso, simulación, despliegue y calibración
│   ├── interfaz_modular.md     # Guía de main_usb_camera.py y tiling
│   └── contexto_tracking_lavado.md  # Especificación original
├── requirements/
│   └── laptop.txt              # Dependencias del simulador sintético
├── tests/
│   └── lavado/                 # Pruebas offline
├── models/                     # Pesos de las distintas etapas
├── assets/                     # Logos y recursos visuales
├── reference/                  # Implementaciones históricas y herramientas de dataset
│   ├── cardado/
│   ├── camera/
│   └── tiling/
├── runtime/                    # Reportes y datos locales, ignorados por Git
└── requirements.txt            # Dependencias de la aplicación completa
```

## Documentación y utilidades

- [Lavado y simulador](docs/lavado.md): configuración, reportes y pruebas en Jetson.
- [Interfaz modular](docs/interfaz_modular.md): instalación y funciones de la aplicación anterior.
- [Especificación de tracking](docs/contexto_tracking_lavado.md): contexto de diseño original.

La calibración se ejecuta como módulo desde la raíz:

```bash
python -m alpaca_inspection.lavado.calibrate /ruta/fotos --device cpu
```

Las herramientas de dataset conservan su ubicación en `reference/tiling/` y se
ejecutan como módulos, por ejemplo:

```bash
python -m reference.tiling.tiling_fibra_roboflow --help
```

## Verificación offline

```bash
python -m unittest discover -s tests -v
```

No requiere cámara ni Arduino. La fuente sintética valida el flujo del sistema;
la precisión de YOLO y el rendimiento TensorRT requieren pruebas con datos reales.
