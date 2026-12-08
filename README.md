# Sistema de Inspección de Fibra de Alpaca

Aplicación de escritorio en Python (**PyQt5 + OpenCV + Ultralytics YOLO + Matplotlib + PySerial**) diseñada con una interfaz sobria de consola industrial para la inspección óptica de fibra de alpaca en tiempo real y el control simultáneo de un motor mediante **Arduino / L298N**.



## Instalación y ejecución

### Opción 1: Con `uv` (recomendado)

`main.py` incluye sus dependencias en la cabecera PEP 723 (`# /// script`), por lo que puedes ejecutar directamente:

```bash
uv run main.py
```

O usando explícitamente `requirements.txt`:

```bash
uv run --with-requirements requirements.txt python main.py
```

### Opción 2: Con `pip` tradicional

```bash
pip install -r requirements.txt
python main.py
```

---

## Etapas y modelos

| Etapa | Archivo de pesos | Tipo de tarea | Características |
| :--- | :--- | :--- | :--- |
| **Escarmenado y Lavado** | `models/bestE.pt` | Detección | BBoxes + tracking anti-duplicados (Suciedad / Pajilla) |
| **Cardado (Homogeneidad)** | `models/bestC.pt` | Segmentación | Máscara + 4 métodos de homogeneidad + tracking |
| **Cardado (Imperfecciones)** | `models/bestS.pt` | Detección | BBoxes + tracking (Suciedad / Pajilla) |
| **Hilado** | `models/bestH.pt` | Segmentación | Máscara + tracking + calibración óptica K/D y PnP (Nep / Vellosidad) |
