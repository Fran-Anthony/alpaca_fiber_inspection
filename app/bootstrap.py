"""
Gestión de orden de importaciones dependiente de plataforma y punto de arranque.

- Windows: PyTorch/Ultralytics primero para reducir conflictos de DLL (c10.dll).
- Jetson/Ubuntu: PyQt5 antes de OpenCV/PyTorch para reducir conflictos TLS/OpenGL.
"""

import platform
import sys

try:
    import serial
    SERIAL_IMPORT_ERROR = None
except Exception as e:  # pragma: no cover
    serial = None
    SERIAL_IMPORT_ERROR = e

YOLO = None
YOLO_IMPORT_ERROR = None
torch = None

if platform.system() == "Windows":
    try:
        import torch
        from ultralytics import YOLO
    except Exception as e:  # pragma: no cover
        YOLO_IMPORT_ERROR = e

    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication
    import cv2  # noqa: F401
    import numpy as np  # noqa: F401
else:
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication
    import cv2  # noqa: F401
    import numpy as np  # noqa: F401

    try:
        import torch
        from ultralytics import YOLO
    except Exception as e:  # pragma: no cover
        YOLO_IMPORT_ERROR = e


def run_app():
    """Inicializa Qt con HighDPI y lanza la ventana principal."""
    if hasattr(Qt, "AA_EnableHighDpiScaling"):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, "AA_UseHighDpiPixmaps"):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    from app.ui.main_window import MainWindow

    qt_app = QApplication(sys.argv)
    window = MainWindow()
    window._app_ref = qt_app  # Mantiene referencia explícita en la instancia
    return qt_app.exec_()
