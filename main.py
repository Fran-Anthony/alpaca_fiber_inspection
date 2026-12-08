# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "matplotlib>=3.11.2",
#     "numpy>=2.5.5",
#     "opencv-python>=5.1.0.95",
#     "pyqt5>=5.15.11",
#     "pyserial>=3.5",
#     "torch>=2.15.0",
#     "ultralytics>=8.4.218",
# ]
# ///
"""Punto de entrada principal del Sistema de Inspección de Fibra de Alpaca."""

import sys

from app.bootstrap import run_app

if __name__ == "__main__":
    sys.exit(run_app())
