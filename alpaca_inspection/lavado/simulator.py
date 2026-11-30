#!/usr/bin/env python3
"""Simulador local de lavado. Por defecto no usa cámara, Arduino ni YOLO."""
import argparse
import copy
from pathlib import Path
import os
import sys

from .config import load_config, validate_config


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', help='Video o carpeta de frames ordenados. Omitir para faja sintética.')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--weights', help='Checkpoint para video/fotos; nunca se usa en modo sintético.')
    parser.add_argument('--device', help='cpu o índice CUDA, por ejemplo 0.')
    parser.add_argument('--fps', type=float, help='FPS simulados o cadencia de una secuencia de imágenes.')
    parser.add_argument('--speed', type=float, default=450., help='Avance sintético en px/s; 0 detiene la faja.')
    parser.add_argument('--headless', action='store_true', help='Procesar y guardar reporte sin abrir Qt.')
    parser.add_argument('--frames', type=int, default=150, help='Frames máximos en modo headless.')
    parser.add_argument('--output', type=Path, help='Carpeta de reportes; por defecto runtime/reportes_simulacion.')
    return parser.parse_args()


def make_config(args):
    config = copy.deepcopy(load_config(args.config))
    config['camera'].update(backend='images' if args.source and Path(args.source).is_dir() else 'video' if args.source else 'synthetic',
                            source=str(Path(args.source).resolve()) if args.source else 'synthetic')
    if args.fps is not None:
        config['camera']['fps'] = args.fps
    if not args.source:
        config['coverage']['mode'] = 'fixed_threshold'
    if args.weights:
        config['detection']['weights'] = args.weights
    if args.device:
        config['detection']['device'] = args.device
    config['report']['output_dir'] = str(args.output.resolve()) if args.output else 'runtime/reportes_simulacion'
    if args.frames < 1:
        raise ValueError('--frames debe ser positivo.')
    return validate_config(config)


def run_headless(config, args):
    from .sources import open_source
    from .pipeline import FajaPipeline
    source = open_source(config)
    pipeline = FajaPipeline(config, source=source.description)
    if hasattr(source,'speed'):
        source.speed = args.speed
    try:
        if config['camera']['backend'] != 'synthetic':
            pipeline.detector.warmup()
        pipeline.reset(counting=True)
        for _ in range(args.frames):
            sample = source.read()
            if sample is None:
                break
            frame, timestamp, detections = sample
            _, state = pipeline.process(frame,timestamp,detections=detections)
    except KeyboardInterrupt:
        print('Procesamiento interrumpido; guardando evaluación.')
    finally:
        source.release()
        if pipeline.session is not None and pipeline.session.frames:
            path,state = pipeline.finish()
            print(f"{source.description}\n{state['verdict']} | Particle: {state['particle']} | Straw: {state['straw']} | DOI: {state['doi']:.2f} | Área: {state['area']:.3f} fr-eq\nReporte: {path}")


def run_gui(config, args):
    # Mantener el orden Windows de importación para las pruebas con YOLO real.
    if sys.platform == 'win32' and args.source:
        import torch
        import ultralytics
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QImage, QPixmap
    from PyQt5.QtWidgets import (QApplication,QMainWindow,QWidget,QHBoxLayout,QVBoxLayout,
                                 QLabel,QPushButton,QCheckBox,QSlider,QFileDialog,QScrollArea)
    import cv2
    from .gui import FajaControls

    class Simulator(QMainWindow,FajaControls):
        def __init__(self):
            super().__init__()
            self._init_faja_runtime(config)
            self.setWindowTitle('Simulador local · Escarmenado / Lavado')
            self.resize(1250,820)
            self.test_image_bgr = None
            self.real_coverage_mode = load_config(args.config)['coverage']['mode']
            self.pixmap = None
            root = QWidget()
            self.setCentralWidget(root)
            layout = QHBoxLayout(root)
            self.viewer = QLabel('Faja sintética sin cámara, Arduino ni YOLO.\nPulsa Iniciar conteo.')
            self.viewer.setAlignment(Qt.AlignCenter)
            self.viewer.setMinimumSize(480,360)
            layout.addWidget(self.viewer,1)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setMinimumWidth(330)
            scroll.setMaximumWidth(420)
            side = QWidget()
            controls = QVBoxLayout(side)
            self.source_label = QLabel('Fuente: '+('video/secuencia real' if args.source else 'SIMULACIÓN SINTÉTICA · detecciones simuladas'))
            self.source_label.setWordWrap(True)
            controls.addWidget(self.source_label)
            controls.addWidget(self._build_faja_panel())
            preview = QPushButton('Vista previa / detener')
            preview.clicked.connect(self.toggle_preview)
            controls.addWidget(preview)
            choose = QPushButton('Abrir video…')
            choose.clicked.connect(self.choose_video)
            controls.addWidget(choose)
            images = QPushButton('Abrir secuencia de imágenes…')
            images.clicked.connect(self.choose_images)
            controls.addWidget(images)
            synthetic = QPushButton('Usar faja sintética')
            synthetic.clicked.connect(self.choose_synthetic)
            controls.addWidget(synthetic)
            label = QLabel('Velocidad sintética (px/s)')
            controls.addWidget(label)
            self.speed = QSlider(Qt.Horizontal)
            self.speed.setRange(-1500,1500)
            self.speed.setValue(round(args.speed))
            self.speed.valueChanged.connect(self.change_speed)
            controls.addWidget(self.speed)
            self.speed_label = QLabel(str(round(args.speed)))
            controls.addWidget(self.speed_label)
            self.stopped = QCheckBox('Faja detenida (continúa la cámara simulada)')
            self.stopped.toggled.connect(lambda _:self.change_speed(self.speed.value()))
            controls.addWidget(self.stopped)
            self.empty = QCheckBox('Faja vacía')
            self.empty.toggled.connect(lambda value:self.send('empty',value))
            controls.addWidget(self.empty)
            note = QLabel('Los controles de faja actúan solo en la fuente sintética.\nLos videos y secuencias usan YOLO real sobre imágenes nativas (mínimo 640 × 640).\nCada inicio reproduce los archivos desde el comienzo.')
            note.setWordWrap(True)
            controls.addWidget(note)
            controls.addStretch()
            scroll.setWidget(side)
            layout.addWidget(scroll)

        def send(self,name,value):
            if self.faja_worker is not None:
                self.faja_worker.command(name,value)

        def change_speed(self,value):
            self.speed_label.setText(str(value)+' px/s')
            self.send('speed',0 if self.stopped.isChecked() else value)

        def _on_faja_notice(self,worker,kind,data):
            super()._on_faja_notice(worker,kind,data)
            if kind == 'ready':
                self.change_speed(self.speed.value())
                self.send('empty',self.empty.isChecked())

        def toggle_preview(self):
            self._stop_faja() if self.faja_worker is not None else self._launch_faja()

        def choose_video(self):
            if self.faja_worker is not None:
                self.faja_panel.report.setText('Detén la vista previa antes de cambiar de fuente.')
                return
            path,_ = QFileDialog.getOpenFileName(self,'Abrir video','','Videos (*.mp4 *.avi *.mkv *.mov)')
            if path:
                self.set_source('video',path)

        def choose_images(self):
            if self.faja_worker is not None:
                self.faja_panel.report.setText('Detén la vista previa antes de cambiar de fuente.')
                return
            path = QFileDialog.getExistingDirectory(self,'Abrir secuencia de imágenes')
            if path:
                self.set_source('images',path)

        def choose_synthetic(self):
            if self.faja_worker is None:
                self.set_source('synthetic','synthetic')

        def set_source(self,backend,path):
            self.faja_config['camera'].update(backend=backend,source=path)
            self.faja_config['coverage']['mode'] = 'fixed_threshold' if backend == 'synthetic' else self.real_coverage_mode
            self.source_label.setText('SIMULACIÓN SINTÉTICA' if backend == 'synthetic' else path)
            self.faja_panel.update_state({})

        def _display_bgr_frame(self,frame):
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            h,w = rgb.shape[:2]
            image = QImage(rgb.data,w,h,rgb.strides[0],QImage.Format_RGB888).copy()
            self.pixmap = QPixmap.fromImage(image)
            self.viewer.setPixmap(self.pixmap.scaled(self.viewer.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))

        def resizeEvent(self,event):
            super().resizeEvent(event)
            if getattr(self,'pixmap',None) is not None:
                self.viewer.setPixmap(self.pixmap.scaled(self.viewer.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))

        def closeEvent(self,event):
            if self._defer_faja_close(event):
                return
            event.accept()

    app = QApplication(sys.argv[:1])
    window = Simulator()
    window.show()
    # Hook de QA offline: permite verificar la ventana sin periféricos.
    if os.environ.get('ALPACA_SIM_AUTOCLOSE_MS'):
        window._start_faja_count()
        QTimer.singleShot(int(os.environ['ALPACA_SIM_AUTOCLOSE_MS']),window.close)
    return app.exec_()


def main():
    try:
        args = arguments()
        config = make_config(args)
        if args.headless:
            run_headless(config,args)
        else:
            return run_gui(config,args)
    except (ValueError,OSError,ImportError) as exc:
        raise SystemExit(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
