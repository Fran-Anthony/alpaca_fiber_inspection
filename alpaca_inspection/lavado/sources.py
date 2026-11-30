"""Fuentes intercambiables. El simulador nunca importa ni abre MVSDK."""
from pathlib import Path
import re
import time

import cv2
import numpy as np


class SyntheticBelt:
    description = 'SIMULACIÓN SINTÉTICA (sin YOLO, cámara ni motor)'

    def __init__(self, config):
        self.width, self.height = config['camera']['width'], config['camera']['height']
        self.fps = config['camera']['fps']
        self.index = 0
        self.offset = 0.
        self.speed = 450.
        self.empty = False
        rng = np.random.default_rng(42)
        period = self.height*4
        texture = rng.integers(145, 220, (max(16, period//8), max(16, self.width//8)), dtype=np.uint8)
        texture = cv2.resize(texture, (self.width, period), interpolation=cv2.INTER_LINEAR)
        texture[:, :self.width//10] = 30
        texture[:, -self.width//10:] = 30
        self.texture = texture
        self.objects = [(int(rng.integers(self.width*.15, self.width*.85)),
                         int(rng.integers(30, period-30)), int(rng.integers(0,2))) for _ in range(100)]

    def read(self):
        self.offset += self.speed/self.fps
        rows = (np.arange(self.height)-round(self.offset)) % self.texture.shape[0]
        gray = self.texture[rows].copy()
        if self.empty:
            gray[:] = 30
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        detections = []
        if not self.empty:
            for oid, (x, y, cls) in enumerate(self.objects):
                local_y = (y+round(self.offset)) % self.texture.shape[0]
                if not 12 <= local_y < self.height-12:
                    continue
                w, h = (12,12) if cls == 0 else (12,35)
                box = (x-w/2, local_y-h/2, x+w/2, local_y+h/2)
                cv2.rectangle(frame, (round(box[0]),round(box[1])), (round(box[2]),round(box[3])), (35,45,55), -1)
                # Ejercita asociación Low y desapariciones breves.
                if (self.index+oid) % 31 == 0:
                    continue
                score = .09 if (self.index+oid) % 9 == 0 else .72
                detections.append(dict(bbox_xyxy=box, class_id=cls, score=score))
        timestamp = self.index/self.fps
        self.index += 1
        return frame, timestamp, detections

    def release(self):
        pass


class FileSource:
    def __init__(self, source, fps=15):
        self.path = Path(source)
        self.description = str(self.path)
        self.index, self.fps, self.cap = 0, fps, None
        if self.path.is_dir():
            suffixes = {'.jpg','.jpeg','.png','.bmp','.webp'}
            def natural(path):
                return [int(p) if p.isdigit() else p.lower() for p in re.split(r'(\d+)', str(path))]
            self.images = sorted((p for p in self.path.rglob('*') if p.suffix.lower() in suffixes), key=natural)
            if not self.images:
                raise ValueError('La carpeta no contiene imágenes.')
        else:
            if not self.path.is_file():
                raise ValueError(f'No existe el archivo: {self.path}')
            self.images = None
            self.cap = cv2.VideoCapture(str(self.path))
            if not self.cap.isOpened():
                self.cap.release()
                raise ValueError(f'No se pudo abrir el video: {self.path}')
            detected = self.cap.get(cv2.CAP_PROP_FPS)
            if np.isfinite(detected) and detected > 0:
                self.fps = detected

    def read(self):
        if self.images is not None:
            if self.index >= len(self.images):
                return None
            frame = cv2.imdecode(np.fromfile(self.images[self.index], dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f'Imagen ilegible: {self.images[self.index]}')
        else:
            ok, frame = self.cap.read()
            if not ok:
                return None
        result = frame, self.index/self.fps, None
        self.index += 1
        return result

    def release(self):
        if self.cap is not None:
            self.cap.release()


class CameraSource:
    def __init__(self, config):
        settings = config['camera']
        self.description = f"{settings['backend']}:{settings['source']}"
        self.expected_size = (settings['width'], settings['height'])
        self.validated = False
        if settings['backend'] == 'mindvision':
            from ..mindvision_video import MindVisionCamera
            self.cap = MindVisionCamera(rgb_gain=(142,71,120))
        else:
            from ..camera_control import USBCamera
            self.cap = USBCamera(device=settings['source'], width=settings['width'],
                                 height=settings['height'], fps=settings['fps'])
        try:
            self.cap.open()
        except Exception:
            self.cap.release()
            raise
        self.origin = time.monotonic()

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError('Se perdió la cámara de lavado.')
        if not self.validated:
            if (frame.shape[1], frame.shape[0]) != self.expected_size:
                raise ValueError(f'Resolución recibida {frame.shape[1]}x{frame.shape[0]}; se esperaba {self.expected_size}. Configura el SDK/cámara sin reescalar.')
            self.validated = True
        return frame, time.monotonic()-self.origin, None

    def release(self):
        self.cap.release()


def open_source(config):
    camera = config['camera']
    if camera['backend'] == 'synthetic':
        return SyntheticBelt(config)
    if camera['backend'] in ('video', 'images'):
        return FileSource(camera['source'], camera['fps'])
    return CameraSource(config)
