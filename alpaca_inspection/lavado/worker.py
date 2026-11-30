"""Worker Qt: captura, inferencia y reportes serializados fuera de la GUI."""
import copy
from queue import Queue, Empty
from threading import Event, Lock
from time import monotonic

from PyQt5.QtCore import QThread, pyqtSignal

from .pipeline import FajaPipeline
from .sources import open_source


class FajaWorker(QThread):
    notice = pyqtSignal(str, object)

    def __init__(self, config, *, static_frame=None, start_counting=False, parent=None):
        super().__init__(parent)
        self.config = copy.deepcopy(config)
        self.static_frame = static_frame
        self.start_counting = start_counting
        self.commands = Queue()
        self.stop_event = Event()
        self.latest_lock = Lock()
        self.latest = None

    def command(self, name, value=None):
        self.commands.put((name,value))

    def request_stop(self):
        self.stop_event.set()

    def take_latest(self):
        with self.latest_lock:
            result, self.latest = self.latest, None
        return result

    def _publish(self, frame, state):
        with self.latest_lock:
            self.latest = frame, state  # Mailbox de tamaño 1: latest-frame.

    def run(self):
        source = pipeline = None
        try:
            pipeline = FajaPipeline(self.config)
            if self.static_frame is not None:
                self._publish(*pipeline.process(self.static_frame, 0., static=True))
                return
            if self.config['camera']['backend'] != 'synthetic':
                # Cargar y estabilizar el modelo antes de abrir la cámara y acumular.
                pipeline.detector.warmup()
            if self.stop_event.is_set():
                return
            source = open_source(self.config)
            pipeline.source = source.description
            pipeline.reset(counting=self.start_counting)
            self.notice.emit('ready', source.description)
            while not self.stop_event.is_set():
                cycle_start = monotonic()
                while True:
                    try:
                        name, value = self.commands.get_nowait()
                    except Empty:
                        break
                    if name == 'start':
                        pipeline.reset(counting=True)
                        self.notice.emit('started', None)
                    elif name == 'reset':
                        pipeline.reset(counting=bool(value))
                        self.notice.emit('reset', None)
                    elif name == 'finish':
                        try:
                            path, state = pipeline.finish()
                            self.notice.emit('report', {'path':str(path), 'state':state})
                        except (ValueError, OSError) as exc:
                            self.notice.emit('error', str(exc))
                    elif name == 'min_hits':
                        if pipeline.session is not None and pipeline.session.end_time is None:
                            continue
                        self.config['tracking']['min_hits'] = int(value)
                    elif name == 'speed' and hasattr(source,'speed'):
                        source.speed = float(value)
                    elif name == 'empty' and hasattr(source,'empty'):
                        source.empty = bool(value)
                sample = source.read()
                if sample is None:
                    self.notice.emit('eof', None)
                    break
                frame, timestamp, detections = sample
                canvas, state = pipeline.process(frame, timestamp, detections=detections)
                state['source'] = source.description
                self._publish(canvas, state)
                # Reproducción offline determinista: sin saltar frames ni confundir FPS de CPU con avance.
                if self.config['camera']['backend'] in ('video','images','synthetic'):
                    self.stop_event.wait(max(0., 1/getattr(source,'fps',15)-(monotonic()-cycle_start)))
        except Exception as exc:
            if pipeline is not None and pipeline.session is not None:
                pipeline.session.metadata['error'] = f'{type(exc).__name__}: {exc}'
                pipeline.session.invalid_motion_frames += 1
            self.notice.emit('error', f'{type(exc).__name__}: {exc}')
        finally:
            if source is not None:
                source.release()
            if pipeline is not None and pipeline.session is not None and pipeline.session.end_time is None and pipeline.session.frames:
                try:
                    path, state = pipeline.finish()
                    self.notice.emit('report', {'path':str(path), 'state':state})
                except Exception as exc:
                    self.notice.emit('error', f'No se pudo guardar el reporte: {exc}')
