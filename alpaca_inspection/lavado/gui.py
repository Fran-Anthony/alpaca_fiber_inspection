"""Panel y controlador Qt reutilizados por main_tracking y el simulador local."""
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QFrame, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                             QSpinBox)

from .config import load_config
from .worker import FajaWorker


class FajaPanel(QFrame):
    start_requested = pyqtSignal()
    finish_requested = pyqtSignal()
    reset_requested = pyqtSignal()
    min_hits_changed = pyqtSignal(int)

    def __init__(self, config, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        title = QLabel('Evaluación de Escarmenado / Lavado')
        title.setWordWrap(True)
        layout.addWidget(title)
        self.status = QLabel('ESPERANDO')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.counts = QLabel()
        self.counts.setWordWrap(True)
        layout.addWidget(self.counts)
        self.flow = QLabel()
        self.flow.setWordWrap(True)
        layout.addWidget(self.flow)
        self.model = QLabel('Modelo en espera')
        self.model.setWordWrap(True)
        layout.addWidget(self.model)
        row = QHBoxLayout()
        row.addWidget(QLabel('Valid. (min_hits)'))
        self.min_hits = QSpinBox()
        self.min_hits.setRange(1,10)
        self.min_hits.setValue(config['tracking']['min_hits'])
        self.min_hits.valueChanged.connect(self.min_hits_changed)
        row.addWidget(self.min_hits)
        layout.addLayout(row)
        self.start = QPushButton('Iniciar conteo')
        self.finish = QPushButton('Finalizar y guardar .txt')
        self.reset = QPushButton('Reiniciar')
        for button, signal in ((self.start,self.start_requested), (self.finish,self.finish_requested),
                               (self.reset,self.reset_requested)):
            button.setMinimumHeight(36)
            button.clicked.connect(signal)
            layout.addWidget(button)
        self.report = QLabel('Umbrales operativos provisionales')
        self.report.setWordWrap(True)
        self.report.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.report)
        self.update_state({})
        self.set_counting(False)

    def set_counting(self, counting, pending=False):
        self.start.setEnabled(not counting and not pending)
        self.finish.setEnabled(counting and not pending)
        self.reset.setEnabled(not pending)
        self.min_hits.setEnabled(not counting and not pending)

    def update_state(self, state):
        status = state.get('state','ESPERANDO')
        color = {'APTA':'#3A7D54','OBSERVADA':'#B67923','REPROCESO':'#B03A38'}.get(status,'#666666')
        self.status.setText(('FOTO · ' if state.get('static') else '')+status)
        self.status.setStyleSheet(f'background:{color};color:white;padding:12px;font-size:18px;font-weight:bold;')
        self.counts.setText(f"PARTÍCULAS (únicas): {state.get('particle',0)} · {state.get('d_particle',0):.2f} imp/fr-eq\n"
                            f"PAJILLAS (únicas): {state.get('straw',0)} · {state.get('d_straw',0):.2f} imp/fr-eq")
        self.flow.setText(f"DOI único: {state.get('doi',0):.2f}\nFibra evaluada: {state.get('area',0):.3f} fr-eq\n"
                          f"Cobertura: {state.get('coverage',0):.1%}\n"
                          f"{state.get('fps',0):.1f} FPS de procesamiento / {state.get('ms',0):.1f} ms")
        if state.get('model'):
            self.model.setText(f"{state['model']} · {state.get('tiles',0)} tiles")


class FajaControls:
    """El anfitrión proporciona _display_bgr_frame; nunca se toca el motor."""

    def _init_faja_runtime(self, config=None):
        self.faja_config = config or load_config()
        self.faja_worker = None
        self._faja_counting = False
        self._faja_closing = False
        self._faja_close_ready = False
        self._faja_finish_pending = False
        self._faja_timer = QTimer(self)
        self._faja_timer.timeout.connect(self._poll_faja)
        self._faja_timer.start(60)

    def _build_faja_panel(self):
        self.faja_panel = FajaPanel(self.faja_config)
        self.faja_panel.start_requested.connect(self._start_faja_count)
        self.faja_panel.finish_requested.connect(self._finish_faja_count)
        self.faja_panel.reset_requested.connect(self._reset_faja_count)
        self.faja_panel.min_hits_changed.connect(self._faja_min_hits)
        return self.faja_panel

    def _faja_min_hits(self, value):
        self.faja_config['tracking']['min_hits'] = value
        if self.faja_worker is not None:
            self.faja_worker.command('min_hits',value)

    def _launch_faja(self, *, static_frame=None, counting=False):
        if self.faja_worker is not None:
            return False
        worker = FajaWorker(self.faja_config, static_frame=static_frame,
                            start_counting=counting, parent=self)
        self.faja_worker = worker
        self._faja_counting = counting
        self._faja_finish_pending = False
        if hasattr(self,'btn_test_image'):
            self.btn_test_image.setEnabled(False)
            self.btn_clear_test_image.setEnabled(False)
        worker.notice.connect(lambda kind,data,owner=worker: self._on_faja_notice(owner,kind,data))
        worker.finished.connect(lambda owner=worker: self._on_faja_finished(owner))
        self.faja_panel.set_counting(counting, pending=True)
        self.faja_panel.status.setText('PROCESANDO FOTO…' if static_frame is not None else 'INICIANDO…')
        worker.start()
        return True

    def _start_faja_count(self):
        self.faja_panel.report.setText('Evaluación en curso · umbrales provisionales')
        if self.faja_worker is None:
            if getattr(self,'test_image_bgr',None) is not None:
                self.test_image_bgr = None
            self._launch_faja(counting=True)
            if hasattr(self,'detect_button'):
                self.detect_button.setText('Detener detección')
        else:
            self.faja_worker.command('start')
            self.faja_panel.set_counting(False,pending=True)
        self._faja_counting = True

    def _finish_faja_count(self):
        if self.faja_worker is not None:
            self._faja_finish_pending = True
            self.faja_panel.set_counting(True,pending=True)
            self.faja_worker.command('finish')

    def _reset_faja_count(self):
        if self.faja_worker is not None:
            self._faja_finish_pending = True
            self.faja_panel.set_counting(self._faja_counting,pending=True)
            self.faja_worker.command('reset',self._faja_counting)
        self.faja_panel.update_state({})
        self.faja_panel.report.setText('Evaluación reiniciada')

    def _poll_faja(self):
        if self.faja_worker is None:
            return
        latest = self.faja_worker.take_latest()
        if latest is not None:
            frame, state = latest
            self._display_bgr_frame(frame)
            self.faja_panel.update_state(state)
            self.faja_panel.set_counting(self._faja_counting,pending=self._faja_finish_pending)

    def _on_faja_notice(self, worker, kind, data):
        if worker is not self.faja_worker:
            return
        if kind == 'error':
            self.faja_panel.report.setText(str(data))
            self._faja_finish_pending = False
            self.faja_panel.set_counting(self._faja_counting)
        elif kind == 'report':
            self._poll_faja()
            self._faja_counting = False
            self._faja_finish_pending = False
            self.faja_panel.update_state(data['state'])
            self.faja_panel.set_counting(False)
            self.faja_panel.report.setText(f"Reporte guardado:\n{data['path']}")
        elif kind in ('ready','started','reset'):
            self._faja_finish_pending = False
            self.faja_panel.set_counting(self._faja_counting)

    def _on_faja_finished(self, worker):
        if worker is not self.faja_worker:
            return
        self._poll_faja()
        self.faja_worker = None
        self._faja_counting = False
        self.faja_panel.set_counting(False)
        if hasattr(self,'detect_button'):
            self.detect_button.setText('Iniciar detección')
            self._set_running_visual_state(False)
        if hasattr(self,'btn_test_image'):
            self.btn_test_image.setEnabled(True)
            self.btn_clear_test_image.setEnabled(getattr(self,'test_image_bgr',None) is not None)
        worker.deleteLater()
        if self._faja_closing:
            self._faja_close_ready = True
            self.close()

    def _stop_faja(self):
        if self.faja_worker is not None:
            self._faja_finish_pending = True
            self.faja_panel.set_counting(self._faja_counting,pending=True)
            self.faja_worker.request_stop()

    def _defer_faja_close(self, event):
        if self.faja_worker is not None and not self._faja_close_ready:
            self._faja_closing = True
            self._stop_faja()
            event.ignore()
            return True
        return False
