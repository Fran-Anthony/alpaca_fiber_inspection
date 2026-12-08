"""Widgets reutilizables y utilidades de flujo de salida hacia la GUI."""

import io
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QFrame, QPushButton, QVBoxLayout, QWidget


class CollapsibleSection(QWidget):
    """Sección plegable/minimizable para mantener la interfaz limpia y compacta."""

    def __init__(self, title, expanded=False, parent=None):
        super().__init__(parent)
        self._expanded = bool(expanded)

        main_lay = QVBoxLayout(self)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(4)

        self.toggle_btn = QPushButton()
        self.toggle_btn.setObjectName("collapseBtn")
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(self._expanded)
        self.toggle_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_btn.setMinimumHeight(32)
        self._base_title = title
        self._sync_button_text()
        self.toggle_btn.clicked.connect(self._on_toggled)
        main_lay.addWidget(self.toggle_btn)

        self.content_frame = QFrame()
        self.content_frame.setObjectName("collapsibleContent")
        self.content_layout = QVBoxLayout(self.content_frame)
        self.content_layout.setContentsMargins(8, 7, 8, 7)
        self.content_layout.setSpacing(6)
        self.content_frame.setVisible(self._expanded)
        main_lay.addWidget(self.content_frame)

    def _sync_button_text(self):
        arrow = "▾" if self._expanded else "▸"
        self.toggle_btn.setText(f"{arrow}  {self._base_title}")

    def _on_toggled(self, checked):
        self._expanded = bool(checked)
        self.content_frame.setVisible(self._expanded)
        self._sync_button_text()

    def set_expanded(self, expanded):
        self._expanded = bool(expanded)
        self.toggle_btn.setChecked(self._expanded)
        self.content_frame.setVisible(self._expanded)
        self._sync_button_text()

    def addWidget(self, w, stretch=0):
        self.content_layout.addWidget(w, stretch)

    def addLayout(self, lay):
        self.content_layout.addLayout(lay)


class StreamToLogger(io.TextIOBase):
    """Redirige stdout/stderr al widget de log de la GUI de forma segura."""

    def __init__(self, log_function):
        self.log_function = log_function
        self.line_buffer = ""

    def write(self, text):
        try:
            for char in str(text):
                if char == "\n":
                    if self.line_buffer.strip():
                        self.log_function(self.line_buffer.strip())
                    self.line_buffer = ""
                else:
                    self.line_buffer += char
        except Exception:
            pass
        return len(text)

    def flush(self):
        try:
            if self.line_buffer.strip():
                self.log_function(self.line_buffer.strip())
                self.line_buffer = ""
        except Exception:
            pass
