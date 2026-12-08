"""Diálogo de captura de datos previos por proceso (operario, fibra, calidad)."""

from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from app.config import PROCESS_MODELS


class SessionSetupDialog(QDialog):
    """Solicita datos clave de la sesión y del proceso antes de iniciar."""

    CALIDADES = ["Super Baby", "Baby", "Fleece", "Medium Fleece", "Huarizo", "Corto", "No Aplica"]

    def __init__(self, parent, gestor_procesos, initial_process="escarmenado"):
        super().__init__(parent)
        self.gestor = gestor_procesos
        self.selected_process = initial_process
        self.setWindowTitle("Datos de sesión e inspección por proceso")
        self.setMinimumWidth(430)
        self._build_ui(initial_process)
        self._load_process_data(initial_process)

    def _build_ui(self, initial_process):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        info = QLabel(
            "Ingrese los datos del operario, cantidad y calidad de fibra. "
            "Cada proceso (Escarmenado, Cardado e Hilado) mantiene sus registros e informes por separado."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QFormLayout()
        form.setSpacing(8)

        self.cmb_proceso = QComboBox()
        for key, cfg in PROCESS_MODELS.items():
            self.cmb_proceso.addItem(cfg.get("short_label", cfg["label"]), key)
        idx = self.cmb_proceso.findData(initial_process)
        if idx >= 0:
            self.cmb_proceso.setCurrentIndex(idx)
        self.cmb_proceso.currentIndexChanged.connect(self._on_process_changed)
        form.addRow("Proceso:", self.cmb_proceso)

        self.txt_operario = QLineEdit()
        self.txt_operario.setPlaceholderText("Nombre del operario")
        form.addRow("Operario:", self.txt_operario)

        qty_row = QHBoxLayout()
        self.sp_cantidad = QDoubleSpinBox()
        self.sp_cantidad.setRange(0.0, 100000.0)
        self.sp_cantidad.setDecimals(2)
        self.sp_cantidad.setSingleStep(0.5)
        self.cmb_unidad = QComboBox()
        self.cmb_unidad.addItems(["kg", "g", "lb"])
        qty_row.addWidget(self.sp_cantidad, 2)
        qty_row.addWidget(self.cmb_unidad, 1)
        form.addRow("Cantidad de fibra:", qty_row)

        self.cmb_calidad = QComboBox()
        self.cmb_calidad.addItems(self.CALIDADES)
        self.cmb_calidad.setEditable(True)
        form.addRow("Tipo de calidad:", self.cmb_calidad)

        layout.addLayout(form)

        btn_row = QHBoxLayout()
        self.btn_guardar_continuar = QPushButton("Guardar y continuar")
        self.btn_guardar_continuar.setObjectName("primaryBtn")
        self.btn_omitir = QPushButton("Continuar sin modificar")
        self.btn_guardar_continuar.clicked.connect(self._save_and_accept)
        self.btn_omitir.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_guardar_continuar)
        btn_row.addWidget(self.btn_omitir)
        layout.addLayout(btn_row)

    def _on_process_changed(self):
        pk = self.cmb_proceso.currentData()
        if pk:
            self._load_process_data(pk)

    def _load_process_data(self, process_key):
        p = self.gestor.get(process_key)
        self.txt_operario.setText("" if p.operario == "No especificado" else p.operario)
        self.sp_cantidad.setValue(float(p.cantidad_fibra))
        u_idx = self.cmb_unidad.findText(p.unidad_fibra)
        if u_idx >= 0:
            self.cmb_unidad.setCurrentIndex(u_idx)
        c_idx = self.cmb_calidad.findText(p.calidad_fibra)
        if c_idx >= 0:
            self.cmb_calidad.setCurrentIndex(c_idx)
        else:
            self.cmb_calidad.setCurrentText(p.calidad_fibra)

    def _save_and_accept(self):
        pk = self.cmb_proceso.currentData() or "escarmenado"
        self.gestor.configurar_proceso(
            process_key=pk,
            operario=self.txt_operario.text(),
            cantidad_fibra=self.sp_cantidad.value(),
            unidad_fibra=self.cmb_unidad.currentText(),
            calidad_fibra=self.cmb_calidad.currentText().strip() or "No especificada",
        )
        self.selected_process = pk
        self.accept()
