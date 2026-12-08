"""Ventana principal del Sistema de Inspección de Fibra de Alpaca."""

import gc
import os
import sys
import traceback

import cv2
import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import QSize, Qt, QTimer
from PyQt5.QtGui import QImage, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QScroller,
    QScrollerProperties,
    QShortcut,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

# Garantiza orden de importaciones multiplataforma antes de usar YOLO/torch
from app.bootstrap import YOLO, YOLO_IMPORT_ERROR, torch
from app.config import (
    BASE_DIR,
    CARDADO_MODES,
    DEFAULT_COLOR_PARAMS,
    PROCESS_MODELS,
    REPORTS_DIR_NAME,
    SUPPORTED_VIDEO_EXTENSIONS,
    resolve_asset_image_path,
    resolve_model_path,
)
from app.hardware.camera import USBCamera
from app.hardware.motor_controller import ArduinoMotorController
from app.reporting.excel_exporter import escribir_reporte_excel
from app.reporting.process_manager import GestorProcesosIndependiente
from app.ui.dialogs.calibration_dialog import OpticalCalibrationDialog
from app.ui.dialogs.session_dialog import SessionSetupDialog
from app.ui.styles import MAIN_STYLESHEET
from app.ui.widgets import CollapsibleSection, StreamToLogger
from app.utils import (
    bgr_to_hex,
    format_seconds_mmss,
    safe_datetime_now,
    safe_filename_timestamp,
)
from app.vision.drawing import (
    count_detections_by_class,
    draw_custom_predictions,
    draw_tracked_predictions,
)
from app.vision.homogeneity import ServicioHomogeneidad
from app.vision.optical_calibration import SensorOpticoCalibracion
from app.vision.tracking import (
    TrackerUniversalProceso,
    extraer_detecciones_para_tracking,
)


class MainWindow(QMainWindow):
    """Ventana principal responsiva y táctil de inspección de fibra de alpaca."""

    def __init__(self):
        super().__init__()

        self.base_dir = str(BASE_DIR)

        self.params = DEFAULT_COLOR_PARAMS.copy()
        self.color_fix_enabled = bool(self.params.get("color_fix_enabled", True))

        # --- Gestor aislado por proceso y estado de cierre de sesión ---
        self.gestor_procesos = GestorProcesosIndependiente()
        self.session_finalized = False
        self.session_finalized_at = ""

        # --- Trackers independientes anti-duplicados por proceso ---
        self.trackers_por_proceso = {
            "escarmenado": TrackerUniversalProceso(
                min_hits=4, max_age=45, max_dist_px=260.0, reid_memory_frames=180
            ),
            "cardado": TrackerUniversalProceso(
                min_hits=3, max_age=32, max_dist_px=190.0, reid_memory_frames=120
            ),
            "hilado": TrackerUniversalProceso(
                min_hits=2, max_age=20, max_dist_px=140.0, reid_memory_frames=75
            ),
        }

        # --- Estado de Modelo (carga bajo demanda) ---
        self.model = None
        self.current_stage_key = None
        self.current_cardado_mode = "segmentacion"
        self.loaded_model_key = None
        self.loaded_cardado_mode = None
        self.loaded_model_id = None
        self.infer_conf = 0.60
        self.infer_imgsz = 1280
        self.homogeneity_service = ServicioHomogeneidad()
        self.optico_sensor = SensorOpticoCalibracion(self.base_dir)
        self.last_raw_frame = None

        # --- Estado temporal para pruebas con imágenes ---
        self.test_image_bgr = None
        self.test_image_path = None
        self.last_rendered_pixmap = None

        # --- Estado para análisis de video con contador de tiempo y control de velocidad ---
        self.video_cap = None
        self.video_path = None
        self.video_fps = 25.0
        self.video_total_frames = 0
        self.video_duration_sec = 0.0
        self.video_frame_idx = 0
        self.video_speed = 1.0
        self.video_paused = False

        # --- Estado responsivo y panel plegable ---
        self._layout_mode = None
        self._sidebar_visible = True
        self._saved_sidebar_width = 335
        self.logo_left_pixmap = None
        self.logo_right_pixmap = None

        self.setWindowTitle("Sistema de Inspección de Fibra de Alpaca")
        self.setMinimumSize(640, 420)
        self.setAttribute(Qt.WA_AcceptTouchEvents, True)

        # --- Controlador de motor Arduino/L298N ---
        self.motor_controller = ArduinoMotorController()

        self._init_ui()
        self._enable_touch_scrolling()
        self._apply_styles()

        self.fullscreen_shortcut = QShortcut(QKeySequence("F11"), self)
        self.fullscreen_shortcut.activated.connect(self._toggle_fullscreen)
        self.sidebar_shortcut = QShortcut(QKeySequence("Ctrl+B"), self)
        self.sidebar_shortcut.activated.connect(self._toggle_sidebar)

        self.cap = None

        self.motor_serial_timer = QTimer(self)
        self.motor_serial_timer.timeout.connect(self._read_motor_serial)
        self.motor_serial_timer.start(50)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        self.video_timer = QTimer(self)
        self.video_timer.timeout.connect(self._update_video_frame)

        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        sys.stdout = StreamToLogger(self.log)
        sys.stderr = StreamToLogger(self.log)

        self.select_process_stage("escarmenado", load_now=False)
        self._sync_export_buttons_state()
        self._configure_initial_window_geometry()
        QTimer.singleShot(120, self._prompt_initial_session_data)

    # ------------------------------------------------------------------
    # PROPIEDADES DE COMPATIBILIDAD HARDWARE MOTOR
    # ------------------------------------------------------------------
    @property
    def serial_port(self):
        return self.motor_controller.serial_port

    @property
    def motor_speed(self):
        return self.motor_controller.motor_speed

    @motor_speed.setter
    def motor_speed(self, value):
        self.motor_controller.motor_speed = int(value)

    @property
    def motor_running(self):
        return self.motor_controller.motor_running

    @motor_running.setter
    def motor_running(self, value):
        self.motor_controller.motor_running = bool(value)

    @property
    def motor_direction(self):
        return self.motor_controller.motor_direction

    @motor_direction.setter
    def motor_direction(self, value):
        self.motor_controller.motor_direction = value

    # ------------------------------------------------------------------
    # CONSTRUCCIÓN DE INTERFAZ MODULARIZADA
    # ------------------------------------------------------------------
    def _init_ui(self):
        """Inicializa la interfaz clara institucional con exportación exclusiva a Excel (.xlsx)."""
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        main_layout = QVBoxLayout(self.central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self._build_title_bar()

        content_area = QWidget()
        content_area.setObjectName("contentArea")
        self.content_layout = QHBoxLayout(content_area)
        self.content_layout.setContentsMargins(12, 12, 12, 12)
        self.content_layout.setSpacing(0)

        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(10)
        self.main_splitter.splitterMoved.connect(self._on_splitter_moved)

        self.video_label = QLabel(
            "Seleccione una etapa e inicie la detección, analice un video o cargue una imagen"
        )
        self.video_label.setObjectName("videoLabel")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setWordWrap(True)
        self.video_label.setMinimumSize(320, 220)
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.main_splitter.addWidget(self.video_label)

        self.sidebar_scroll = QScrollArea()
        self.sidebar_scroll.setObjectName("sidebarScroll")
        self.sidebar_scroll.setWidgetResizable(True)
        self.sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.sidebar_scroll.setMinimumWidth(250)
        self.sidebar_scroll.setMaximumWidth(460)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        self.sidebar_layout = QVBoxLayout(sidebar)
        self.sidebar_layout.setContentsMargins(14, 14, 14, 14)
        self.sidebar_layout.setSpacing(8)

        self._build_stage_section()
        self._build_media_section()
        self._build_status_and_counts_section()
        self._build_settings_and_analysis_sections()
        self._build_motor_section()
        self._build_report_and_log_sections()

        self.sidebar_layout.addStretch(1)

        self.sidebar_scroll.setWidget(sidebar)
        self.main_splitter.addWidget(self.sidebar_scroll)
        self.main_splitter.setStretchFactor(0, 4)
        self.main_splitter.setStretchFactor(1, 1)

        self.content_layout.addWidget(self.main_splitter, 1)

        main_layout.addWidget(self.title_bar)
        main_layout.addWidget(content_area, 1)

        self.update_status_label(0)
        self.update_gauge_chart(0)
        self._refresh_session_summary_label()
        self._refresh_class_counts_ui()
        self._refresh_report_preview()

    def _build_title_bar(self):
        self.title_bar = QWidget()
        self.title_bar.setObjectName("titleBar")
        self.title_bar_layout = QHBoxLayout(self.title_bar)
        self.title_bar_layout.setContentsMargins(16, 6, 16, 6)
        self.title_bar_layout.setSpacing(10)

        self.logo_left_pixmap = self._load_logo_pixmap("logo_left.png")
        self.logo_right_pixmap = self._load_logo_pixmap("logo_right.png")

        self.logo_left = QLabel()
        self.logo_left.setObjectName("logoBox")
        if self.logo_left_pixmap is None:
            self.logo_left.setText("Logo Izquierdo")

        self.title_label = QLabel("Sistema de Inspección de Fibra de Alpaca")
        self.title_label.setObjectName("titleLabel")
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setWordWrap(True)

        self.logo_right = QLabel()
        self.logo_right.setObjectName("logoBox")
        if self.logo_right_pixmap is None:
            self.logo_right.setText("Logo Derecho")

        self.toggle_fullscreen_btn = QPushButton("⛶")
        self.toggle_fullscreen_btn.setObjectName("fullscreenBtn")
        self.toggle_fullscreen_btn.setFixedSize(38, 32)
        self.toggle_fullscreen_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_fullscreen_btn.setToolTip("Pantalla completa (F11)")
        self.toggle_fullscreen_btn.clicked.connect(self._toggle_fullscreen)

        self.toggle_sidebar_btn = QPushButton("❯")
        self.toggle_sidebar_btn.setObjectName("toggleSidebarBtn")
        self.toggle_sidebar_btn.setFixedSize(44, 32)
        self.toggle_sidebar_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_sidebar_btn.setToolTip("Ocultar panel de configuración (Ctrl+B)")
        self.toggle_sidebar_btn.clicked.connect(self._toggle_sidebar)

        self.title_bar_layout.addWidget(self.logo_left)
        self.title_bar_layout.addStretch(1)
        self.title_bar_layout.addWidget(self.title_label, 2)
        self.title_bar_layout.addStretch(1)
        self.title_bar_layout.addWidget(self.logo_right)
        self.title_bar_layout.addWidget(self.toggle_fullscreen_btn, 0, Qt.AlignVCenter)
        self.title_bar_layout.addWidget(self.toggle_sidebar_btn, 0, Qt.AlignVCenter)

    def _build_stage_section(self):
        stage_row = QHBoxLayout()
        stage_row.setSpacing(5)
        self.stage_buttons = {}
        for key, cfg in PROCESS_MODELS.items():
            btn = QPushButton(cfg["label"])
            btn.setCheckable(True)
            btn.setObjectName("stageBtn")
            btn.setMinimumHeight(38)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda checked, k=key: self.select_process_stage(k, load_now=True))
            self.stage_buttons[key] = btn
            stage_row.addWidget(btn)
        self.sidebar_layout.addLayout(stage_row)

        self.cardado_mode_box = QFrame()
        self.cardado_mode_box.setObjectName("cardadoModeBox")
        cm_lay = QHBoxLayout(self.cardado_mode_box)
        cm_lay.setContentsMargins(8, 5, 8, 5)
        cm_lay.setSpacing(6)
        cm_lbl = QLabel("Modo Cardado:")
        cm_lbl.setObjectName("sectionLabel")
        self.combo_cardado_mode = QComboBox()
        self.combo_cardado_mode.setMinimumHeight(30)
        for mode_key, mode_cfg in CARDADO_MODES.items():
            self.combo_cardado_mode.addItem(mode_cfg["label"], mode_key)
        self.combo_cardado_mode.currentIndexChanged.connect(self._on_cardado_mode_changed)
        cm_lay.addWidget(cm_lbl)
        cm_lay.addWidget(self.combo_cardado_mode, 1)
        self.cardado_mode_box.setVisible(False)
        self.sidebar_layout.addWidget(self.cardado_mode_box)

        session_strip = QHBoxLayout()
        session_strip.setSpacing(6)
        self.session_meta_label = QLabel("Sin datos de sesión")
        self.session_meta_label.setObjectName("monoMuted")
        self.session_meta_label.setWordWrap(True)
        self.btn_edit_session = QPushButton("Datos sesión")
        self.btn_edit_session.setMinimumHeight(30)
        self.btn_edit_session.setCursor(Qt.PointingHandCursor)
        self.btn_edit_session.clicked.connect(self._open_session_dialog)
        session_strip.addWidget(self.session_meta_label, 1)
        session_strip.addWidget(self.btn_edit_session)
        self.sidebar_layout.addLayout(session_strip)

        self.detect_button = QPushButton("Iniciar detección")
        self.detect_button.setObjectName("detectButton")
        self.detect_button.setMinimumHeight(40)
        self.detect_button.setCursor(Qt.PointingHandCursor)
        self.detect_button.clicked.connect(self.start_detection)
        self.sidebar_layout.addWidget(self.detect_button)

    def _build_media_section(self):
        self.sec_media_sources = CollapsibleSection("Grabar / Video / Probar imagen", expanded=False)

        va_top = QHBoxLayout()
        va_top.setSpacing(5)
        self.btn_open_video = QPushButton("Analizar video...")
        self.btn_open_video.setMinimumHeight(32)
        self.btn_open_video.setCursor(Qt.PointingHandCursor)
        self.btn_open_video.clicked.connect(self._open_video_file)

        self.btn_video_pause = QPushButton("Pausar")
        self.btn_video_pause.setMinimumHeight(32)
        self.btn_video_pause.setCursor(Qt.PointingHandCursor)
        self.btn_video_pause.setEnabled(False)
        self.btn_video_pause.clicked.connect(self._toggle_video_pause)

        self.btn_video_stop = QPushButton("Detener")
        self.btn_video_stop.setMinimumHeight(32)
        self.btn_video_stop.setCursor(Qt.PointingHandCursor)
        self.btn_video_stop.setEnabled(False)
        self.btn_video_stop.clicked.connect(self._stop_video_analysis)

        va_top.addWidget(self.btn_open_video, 2)
        va_top.addWidget(self.btn_video_pause, 1)
        va_top.addWidget(self.btn_video_stop, 1)
        self.sec_media_sources.addLayout(va_top)

        self.lbl_video_timer = QLabel("Tiempo video: 00:00 / 00:00")
        self.lbl_video_timer.setObjectName("monoValue")
        self.sec_media_sources.addWidget(self.lbl_video_timer)

        speed_ctrl_row = QHBoxLayout()
        speed_ctrl_row.setSpacing(6)
        sp_lbl = QLabel("Velocidad:")
        sp_lbl.setObjectName("mutedLabel")

        self.combo_video_speed = QComboBox()
        self.combo_video_speed.setMinimumHeight(28)
        for spd in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
            self.combo_video_speed.addItem(f"{spd:.2f}x", spd)
        self.combo_video_speed.setCurrentIndex(3)
        self.combo_video_speed.currentIndexChanged.connect(self._on_video_speed_combo_changed)

        self.slider_video_speed = QSlider(Qt.Horizontal)
        self.slider_video_speed.setRange(10, 300)
        self.slider_video_speed.setValue(100)
        self.slider_video_speed.setMinimumHeight(24)
        self.slider_video_speed.valueChanged.connect(self._on_video_speed_slider_changed)

        self.lbl_video_speed_val = QLabel("1.00x")
        self.lbl_video_speed_val.setObjectName("monoValue")

        speed_ctrl_row.addWidget(sp_lbl)
        speed_ctrl_row.addWidget(self.combo_video_speed)
        speed_ctrl_row.addWidget(self.slider_video_speed, 1)
        speed_ctrl_row.addWidget(self.lbl_video_speed_val)
        self.sec_media_sources.addLayout(speed_ctrl_row)

        self.lbl_video_progress = QLabel("Video (.webm, .mp4, .avi...): sin archivo")
        self.lbl_video_progress.setObjectName("monoMuted")
        self.lbl_video_progress.setWordWrap(True)
        self.sec_media_sources.addWidget(self.lbl_video_progress)

        test_img_row = QHBoxLayout()
        test_img_row.setSpacing(6)
        self.btn_test_image = QPushButton("Probar imagen...")
        self.btn_test_image.setMinimumHeight(34)
        self.btn_test_image.setCursor(Qt.PointingHandCursor)
        self.btn_test_image.clicked.connect(self._open_test_image)

        self.btn_clear_test_image = QPushButton("Limpiar")
        self.btn_clear_test_image.setMinimumHeight(34)
        self.btn_clear_test_image.setCursor(Qt.PointingHandCursor)
        self.btn_clear_test_image.clicked.connect(self._clear_test_image)
        self.btn_clear_test_image.setEnabled(False)

        test_img_row.addWidget(self.btn_test_image, 2)
        test_img_row.addWidget(self.btn_clear_test_image, 1)
        self.sec_media_sources.addLayout(test_img_row)

        self.sidebar_layout.addWidget(self.sec_media_sources)

    def _build_status_and_counts_section(self):
        self.status_label = QLabel("ESPERANDO")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.sidebar_layout.addWidget(self.status_label)

        self.gauge_header_widget = QWidget()
        gauge_header = QHBoxLayout(self.gauge_header_widget)
        gauge_header.setContentsMargins(0, 0, 0, 0)
        self.gauge_value_label = QLabel("0 / 72")
        self.gauge_value_label.setObjectName("monoValue")
        gauge_header.addStretch()
        gauge_header.addWidget(self.gauge_value_label)
        self.sidebar_layout.addWidget(self.gauge_header_widget)

        self.gauge_figure = Figure(figsize=(3.5, 0.45), dpi=100)
        self.gauge_figure.patch.set_facecolor("#FFFFFF")
        self.gauge_canvas = FigureCanvas(self.gauge_figure)
        self.gauge_canvas.setFixedHeight(22)
        self.sidebar_layout.addWidget(self.gauge_canvas)

        self.class_counts_box = QFrame()
        self.class_counts_box.setObjectName("classCountsBox")
        cc_lay = QVBoxLayout(self.class_counts_box)
        cc_lay.setContentsMargins(8, 6, 8, 6)
        cc_lay.setSpacing(5)

        cc_hdr = QHBoxLayout()
        self.class_counts_title = QLabel("Conteo por imperfección")
        self.class_counts_title.setObjectName("sectionLabel")
        self.btn_reset_proc_counts = QPushButton("Reiniciar")
        self.btn_reset_proc_counts.setObjectName("miniBtn")
        self.btn_reset_proc_counts.setCursor(Qt.PointingHandCursor)
        self.btn_reset_proc_counts.clicked.connect(self._reset_current_process_metrics)
        cc_hdr.addWidget(self.class_counts_title)
        cc_hdr.addStretch()
        cc_hdr.addWidget(self.btn_reset_proc_counts)
        cc_lay.addLayout(cc_hdr)

        self.counter_tiles_row = QHBoxLayout()
        self.counter_tiles_row.setSpacing(6)

        self.tile_a = QFrame()
        self.tile_a.setObjectName("counterTileA")
        ta_l = QVBoxLayout(self.tile_a)
        ta_l.setContentsMargins(7, 5, 7, 5)
        ta_l.setSpacing(1)
        self.tile_a_label = QLabel("Suciedad")
        self.tile_a_label.setObjectName("tileLabel")
        self.tile_a_num = QLabel("0")
        self.tile_a_num.setObjectName("tileNum")
        ta_l.addWidget(self.tile_a_label)
        ta_l.addWidget(self.tile_a_num)

        self.tile_b = QFrame()
        self.tile_b.setObjectName("counterTileB")
        tb_l = QVBoxLayout(self.tile_b)
        tb_l.setContentsMargins(7, 5, 7, 5)
        tb_l.setSpacing(1)
        self.tile_b_label = QLabel("Pajilla")
        self.tile_b_label.setObjectName("tileLabel")
        self.tile_b_num = QLabel("0")
        self.tile_b_num.setObjectName("tileNum")
        tb_l.addWidget(self.tile_b_label)
        tb_l.addWidget(self.tile_b_num)

        self.counter_tiles_row.addWidget(self.tile_a, 1)
        self.counter_tiles_row.addWidget(self.tile_b, 1)
        cc_lay.addLayout(self.counter_tiles_row)

        self.sidebar_layout.addWidget(self.class_counts_box)

    def _build_settings_and_analysis_sections(self):
        self.sec_det_settings = CollapsibleSection("Ajustes de detección", expanded=False)
        self.model_info_label = QLabel("Modelo: sin cargar")
        self.model_info_label.setObjectName("monoMuted")
        self.model_info_label.setWordWrap(True)
        self.sec_det_settings.addWidget(self.model_info_label)

        params_row = QHBoxLayout()
        params_row.setSpacing(5)
        conf_lbl = QLabel("Conf.")
        conf_lbl.setObjectName("mutedLabel")

        self.btn_conf_minus = QPushButton("-")
        self.btn_conf_minus.setObjectName("touchStepBtn")
        self.btn_conf_minus.setFixedSize(28, 32)
        self.btn_conf_minus.setCursor(Qt.PointingHandCursor)
        self.btn_conf_minus.clicked.connect(lambda: self._step_conf(-0.05))

        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setDecimals(2)
        self.spin_conf.setValue(self.infer_conf)
        self.spin_conf.setMinimumHeight(32)
        self.spin_conf.setKeyboardTracking(False)
        self.spin_conf.valueChanged.connect(self._on_infer_params_changed)

        self.btn_conf_plus = QPushButton("+")
        self.btn_conf_plus.setObjectName("touchStepBtn")
        self.btn_conf_plus.setFixedSize(28, 32)
        self.btn_conf_plus.setCursor(Qt.PointingHandCursor)
        self.btn_conf_plus.clicked.connect(lambda: self._step_conf(0.05))

        imgsz_lbl = QLabel("Imgsz")
        imgsz_lbl.setObjectName("mutedLabel")
        self.combo_imgsz = QComboBox()
        for sz in [320, 416, 512, 640, 800, 960, 1024, 1280, 1600]:
            self.combo_imgsz.addItem(str(sz), sz)
        self.combo_imgsz.setCurrentText(str(self.infer_imgsz))
        self.combo_imgsz.setMinimumHeight(32)
        self.combo_imgsz.currentIndexChanged.connect(self._on_infer_params_changed)

        params_row.addWidget(conf_lbl)
        params_row.addWidget(self.btn_conf_minus)
        params_row.addWidget(self.spin_conf, 1)
        params_row.addWidget(self.btn_conf_plus)
        params_row.addWidget(imgsz_lbl)
        params_row.addWidget(self.combo_imgsz, 1)
        self.sec_det_settings.addLayout(params_row)
        self.sidebar_layout.addWidget(self.sec_det_settings)

        self.sec_stage_metrics = CollapsibleSection("Análisis de etapa", expanded=False)

        self.escarmenado_panel = QFrame()
        self.escarmenado_panel.setObjectName("stageAnalysisPanel")
        esc_l = QVBoxLayout(self.escarmenado_panel)
        esc_l.setContentsMargins(6, 5, 6, 5)
        esc_l.setSpacing(3)
        self.esc_summary_lbl = QLabel("Escarmenado: Suciedad y Pajilla con tracking único")
        self.esc_summary_lbl.setObjectName("monoValue")
        self.esc_summary_lbl.setWordWrap(True)
        self.esc_track_lbl = QLabel("Activos en cuadro: 0  |  Total trackeados: 0")
        self.esc_track_lbl.setObjectName("monoMuted")
        esc_l.addWidget(self.esc_summary_lbl)
        esc_l.addWidget(self.esc_track_lbl)
        self.sec_stage_metrics.addWidget(self.escarmenado_panel)

        self.homogeneity_panel = QFrame()
        self.homogeneity_panel.setObjectName("homogeneityPanel")
        homog_layout = QVBoxLayout(self.homogeneity_panel)
        homog_layout.setContentsMargins(6, 5, 6, 5)
        homog_layout.setSpacing(3)

        self.homog_votes_label = QLabel("Votos: Alta 0 · Media 0 · Baja 0")
        self.homog_votes_label.setObjectName("monoValue")
        homog_layout.addWidget(self.homog_votes_label)

        self.homog_m1_label = QLabel("M1 Int/Ent: --")
        self.homog_m2_label = QLabel("M2 Perfil:  --")
        self.homog_m3_label = QLabel("M3 GLCM:    --")
        self.homog_m4_label = QLabel("M4 Bloques: --")
        self.cardado_track_lbl = QLabel("Tracking Cardado: 0 activos")
        for lbl in (
            self.homog_m1_label,
            self.homog_m2_label,
            self.homog_m3_label,
            self.homog_m4_label,
            self.cardado_track_lbl,
        ):
            lbl.setObjectName("monoMuted")
            lbl.setWordWrap(True)
            homog_layout.addWidget(lbl)
        self.sec_stage_metrics.addWidget(self.homogeneity_panel)

        self.hilado_panel = QFrame()
        self.hilado_panel.setObjectName("hiladoPanel")
        hilado_layout = QVBoxLayout(self.hilado_panel)
        hilado_layout.setContentsMargins(6, 5, 6, 5)
        hilado_layout.setSpacing(5)

        self.hilado_total_lbl = QLabel("Total únicos: 0  |  Activos: 0")
        self.hilado_total_lbl.setObjectName("monoValue")
        hilado_layout.addWidget(self.hilado_total_lbl)

        self.hilado_recent_lbl = QLabel("Últimos detectados: sin registros")
        self.hilado_recent_lbl.setObjectName("monoMuted")
        self.hilado_recent_lbl.setWordWrap(True)
        hilado_layout.addWidget(self.hilado_recent_lbl)

        track_ctrl_row = QHBoxLayout()
        track_ctrl_row.setSpacing(6)
        self.btn_hilado_reset = QPushButton("Reiniciar conteo")
        self.btn_hilado_reset.setMinimumHeight(30)
        self.btn_hilado_reset.setCursor(Qt.PointingHandCursor)
        self.btn_hilado_reset.clicked.connect(self._reset_current_process_metrics)

        val_lbl = QLabel("Valid.:")
        val_lbl.setObjectName("mutedLabel")
        self.spin_track_min_hits = QSpinBox()
        self.spin_track_min_hits.setRange(1, 10)
        self.spin_track_min_hits.setValue(4)
        self.spin_track_min_hits.setSuffix(" fr")
        self.spin_track_min_hits.setMinimumHeight(30)
        self.spin_track_min_hits.valueChanged.connect(self._on_track_min_hits_changed)

        track_ctrl_row.addWidget(self.btn_hilado_reset, 1)
        track_ctrl_row.addWidget(val_lbl)
        track_ctrl_row.addWidget(self.spin_track_min_hits)
        hilado_layout.addLayout(track_ctrl_row)

        self.chk_hilado_undistort = QCheckBox("Corregir distorsión del lente (K, D)")
        self.chk_hilado_undistort.setChecked(self.optico_sensor.undistort_enabled)
        self.chk_hilado_undistort.toggled.connect(self._on_undistort_toggled)
        hilado_layout.addWidget(self.chk_hilado_undistort)

        self.hilado_calib_status_lbl = QLabel("Óptica: inicial")
        self.hilado_calib_status_lbl.setObjectName("monoMuted")
        self.hilado_calib_status_lbl.setWordWrap(True)
        hilado_layout.addWidget(self.hilado_calib_status_lbl)

        self.btn_hilado_calib = QPushButton("Calibración Óptica / PnP...")
        self.btn_hilado_calib.setMinimumHeight(32)
        self.btn_hilado_calib.setCursor(Qt.PointingHandCursor)
        self.btn_hilado_calib.clicked.connect(self._open_optical_calibration_dialog)
        hilado_layout.addWidget(self.btn_hilado_calib)
        self.sec_stage_metrics.addWidget(self.hilado_panel)

        self.sidebar_layout.addWidget(self.sec_stage_metrics)

    def _build_motor_section(self):
        self.sec_motor = CollapsibleSection("Control de motor", expanded=False)

        port_row = QHBoxLayout()
        port_row.setSpacing(5)
        self.motor_port_combo = QComboBox()
        self.motor_port_combo.setMinimumHeight(32)
        self.motor_refresh_button = QPushButton("Buscar")
        self.motor_refresh_button.setMinimumHeight(32)
        self.motor_connect_button = QPushButton("Conectar")
        self.motor_connect_button.setMinimumHeight(32)
        self.motor_refresh_button.clicked.connect(self._find_motor_ports)
        self.motor_connect_button.clicked.connect(self._toggle_motor_connection)
        port_row.addWidget(self.motor_port_combo, 1)
        port_row.addWidget(self.motor_refresh_button)
        port_row.addWidget(self.motor_connect_button)
        self.sec_motor.addLayout(port_row)

        self.motor_connection_label = QLabel("Arduino: desconectado")
        self.motor_connection_label.setObjectName("mutedLabel")
        self.sec_motor.addWidget(self.motor_connection_label)

        run_row = QHBoxLayout()
        run_row.setSpacing(6)
        self.motor_start_button = QPushButton("Iniciar motor")
        self.motor_stop_button = QPushButton("Detener motor")
        self.motor_start_button.setObjectName("motorActionBtn")
        self.motor_stop_button.setObjectName("motorStopBtn")
        self.motor_start_button.setMinimumHeight(34)
        self.motor_stop_button.setMinimumHeight(34)
        self.motor_start_button.clicked.connect(self._motor_start)
        self.motor_stop_button.clicked.connect(self._motor_stop)
        run_row.addWidget(self.motor_start_button)
        run_row.addWidget(self.motor_stop_button)
        self.sec_motor.addLayout(run_row)

        direction_row = QHBoxLayout()
        direction_row.setSpacing(6)
        self.motor_reverse_button = QPushButton("Reversa")
        self.motor_forward_button = QPushButton("Adelante")
        self.motor_reverse_button.setMinimumHeight(34)
        self.motor_forward_button.setMinimumHeight(34)
        self.motor_reverse_button.clicked.connect(self._motor_reverse)
        self.motor_forward_button.clicked.connect(self._motor_forward)
        direction_row.addWidget(self.motor_reverse_button)
        direction_row.addWidget(self.motor_forward_button)
        self.sec_motor.addLayout(direction_row)

        speed_row = QHBoxLayout()
        speed_title = QLabel("Velocidad")
        speed_title.setObjectName("mutedLabel")
        self.motor_speed_label = QLabel("PWM: 90  |  35 %")
        self.motor_speed_label.setObjectName("monoValue")
        speed_row.addWidget(speed_title)
        speed_row.addStretch()
        speed_row.addWidget(self.motor_speed_label)
        self.sec_motor.addLayout(speed_row)

        self.motor_speed_slider = QSlider(Qt.Horizontal)
        self.motor_speed_slider.setRange(0, 255)
        self.motor_speed_slider.setValue(90)
        self.motor_speed_slider.setMinimumHeight(30)
        self.motor_speed_slider.valueChanged.connect(self._motor_speed_changed)
        self.sec_motor.addWidget(self.motor_speed_slider)

        self.motor_response_label = QLabel("Respuesta Arduino: sin datos")
        self.motor_response_label.setObjectName("monoMuted")
        self.motor_response_label.setWordWrap(True)
        self.sec_motor.addWidget(self.motor_response_label)

        self._find_motor_ports()
        self.sidebar_layout.addWidget(self.sec_motor)

    def _build_report_and_log_sections(self):
        self.btn_finalize_session = QPushButton("Finalizar sesión")
        self.btn_finalize_session.setObjectName("finalizeSessionBtn")
        self.btn_finalize_session.setMinimumHeight(38)
        self.btn_finalize_session.setCursor(Qt.PointingHandCursor)
        self.btn_finalize_session.clicked.connect(self._finalize_session)
        self.sidebar_layout.addWidget(self.btn_finalize_session)

        self.sec_report = CollapsibleSection("Reporte de sesión (Excel)", expanded=True)

        self.export_lock_hint = QLabel("Finalice la sesión para habilitar el guardado en Excel.")
        self.export_lock_hint.setObjectName("monoMuted")
        self.export_lock_hint.setWordWrap(True)
        self.sec_report.addWidget(self.export_lock_hint)

        self.btn_export_excel = QPushButton("Guardar en Excel (.xlsx)")
        self.btn_export_excel.setMinimumHeight(34)
        self.btn_export_excel.setCursor(Qt.PointingHandCursor)
        self.btn_export_excel.clicked.connect(self._export_finalized_report)
        self.sec_report.addWidget(self.btn_export_excel)

        self.report_preview_area = QTextEdit()
        self.report_preview_area.setObjectName("informePreview")
        self.report_preview_area.setReadOnly(True)
        self.report_preview_area.setMinimumHeight(165)
        self.sec_report.addWidget(self.report_preview_area)
        self.sidebar_layout.addWidget(self.sec_report)

        self.sec_log = CollapsibleSection("Registro de eventos", expanded=False)
        self.log_area = QTextEdit()
        self.log_area.setReadOnly(True)
        self.log_area.setMinimumHeight(95)
        self.sec_log.addWidget(self.log_area)
        self.sidebar_layout.addWidget(self.sec_log)

    # ------------------------------------------------------------------
    # SESIÓN, REPORTES Y CONTEOS POR PROCESO
    # ------------------------------------------------------------------
    def _get_current_tracker(self, process_key=None):
        pk = process_key or self.current_stage_key or "escarmenado"
        if pk not in self.trackers_por_proceso:
            self.trackers_por_proceso[pk] = TrackerUniversalProceso(
                min_hits=4, max_age=45, max_dist_px=260.0, reid_memory_frames=180
            )
        return self.trackers_por_proceso[pk]

    def _is_video_running(self):
        return (
            self.video_cap is not None
            and self.video_cap.isOpened()
            and (self.video_timer.isActive() or self.video_paused)
        )

    def _reopen_session_if_needed(self):
        """Reabre la sesión si el usuario modifica datos o inicia una nueva inspección tras finalizar."""
        if self.session_finalized:
            self.session_finalized = False
            self.session_finalized_at = ""
            self._sync_export_buttons_state()
            self._refresh_report_preview()

    def _prompt_initial_session_data(self):
        self._open_session_dialog()

    def _open_session_dialog(self):
        dlg = SessionSetupDialog(
            self, self.gestor_procesos, initial_process=self.current_stage_key or "escarmenado"
        )
        if dlg.exec_() == QDialog.Accepted and getattr(dlg, "selected_process", None):
            self._reopen_session_if_needed()
            if dlg.selected_process != self.current_stage_key:
                self.select_process_stage(dlg.selected_process, load_now=False)
            self._refresh_session_summary_label()
            self._refresh_class_counts_ui()
            self._refresh_report_preview()

    def _refresh_session_summary_label(self):
        pk = self.current_stage_key or "escarmenado"
        p = self.gestor_procesos.get(pk)
        proc_name = PROCESS_MODELS.get(pk, {}).get("short_label", pk)
        suffix = " · FINALIZADA" if self.session_finalized else ""
        self.session_meta_label.setText(
            f"{proc_name} · Op: {p.operario} · {p.cantidad_fibra:.2f}{p.unidad_fibra} · {p.calidad_fibra}{suffix}"
        )

    def _sync_export_buttons_state(self):
        can_export = bool(self.session_finalized)
        self.btn_export_excel.setEnabled(can_export)
        if can_export:
            self.export_lock_hint.setText(
                f"Sesión finalizada ({self.session_finalized_at}). Presione el botón para guardar en Excel."
            )
        else:
            self.export_lock_hint.setText(
                "Finalice la sesión para habilitar el guardado en Excel (.xlsx)."
            )

    def _finalize_session(self):
        """Detiene adquisiciones activas, cierra la sesión y habilita la exportación a Excel."""
        if self.timer.isActive():
            self.timer.stop()
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.detect_button.setText("Iniciar detección")
            self._set_running_visual_state(False)

        if self._is_video_running():
            self._stop_video_analysis(quiet=True)

        self.session_finalized = True
        self.session_finalized_at = safe_datetime_now().strftime("%Y-%m-%d %H:%M:%S")
        for p in self.gestor_procesos.procesos.values():
            p.registrar_evento("Sesión finalizada para generación de reporte Excel.")

        self._sync_export_buttons_state()
        self._refresh_session_summary_label()
        self._refresh_report_preview()
        self.sec_report.set_expanded(True)

        QMessageBox.information(
            self,
            "Sesión finalizada",
            "La sesión ha finalizado. Ahora puede guardar el reporte en Excel (.xlsx).",
        )

    def _export_finalized_report(self):
        """Exporta el reporte de la sesión finalizada únicamente en formato Excel (.xlsx)."""
        if not self.session_finalized:
            QMessageBox.warning(
                self,
                "Sesión activa",
                "Debe presionar 'Finalizar sesión' antes de guardar el informe.",
            )
            return

        try:
            out_dir = os.path.join(self.base_dir, REPORTS_DIR_NAME)
            os.makedirs(out_dir, exist_ok=True)
            ts = safe_filename_timestamp()
            pk = self.current_stage_key or "escarmenado"
            default_name = os.path.join(out_dir, f"reporte_inspeccion_{pk}_{ts}.xlsx")

            chosen_path, _ = QFileDialog.getSaveFileName(
                self,
                "Guardar informe en Excel",
                default_name,
                "Libro de Excel (*.xlsx)",
            )
            if not chosen_path:
                return
            if not chosen_path.lower().endswith(".xlsx"):
                chosen_path += ".xlsx"

            procs = [self.gestor_procesos.get(k) for k in PROCESS_MODELS]
            evs = {k: self.gestor_procesos.get(k).eventos[-40:] for k in PROCESS_MODELS}
            saved_path = escribir_reporte_excel(
                chosen_path, procs, evs, finalized_at=self.session_finalized_at
            )
            self.log(f"Informe Excel guardado correctamente: {saved_path}")
            QMessageBox.information(
                self, "Informe Excel guardado", f"Informe Excel guardado en:\n{saved_path}"
            )
        except Exception as e:
            err_detail = traceback.format_exc()
            self.log(f"Error al guardar informe Excel: {e}")
            QMessageBox.critical(
                self,
                "Error al guardar informe",
                f"No se pudo guardar el archivo Excel:\n{e}\n\n{err_detail}",
            )

    def _reset_current_process_metrics(self):
        pk = self.current_stage_key or "escarmenado"
        self.gestor_procesos.get(pk).reiniciar_metricas()
        self._get_current_tracker(pk).reset()
        self.update_status_label(0)
        self.update_gauge_chart(0)
        self._refresh_class_counts_ui()
        self._refresh_stage_analysis_panel()
        self._refresh_report_preview()

    def _refresh_class_counts_ui(self):
        """Actualiza los cuadros contadores de colores sincronizados con el proceso activo."""
        pk = self.current_stage_key or "escarmenado"
        p = self.gestor_procesos.get(pk)
        cfg = self._get_stage_config(pk)
        proc_label = cfg.get("short_label", pk)
        colors_map = cfg.get("colors", {})

        c0_hex = bgr_to_hex(colors_map.get(0, (48, 59, 198)))
        c1_hex = bgr_to_hex(colors_map.get(1, (55, 142, 46)))
        c0_bg = cfg.get("counter_hex", {}).get("a_bg", "#FDF3F3")
        c0_bd = cfg.get("counter_hex", {}).get("a_bd", "#E5B8B8")
        c1_bg = cfg.get("counter_hex", {}).get("b_bg", "#F2F8F3")
        c1_bd = cfg.get("counter_hex", {}).get("b_bd", "#B7D9BC")

        self.tile_a.setStyleSheet(
            f"background-color: {c0_bg}; border: 1px solid {c0_bd}; border-left: 4px solid {c0_hex}; border-radius: 3px;"
        )
        self.tile_b.setStyleSheet(
            f"background-color: {c1_bg}; border: 1px solid {c1_bd}; border-left: 4px solid {c1_hex}; border-radius: 3px;"
        )

        if pk == "hilado":
            self.class_counts_title.setText(f"Conteo ({proc_label})")
            self.tile_a_label.setText("Nep")
            self.tile_b_label.setText("Vellosidad")
            val_a = int(p.conteo_clases.get("Nep", 0))
            val_b = int(p.conteo_clases.get("Vellosidad", 0))
        else:
            self.class_counts_title.setText(f"Conteo por imperfección ({proc_label})")
            self.tile_a_label.setText("Suciedad")
            self.tile_b_label.setText("Pajilla")
            val_a = int(p.conteo_clases.get("Suciedad", 0))
            val_b = int(p.conteo_clases.get("Pajilla", 0))

        self.tile_a_num.setText(str(val_a))
        self.tile_b_num.setText(str(val_b))

    def _refresh_stage_analysis_panel(self, summary=None, resultado_homog=None):
        pk = self.current_stage_key or "escarmenado"
        tr = self._get_current_tracker(pk)
        if summary is None:
            summary = tr.get_summary()

        if pk == "escarmenado":
            c_suc = int(summary["counts"].get("Suciedad", 0))
            c_paj = int(summary["counts"].get("Pajilla", 0))
            self.esc_summary_lbl.setText(f"Escarmenado · Suciedad: {c_suc} | Pajilla: {c_paj}")
            self.esc_track_lbl.setText(
                f"Tracking único: {summary['total_unique']} | Activos en cuadro: {summary['active_in_frame']}"
            )
        elif pk == "cardado":
            self.cardado_track_lbl.setText(
                f"Tracking Cardado: {summary['total_unique']} únicos | {summary['active_in_frame']} activos"
            )
            if resultado_homog is not None:
                self.update_homogeneity_details(resultado_homog)
        elif pk == "hilado":
            neps = int(summary["counts"].get("Nep", 0))
            vell = int(summary["counts"].get("Vellosidad", 0))
            self.hilado_total_lbl.setText(
                f"Nep: {neps} · Vellosidad: {vell} · Activos: {summary['active_in_frame']}"
            )
            recent = summary.get("recent_records", [])
            if recent:
                txt = ", ".join(f"#{r['id']} {r['cls_name']}" for r in recent[:5])
                self.hilado_recent_lbl.setText(f"Últimos contados: {txt}")
            else:
                self.hilado_recent_lbl.setText("Últimos contados: sin registros")
            self._refresh_optical_calib_label()

    def _refresh_report_preview(self):
        if not hasattr(self, "report_preview_area"):
            return
        pk = self.current_stage_key or "escarmenado"
        self.report_preview_area.setPlainText(
            self.gestor_procesos.get(pk).format_boleta_text(
                session_finalized=self.session_finalized,
                finalized_at=self.session_finalized_at,
            )
        )

    # ------------------------------------------------------------------
    # RESPONSIVIDAD, LOGOS Y SCROLL TÁCTIL
    # ------------------------------------------------------------------
    def _enable_touch_scrolling(self):
        try:
            for viewport in (self.sidebar_scroll.viewport(), self.log_area.viewport()):
                viewport.setAttribute(Qt.WA_AcceptTouchEvents, True)
                QScroller.grabGesture(viewport, QScroller.LeftMouseButtonGesture)
                scroller = QScroller.scroller(viewport)
                props = scroller.scrollerProperties()
                props.setScrollMetric(QScrollerProperties.OvershootDragResistanceFactor, 0.35)
                props.setScrollMetric(QScrollerProperties.OvershootScrollDistanceFactor, 0.20)
                props.setScrollMetric(QScrollerProperties.DecelerationFactor, 0.65)
                scroller.setScrollerProperties(props)
        except Exception as e:
            print(f"Aviso: no se pudo activar gesto táctil en scroll: {e}")

    def _toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _toggle_sidebar(self):
        if self._sidebar_visible:
            sizes = self.main_splitter.sizes()
            if len(sizes) == 2 and sizes[1] >= 200:
                self._saved_sidebar_width = sizes[1]
            self.sidebar_scroll.setVisible(False)
            self._sidebar_visible = False
            self.toggle_sidebar_btn.setText("❮")
            self.toggle_sidebar_btn.setToolTip("Mostrar panel de configuración (Ctrl+B)")
        else:
            self.sidebar_scroll.setVisible(True)
            self._sidebar_visible = True
            self.toggle_sidebar_btn.setText("❯")
            self.toggle_sidebar_btn.setToolTip("Ocultar panel de configuración (Ctrl+B)")
            total_w = max(self.main_splitter.width(), self.width() - 24)
            sidebar_w = max(250, min(self._saved_sidebar_width, 460))
            video_w = max(320, total_w - sidebar_w)
            self.main_splitter.setSizes([video_w, sidebar_w])

        QTimer.singleShot(0, self._render_last_pixmap)

    def _configure_initial_window_geometry(self):
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            if avail.width() <= 1366 or avail.height() <= 768:
                self.setGeometry(avail)
                self._apply_responsive_layout(avail.width(), avail.height())
                self.showMaximized()
                return

            w = min(int(avail.width() * 0.90), 1760)
            h = min(int(avail.height() * 0.90), 980)
            x = avail.x() + (avail.width() - w) // 2
            y = avail.y() + (avail.height() - h) // 2
            self.setGeometry(x, y, w, h)
            self._apply_responsive_layout(w, h)
            self.show()
        else:
            self.resize(1280, 720)
            self._apply_responsive_layout(1280, 720)
            self.show()

    def _load_logo_pixmap(self, filename):
        resolved = resolve_asset_image_path(filename, base_dir=self.base_dir)
        if resolved:
            pm = QPixmap(resolved)
            if not pm.isNull():
                return pm
        return None

    def _step_conf(self, delta):
        new_val = round(max(0.05, min(0.95, self.spin_conf.value() + delta)), 2)
        self.spin_conf.setValue(new_val)

    def _on_splitter_moved(self, pos, index):
        if self._sidebar_visible:
            sizes = self.main_splitter.sizes()
            if len(sizes) == 2 and sizes[1] >= 200:
                self._saved_sidebar_width = sizes[1]
        if not self.timer.isActive() and not self.video_timer.isActive():
            self._render_last_pixmap()

    def _apply_responsive_layout(self, width, height):
        if width < 1080 or height < 650:
            mode = "compact"
        elif width < 1480:
            mode = "medium"
        else:
            mode = "large"

        if mode == self._layout_mode:
            return
        self._layout_mode = mode

        if mode == "compact":
            bar_h = 52
            logo_l_size = QSize(100, 32)
            logo_r_size = QSize(90, 32)
            title_px = 13
            margin = 8
            side_margin = 10
            side_spacing = 7
            sidebar_w = 285
            log_min_h = 80
            toggle_size = QSize(42, 34)
            fs_size = QSize(36, 34)
        elif mode == "medium":
            bar_h = 60
            logo_l_size = QSize(170, 44)
            logo_r_size = QSize(155, 44)
            title_px = 16
            margin = 12
            side_margin = 12
            side_spacing = 8
            sidebar_w = 335
            log_min_h = 100
            toggle_size = QSize(44, 32)
            fs_size = QSize(38, 32)
        else:
            bar_h = 74
            logo_l_size = QSize(240, 56)
            logo_r_size = QSize(220, 56)
            title_px = 19
            margin = 16
            side_margin = 15
            side_spacing = 9
            sidebar_w = 380
            log_min_h = 120
            toggle_size = QSize(46, 34)
            fs_size = QSize(40, 34)

        self.title_bar.setFixedHeight(bar_h)
        self.title_bar_layout.setContentsMargins(margin, 4, margin, 4)
        self.title_label.setStyleSheet(
            f"font-size: {title_px}px; font-weight: 700; color: #1F2328; background: transparent;"
        )
        self.toggle_sidebar_btn.setFixedSize(toggle_size)
        self.toggle_fullscreen_btn.setFixedSize(fs_size)

        if self.logo_left_pixmap is not None:
            self.logo_left.setPixmap(
                self.logo_left_pixmap.scaled(logo_l_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
        if self.logo_right_pixmap is not None:
            self.logo_right.setPixmap(
                self.logo_right_pixmap.scaled(logo_r_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )

        self.content_layout.setContentsMargins(margin, margin, margin, margin)
        self.sidebar_layout.setContentsMargins(side_margin, side_margin, side_margin, side_margin)
        self.sidebar_layout.setSpacing(side_spacing)
        self.log_area.setMinimumHeight(log_min_h)
        self._saved_sidebar_width = sidebar_w

        if self._sidebar_visible:
            video_w = max(320, width - sidebar_w - (margin * 2) - 10)
            self.main_splitter.setSizes([video_w, sidebar_w])

    # ------------------------------------------------------------------
    # GESTIÓN DE MODELOS BAJO DEMANDA Y PARÁMETROS DE INFERENCIA
    # ------------------------------------------------------------------
    def _get_stage_config(self, stage_key=None, cardado_mode=None):
        key = stage_key or self.current_stage_key or "escarmenado"
        base_cfg = PROCESS_MODELS.get(key, {})
        if key == "cardado":
            mode = cardado_mode or self.current_cardado_mode or "segmentacion"
            mode_cfg = CARDADO_MODES.get(mode, CARDADO_MODES["segmentacion"])
            merged = {**base_cfg, **mode_cfg}
            merged["colors"] = mode_cfg.get("colors", base_cfg.get("colors", {}))
            merged["counter_hex"] = base_cfg.get("counter_hex", {})
            return merged
        return base_cfg

    def _apply_stage_default_infer_params(self, stage_key=None, cardado_mode=None):
        """
        Aplica automáticamente la confianza e imgsz predeterminados al cambiar de etapa o sub-modo:
        - Escarmenado: conf=0.60, imgsz=1280
        - Cardado Homogeneidad (segmentacion): conf=0.30, imgsz=512
        - Cardado Detección (imperfecciones): conf=0.35, imgsz=1280
        - Hilado: conf=0.45, imgsz=1280
        """
        cfg = self._get_stage_config(stage_key, cardado_mode)
        default_conf = float(cfg.get("default_conf", 0.50))
        default_imgsz = int(cfg.get("default_imgsz", 640))

        self.infer_conf = default_conf
        self.infer_imgsz = default_imgsz

        if hasattr(self, "spin_conf"):
            self.spin_conf.blockSignals(True)
            self.spin_conf.setValue(default_conf)
            self.spin_conf.blockSignals(False)

        if hasattr(self, "combo_imgsz"):
            self.combo_imgsz.blockSignals(True)
            idx = self.combo_imgsz.findData(default_imgsz)
            if idx < 0:
                self.combo_imgsz.addItem(str(default_imgsz), default_imgsz)
                idx = self.combo_imgsz.findData(default_imgsz)
            if idx >= 0:
                self.combo_imgsz.setCurrentIndex(idx)
            self.combo_imgsz.blockSignals(False)

    def _get_model_id(self, stage_key=None, cardado_mode=None):
        key = stage_key or self.current_stage_key or "escarmenado"
        if key == "cardado":
            mode = cardado_mode or self.current_cardado_mode or "segmentacion"
            return f"cardado:{mode}"
        return key

    def _is_homogeneity_mode(self):
        stage_key = self.loaded_model_key or self.current_stage_key
        cardado_mode = (
            self.loaded_cardado_mode if self.loaded_model_key == "cardado" else self.current_cardado_mode
        )
        return stage_key == "cardado" and cardado_mode == "segmentacion"

    def _is_hilado_mode(self):
        stage_key = self.loaded_model_key or self.current_stage_key
        return stage_key == "hilado"

    def _sync_stage_ui_mode(self):
        is_esc = self.current_stage_key == "escarmenado"
        is_cardado = self.current_stage_key == "cardado"
        is_hilado = self.current_stage_key == "hilado"
        is_homog = is_cardado and self.current_cardado_mode == "segmentacion"

        self.cardado_mode_box.setVisible(is_cardado)

        self.escarmenado_panel.setVisible(is_esc)
        self.homogeneity_panel.setVisible(is_cardado)
        self.hilado_panel.setVisible(is_hilado)

        if is_cardado:
            self.sec_stage_metrics.set_expanded(True)

        show_fiber_bar = not is_hilado
        self.status_label.setVisible(show_fiber_bar)
        self.gauge_header_widget.setVisible(show_fiber_bar)
        self.gauge_canvas.setVisible(show_fiber_bar)

        if is_homog:
            self.update_homogeneity_status(None, waiting=True)
            self.update_homogeneity_gauge(None)
            self.update_homogeneity_details(None)
        elif not is_hilado:
            self.update_status_label(0)
            self.update_gauge_chart(0)

        self._refresh_session_summary_label()
        self._refresh_class_counts_ui()
        self._refresh_stage_analysis_panel()
        self._refresh_report_preview()

    def _on_track_min_hits_changed(self, value):
        for tr in self.trackers_por_proceso.values():
            tr.min_hits = max(1, int(value))

    def _on_undistort_toggled(self, checked):
        self.optico_sensor.undistort_enabled = bool(checked)
        self._refresh_optical_calib_label()
        if (
            self.test_image_bgr is not None
            and not self.timer.isActive()
            and not self._is_video_running()
            and self.current_stage_key == "hilado"
        ):
            self._run_test_image_inference()

    def _capture_reference_frame_for_calib(self):
        if self.last_raw_frame is not None:
            return self.last_raw_frame.copy()
        if self.test_image_bgr is not None:
            return self.test_image_bgr.copy()
        if self.video_cap is not None and self.video_cap.isOpened():
            pos = self.video_cap.get(cv2.CAP_PROP_POS_FRAMES)
            ok, frm = self.video_cap.read()
            self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            if ok and frm is not None:
                return frm
        if self.cap is not None and self.cap.isOpened():
            ok, frm = self.cap.read()
            if ok and frm is not None:
                return frm
        return None

    def _open_optical_calibration_dialog(self):
        dlg = OpticalCalibrationDialog(
            self,
            self.optico_sensor,
            capture_frame_cb=self._capture_reference_frame_for_calib,
        )
        if dlg.exec_() == QDialog.Accepted:
            self._refresh_optical_calib_label()
            print("[Óptica] Calibración intrínseca y pose PnP actualizadas.")
            if (
                self.test_image_bgr is not None
                and not self.timer.isActive()
                and not self._is_video_running()
                and self.current_stage_key == "hilado"
            ):
                self._run_test_image_inference()

    def _refresh_optical_calib_label(self):
        if not hasattr(self, "hilado_calib_status_lbl"):
            return
        perp_mm, _ = self.optico_sensor.distancia_trabajo_mm()
        intr_txt = (
            f"K Calib (RMS {self.optico_sensor.intrinsic_rms:.2f}px)"
            if self.optico_sensor.intrinsic_calibrated else "K Inicial"
        )
        pnp_txt = (
            f"PnP ({self.optico_sensor.pnp_rms_px:.2f}px)"
            if self.optico_sensor.pnp_calibrated else "Pose manual"
        )
        self.hilado_calib_status_lbl.setText(f"{intr_txt} | {pnp_txt} | Z={perp_mm:.1f} mm")

    def _resolve_model_path(self, filename):
        return resolve_model_path(filename, base_dir=self.base_dir)

    def select_process_stage(self, stage_key, load_now=True):
        if stage_key not in PROCESS_MODELS:
            return

        self.current_stage_key = stage_key
        for key, btn in self.stage_buttons.items():
            btn.setChecked(key == stage_key)

        self._apply_stage_default_infer_params(
            stage_key,
            self.current_cardado_mode if stage_key == "cardado" else None,
        )

        self._sync_stage_ui_mode()
        cfg = self._get_stage_config(stage_key)
        if not load_now:
            self.model_info_label.setText(
                f"{cfg['filename']} · Conf={self.infer_conf:.2f} · Imgsz={self.infer_imgsz} (en espera)"
            )
            return

        ok = self._ensure_model_loaded(stage_key)
        if ok and self.test_image_bgr is not None and not self.timer.isActive() and not self._is_video_running():
            self._run_test_image_inference()

    def _on_cardado_mode_changed(self):
        mode_key = self.combo_cardado_mode.currentData()
        if not mode_key or mode_key not in CARDADO_MODES:
            return

        self.current_cardado_mode = mode_key
        if self.current_stage_key != "cardado":
            return

        self._apply_stage_default_infer_params("cardado", mode_key)
        self._sync_stage_ui_mode()
        ok = self._ensure_model_loaded("cardado")
        if ok and self.test_image_bgr is not None and not self.timer.isActive() and not self._is_video_running():
            self._run_test_image_inference()

    def _ensure_model_loaded(self, stage_key=None):
        if stage_key is None:
            stage_key = self.current_stage_key or "escarmenado"

        cardado_mode = self.current_cardado_mode if stage_key == "cardado" else None
        target_model_id = self._get_model_id(stage_key, cardado_mode)

        if self.model is not None and self.loaded_model_id == target_model_id:
            return True

        if YOLO is None:
            QMessageBox.critical(
                self,
                "Error de Modelo",
                f"No se pudo importar Ultralytics YOLO.\n{YOLO_IMPORT_ERROR}",
            )
            return False

        cfg = self._get_stage_config(stage_key, cardado_mode)
        was_running_cam = self.timer.isActive()
        was_running_vid = self.video_timer.isActive()
        if was_running_cam:
            self.timer.stop()
        if was_running_vid:
            self.video_timer.stop()

        try:
            model_path = self._resolve_model_path(cfg["filename"])
            self.model_info_label.setText(f"Cargando {cfg['filename']}...")
            QApplication.processEvents()

            if self.model is not None:
                del self.model
                self.model = None
                self.loaded_model_key = None
                self.loaded_cardado_mode = None
                self.loaded_model_id = None
                gc.collect()
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            self.model = YOLO(model_path)
            self.loaded_model_key = stage_key
            self.loaded_cardado_mode = cardado_mode
            self.loaded_model_id = target_model_id
            self.model_info_label.setText(f"{cfg['filename']} · {cfg['desc']}")
            print(
                f"Modelo cargado [{cfg.get('short_label', cfg['label'])}]: {model_path} "
                f"(conf={self.infer_conf:.2f}, imgsz={self.infer_imgsz})"
            )
            return True

        except Exception as e:
            self.model = None
            self.loaded_model_key = None
            self.loaded_cardado_mode = None
            self.loaded_model_id = None
            self.model_info_label.setText(f"Error al cargar {cfg['filename']}")
            QMessageBox.critical(
                self,
                "Error de Modelo",
                f"No se pudo cargar el modelo '{cfg['filename']}'.\n{e}",
            )
            return False

        finally:
            if was_running_cam and self.model is not None:
                self.timer.start(33)
            if was_running_vid and self.model is not None:
                self.video_timer.start(self._compute_video_interval_ms())

    def _on_infer_params_changed(self):
        self.infer_conf = float(self.spin_conf.value())
        self.infer_imgsz = int(self.combo_imgsz.currentData())

        if self.test_image_bgr is not None and not self.timer.isActive() and not self._is_video_running():
            self._run_test_image_inference()

    def _active_stage_config(self):
        key = self.loaded_model_key or self.current_stage_key
        mode = (
            self.loaded_cardado_mode if self.loaded_model_key == "cardado" else self.current_cardado_mode
        )
        return self._get_stage_config(key, mode)

    def _is_segmentation_stage(self):
        return self._active_stage_config().get("task") == "segment"

    def _get_stage_class_names(self, stage_cfg):
        base_names = self.model.names if self.model is not None else {}
        override = stage_cfg.get("class_names_override")
        if not override:
            return base_names

        if isinstance(base_names, dict):
            merged = dict(base_names)
            merged.update(override)
            return merged

        merged = {idx: name for idx, name in enumerate(base_names)}
        merged.update(override)
        return merged

    def _run_inference_on_frame(self, frame, is_static_image=False):
        """
        Ejecuta inferencia YOLO con tracking anti-duplicados en todos los procesos,
        aplica la lógica de homogeneidad/conteo en Cardado y registra en el proceso activo.
        """
        self._reopen_session_if_needed()
        self.last_raw_frame = frame
        active_stage_key = self.loaded_model_key or self.current_stage_key or "escarmenado"

        if self.model is not None:
            stage_cfg = self._active_stage_config()
            class_names = self._get_stage_class_names(stage_cfg)
            stage_label = stage_cfg.get("short_label", stage_cfg.get("label", "Modelo"))

            proc_frame = frame
            if self._is_hilado_mode():
                proc_frame, _ = self.optico_sensor.corregir_distorsion_frame(frame)

            results = self.model(
                proc_frame,
                conf=self.infer_conf,
                imgsz=self.infer_imgsz,
                verbose=False,
            )

            speed = results[0].speed
            tracker = self._get_current_tracker(active_stage_key)

            if is_static_image:
                frame_counts = count_detections_by_class(results, class_names)
                summary = {
                    "counts": frame_counts,
                    "total_unique": int(sum(frame_counts.values())),
                    "active_in_frame": int(sum(frame_counts.values())),
                    "active_tracks": [],
                    "recent_records": [],
                }
                annotated_frame = draw_custom_predictions(
                    proc_frame.copy(),
                    results,
                    class_names,
                    draw_masks=self._is_segmentation_stage(),
                    color_map=stage_cfg.get("colors"),
                )
            else:
                dets = extraer_detecciones_para_tracking(results[0], proc_frame.shape, class_names)
                summary = tracker.update(dets)
                annotated_frame = draw_tracked_predictions(
                    proc_frame,
                    results,
                    summary["active_tracks"],
                    class_names,
                    draw_masks=self._is_segmentation_stage(),
                    color_map=stage_cfg.get("colors"),
                    min_hits=tracker.min_hits,
                    is_static=False,
                )

            resultado_homog = None
            homog_dict = None

            if self._is_homogeneity_mode():
                mascara_640 = self.homogeneity_service.extraer_mascara_yolo(results[0], proc_frame.shape)
                resultado_homog = (
                    self.homogeneity_service.analizar_con_mascara(proc_frame, mascara_640)
                    if mascara_640 is not None
                    else None
                )
                self.update_homogeneity_status(resultado_homog)
                self.update_homogeneity_gauge(resultado_homog)
                estado_txt = self.status_label.text()
                if resultado_homog is not None:
                    homog_dict = {
                        "decision": resultado_homog.decision,
                        "votos_alta": resultado_homog.votos_alta,
                        "votos_media": resultado_homog.votos_media,
                        "votos_baja": resultado_homog.votos_baja,
                        "cv1": resultado_homog.cv1,
                        "entropia1": resultado_homog.entropia1,
                        "cv2": resultado_homog.cv2,
                        "homogeneidad3": resultado_homog.homogeneidad3,
                        "cv4": resultado_homog.cv4,
                    }
            elif not self._is_hilado_mode():
                self.update_status_label(summary["total_unique"])
                self.update_gauge_chart(summary["total_unique"])
                estado_txt = self.status_label.text()
            else:
                estado_txt = "HILADO (FOTO)" if is_static_image else "HILADO ACTIVO"

            self.gestor_procesos.sincronizar_conteo_unico_proceso(
                process_key=active_stage_key,
                counts_by_label=summary["counts"],
                estado_fibra=estado_txt,
                active_in_frame=summary["active_in_frame"],
                homog_dict=homog_dict,
            )

            self._refresh_class_counts_ui()
            self._refresh_stage_analysis_panel(summary=summary, resultado_homog=resultado_homog)

            print(
                f"[{stage_label}] Únicos={summary['total_unique']} | Activos={summary['active_in_frame']} | "
                f"{speed['inference']:.1f}ms inf"
            )
        else:
            annotated_frame = frame.copy()

        self._display_bgr_frame(annotated_frame)

    def _display_bgr_frame(self, bgr_frame):
        rgb_image = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
        self.last_rendered_pixmap = QPixmap.fromImage(qt_image)
        self._render_last_pixmap()

    def _render_last_pixmap(self):
        if self.last_rendered_pixmap is None:
            return
        target = self.video_label.size()
        if target.width() > 10 and target.height() > 10:
            self.video_label.setPixmap(
                self.last_rendered_pixmap.scaled(
                    target,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_responsive_layout(self.width(), self.height())
        if not self.timer.isActive() and not self.video_timer.isActive():
            self._render_last_pixmap()

    # ------------------------------------------------------------------
    # ANÁLISIS DE VIDEO (.WEBM, .MP4, ETC.)
    # ------------------------------------------------------------------
    def _compute_video_interval_ms(self):
        fps = self.video_fps if self.video_fps and self.video_fps > 1.0 else 25.0
        spd = max(0.05, float(self.video_speed))
        eff_fps = fps * spd
        return max(4, int(round(1000.0 / eff_fps)))

    def _update_video_time_labels(self):
        fps = self.video_fps if self.video_fps and self.video_fps > 0.1 else 25.0
        cur_sec = float(self.video_frame_idx) / fps
        tot_sec = self.video_duration_sec if self.video_duration_sec > 0 else (
            float(self.video_total_frames) / fps if self.video_total_frames > 0 else 0.0
        )
        cur_str = format_seconds_mmss(cur_sec)
        tot_str = format_seconds_mmss(tot_sec) if tot_sec > 0 else "--:--"
        self.lbl_video_timer.setText(f"Tiempo video: {cur_str} / {tot_str}")

        if self.video_path:
            base_n = os.path.basename(self.video_path)
            if self.video_total_frames > 0:
                self.lbl_video_progress.setText(
                    f"{base_n} · {cur_str}/{tot_str} · Frame {self.video_frame_idx}/{self.video_total_frames} @ {self.video_speed:.2f}x"
                )
            else:
                self.lbl_video_progress.setText(
                    f"{base_n} · {cur_str} · Frame {self.video_frame_idx} @ {self.video_speed:.2f}x"
                )

    def _set_video_speed(self, speed):
        self.video_speed = max(0.10, min(3.00, float(speed)))
        self.lbl_video_speed_val.setText(f"{self.video_speed:.2f}x")

        self.slider_video_speed.blockSignals(True)
        self.slider_video_speed.setValue(int(round(self.video_speed * 100)))
        self.slider_video_speed.blockSignals(False)

        best_idx = -1
        best_diff = 1e9
        for i in range(self.combo_video_speed.count()):
            val = float(self.combo_video_speed.itemData(i))
            diff = abs(val - self.video_speed)
            if diff < best_diff:
                best_diff = diff
                best_idx = i
        if best_idx >= 0 and best_diff < 0.02:
            self.combo_video_speed.blockSignals(True)
            self.combo_video_speed.setCurrentIndex(best_idx)
            self.combo_video_speed.blockSignals(False)

        if self.video_timer.isActive():
            self.video_timer.setInterval(self._compute_video_interval_ms())
        self._update_video_time_labels()

    def _on_video_speed_combo_changed(self, index):
        val = self.combo_video_speed.itemData(index)
        if val is not None:
            self._set_video_speed(float(val))

    def _on_video_speed_slider_changed(self, value):
        self._set_video_speed(float(value) / 100.0)

    def _open_video_file(self):
        if self.timer.isActive():
            QMessageBox.information(
                self,
                "Análisis de video",
                "Detén la cámara en tiempo real antes de analizar un video.",
            )
            return

        if not self._ensure_model_loaded(self.current_stage_key):
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar video para analizar",
            self.base_dir,
            "Videos (*.webm *.mp4 *.avi *.mov *.mkv *.wmv *.m4v)",
        )
        if not file_path:
            return

        if not file_path.lower().endswith(SUPPORTED_VIDEO_EXTENSIONS):
            QMessageBox.warning(
                self,
                "Formato de video",
                "Formato no soportado. Utilice archivos WEBM (.webm), MP4, AVI, MOV, MKV, WMV o M4V.",
            )
            return

        self._stop_video_analysis(quiet=True)

        if self.test_image_bgr is not None:
            self.test_image_bgr = None
            self.test_image_path = None
            self.btn_clear_test_image.setEnabled(False)

        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            QMessageBox.warning(self, "Error de video", f"No se pudo abrir el video:\n{file_path}")
            return

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        self.video_cap = cap
        self.video_path = file_path
        self.video_fps = fps
        self.video_total_frames = total_frames
        self.video_duration_sec = (float(total_frames) / fps) if total_frames > 0 else 0.0
        self.video_frame_idx = 0
        self.video_paused = False

        self.sec_media_sources.set_expanded(True)
        self._update_video_time_labels()

        for tr in self.trackers_por_proceso.values():
            tr.reset_active_misses()

        self.btn_video_pause.setEnabled(True)
        self.btn_video_pause.setText("Pausar")
        self.btn_video_stop.setEnabled(True)
        self.detect_button.setEnabled(False)
        self.btn_test_image.setEnabled(False)

        print(
            f"Iniciando análisis de video: {os.path.basename(file_path)} ({fps:.1f} FPS, vel={self.video_speed:.2f}x)"
        )
        self.video_timer.start(self._compute_video_interval_ms())

    def _toggle_video_pause(self):
        if self.video_cap is None or not self.video_cap.isOpened():
            return
        if not self.video_paused:
            self.video_timer.stop()
            self.video_paused = True
            self.btn_video_pause.setText("Reanudar")
            print("Análisis de video pausado.")
        else:
            self.video_paused = False
            self.btn_video_pause.setText("Pausar")
            self.video_timer.start(self._compute_video_interval_ms())
            print("Análisis de video reanudado.")

    def _stop_video_analysis(self, quiet=False):
        self.video_timer.stop()
        if self.video_cap is not None:
            try:
                self.video_cap.release()
            except Exception:
                pass
            self.video_cap = None

        self.video_paused = False
        self.btn_video_pause.setEnabled(False)
        self.btn_video_pause.setText("Pausar")
        self.btn_video_stop.setEnabled(False)
        self.detect_button.setEnabled(True)
        self.btn_test_image.setEnabled(True)

        if not quiet:
            self._update_video_time_labels()
            self.lbl_video_progress.setText(
                f"Video finalizado ({self.video_frame_idx}/{self.video_total_frames if self.video_total_frames > 0 else '?'})"
            )
            self._refresh_report_preview()
            print("Análisis de video detenido.")

    def _update_video_frame(self):
        if self.video_cap is None or not self.video_cap.isOpened():
            self._stop_video_analysis(quiet=True)
            return

        ret, frame = self.video_cap.read()
        if not ret or frame is None:
            self._stop_video_analysis(quiet=False)
            return

        pos_msec = float(self.video_cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        self.video_frame_idx += 1
        if pos_msec > 0.0:
            est_sec = pos_msec / 1000.0
            fps = self.video_fps if self.video_fps and self.video_fps > 0.1 else 25.0
            tot_sec = self.video_duration_sec if self.video_duration_sec > 0 else (
                float(self.video_total_frames) / fps if self.video_total_frames > 0 else 0.0
            )
            cur_str = format_seconds_mmss(est_sec)
            tot_str = format_seconds_mmss(tot_sec) if tot_sec > 0 else "--:--"
            self.lbl_video_timer.setText(f"Tiempo video: {cur_str} / {tot_str}")
            if self.video_path:
                base_n = os.path.basename(self.video_path)
                if self.video_total_frames > 0:
                    self.lbl_video_progress.setText(
                        f"{base_n} · {cur_str}/{tot_str} · Frame {self.video_frame_idx}/{self.video_total_frames} @ {self.video_speed:.2f}x"
                    )
                else:
                    self.lbl_video_progress.setText(
                        f"{base_n} · {cur_str} · Frame {self.video_frame_idx} @ {self.video_speed:.2f}x"
                    )
        else:
            self._update_video_time_labels()

        try:
            self._run_inference_on_frame(frame, is_static_image=False)
        except Exception as e:
            print(f"Error analizando frame de video: {e}")

    # ------------------------------------------------------------------
    # MÓDULO TEMPORAL DE PRUEBA CON IMÁGENES
    # ------------------------------------------------------------------
    def _open_test_image(self):
        if self.timer.isActive() or self._is_video_running():
            QMessageBox.information(
                self,
                "Prueba con imagen",
                "Detén la cámara o el video en curso antes de cargar una imagen de prueba.",
            )
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar imagen de prueba",
            self.base_dir,
            "Imágenes (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if not file_path:
            return

        try:
            data = np.fromfile(file_path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("No se pudo decodificar la imagen seleccionada.")

            self.test_image_bgr = img
            self.test_image_path = file_path
            self.btn_clear_test_image.setEnabled(True)
            print(f"Imagen de prueba cargada: {os.path.basename(file_path)} ({img.shape[1]}x{img.shape[0]})")
            self._run_test_image_inference()
        except Exception as e:
            QMessageBox.warning(self, "Error de imagen", f"No se pudo abrir la imagen.\n{e}")

    def _run_test_image_inference(self):
        if self.test_image_bgr is None:
            return
        if not self._ensure_model_loaded(self.current_stage_key):
            return
        try:
            self._run_inference_on_frame(self.test_image_bgr, is_static_image=True)
        except Exception as e:
            print(f"Error al procesar imagen de prueba: {e}")

    def _clear_test_image(self):
        self.test_image_bgr = None
        self.test_image_path = None
        self.last_rendered_pixmap = None
        self.btn_clear_test_image.setEnabled(False)
        if not self.timer.isActive() and not self._is_video_running():
            self.video_label.setPixmap(QPixmap())
            self.video_label.setText(
                "Seleccione una etapa e inicie la detección, analice un video o cargue una imagen"
            )
            self._sync_stage_ui_mode()
        print("Imagen de prueba limpiada.")

    # ------------------------------------------------------------------
    # ESTILOS Y LOG
    # ------------------------------------------------------------------
    def _apply_styles(self):
        self.setStyleSheet(MAIN_STYLESHEET)

    def _set_running_visual_state(self, running):
        self.detect_button.setProperty("running", "true" if running else "false")
        self.detect_button.style().unpolish(self.detect_button)
        self.detect_button.style().polish(self.detect_button)

    def log(self, message):
        try:
            self.log_area.append(str(message))
            self.log_area.verticalScrollBar().setValue(self.log_area.verticalScrollBar().maximum())
        except Exception:
            pass

    # ------------------------------------------------------------------
    # LÓGICA DE DETECCIÓN EN TIEMPO REAL
    # ------------------------------------------------------------------
    def start_detection(self):
        if self.timer.isActive():
            self.timer.stop()
            if self.cap:
                self.cap.release()
            self.detect_button.setText("Iniciar detección")
            self._set_running_visual_state(False)
            self.last_rendered_pixmap = None
            self.video_label.setPixmap(QPixmap())
            self.video_label.setText("Detección detenida.")
            self._refresh_report_preview()
            print("Detección detenida por el usuario.")
            return

        if self._is_video_running():
            QMessageBox.information(
                self,
                "Detección en tiempo real",
                "Detén primero el análisis de video en curso.",
            )
            return

        if not self._ensure_model_loaded(self.current_stage_key):
            return

        if self.test_image_bgr is not None:
            self.test_image_bgr = None
            self.test_image_path = None
            self.btn_clear_test_image.setEnabled(False)

        try:
            self.cap = USBCamera(
                device="/dev/video0",
                width=800,
                height=600,
                fps=30,
                fourcc="YUYV",
            )
            self.cap.open()
        except Exception as e:
            QMessageBox.critical(
                self,
                "Error de Cámara USB",
                f"No se puede abrir la cámara USB.\n{e}",
            )
            self.cap = None
            self._set_running_visual_state(False)
            return

        for tr in self.trackers_por_proceso.values():
            tr.reset_active_misses()

        self.detect_button.setText("Detener detección")
        self._set_running_visual_state(True)
        print("Iniciando bucle de detección en tiempo real...")
        self.timer.start(33)

    def update_frame(self):
        if self.cap is None or not self.cap.isOpened():
            self.timer.stop()
            self.detect_button.setText("Iniciar detección")
            self._set_running_visual_state(False)
            self.video_label.setText("Se perdió la conexión con la cámara.")
            return

        ret, frame = self.cap.read()
        if not ret or frame is None:
            print("No se pudo leer el frame de la cámara.")
            return

        self._run_inference_on_frame(frame, is_static_image=False)

    # ------------------------------------------------------------------
    # INDICADORES DE ESTADO Y BARRA DE PROGRESO
    # ------------------------------------------------------------------
    def _apply_status_style(self, text, state):
        self.status_label.setText(text)
        if self.status_label.property("status") != state:
            self.status_label.setProperty("status", state)
            self.status_label.style().unpolish(self.status_label)
            self.status_label.style().polish(self.status_label)

    def update_status_label(self, detection_count):
        if detection_count == 0:
            self._apply_status_style("FIBRA LIMPIA", "clean")
        elif 1 <= detection_count <= 24:
            self._apply_status_style("FIBRA SEMI-LIMPIA", "warning")
        elif 25 <= detection_count <= 48:
            self._apply_status_style("FIBRA SUCIA", "danger")
        else:
            self._apply_status_style("FIBRA MUY SUCIA", "danger")

    def update_gauge_chart(self, count):
        MAX_COUNT = 72
        self.gauge_value_label.setText(f"{count} / {MAX_COUNT}")
        self.gauge_figure.clear()
        ax = self.gauge_figure.add_subplot(111)
        ax.set_facecolor("#EDEFF2")

        if count == 0:
            color = "#2E7D32"
        elif 1 <= count <= 24:
            color = "#D9822B"
        elif 25 <= count <= 48:
            color = "#C62828"
        else:
            color = "#8E2424"

        display_val = min(count, MAX_COUNT) if count > 0 else 0
        if display_val > 0:
            ax.barh([0], [display_val], color=color, height=1.0, align="center")

        for thr in (24, 48):
            ax.axvline(thr, color="#FFFFFF", linestyle="-", linewidth=1.2)

        ax.set_xlim(0, MAX_COUNT)
        ax.set_ylim(-0.5, 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#D0D5DD")
            spine.set_linewidth(0.8)

        self.gauge_figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.gauge_canvas.draw_idle()

    def update_homogeneity_status(self, resultado, waiting=False):
        if waiting:
            self._apply_status_style("HOMOGENEIDAD: EN ESPERA", "neutral")
        elif resultado is None:
            self._apply_status_style("VELO NO DETECTADO", "neutral")
        elif resultado.decision == "HOMOGÉNEO":
            self._apply_status_style("VELO HOMOGÉNEO", "clean")
        elif resultado.decision == "MEDIA HOMOGENEIDAD":
            self._apply_status_style("HOMOGENEIDAD MEDIA", "warning")
        else:
            self._apply_status_style("BAJA HOMOGENEIDAD", "danger")

    def update_homogeneity_gauge(self, resultado):
        MAX_VOTES = 4
        if resultado is None:
            self.gauge_value_label.setText("Votos: -- / 4")
        else:
            self.gauge_value_label.setText(
                f"Alta: {resultado.votos_alta}/4 · Baja: {resultado.votos_baja}/4"
            )

        self.gauge_figure.clear()
        ax = self.gauge_figure.add_subplot(111)
        ax.set_facecolor("#EDEFF2")

        if resultado is not None:
            if resultado.decision == "HOMOGÉNEO":
                color = "#2E7D32"
                val = max(2, resultado.votos_alta)
            elif resultado.decision == "MEDIA HOMOGENEIDAD":
                color = "#D9822B"
                val = max(2, resultado.votos_media + resultado.votos_alta)
            else:
                color = "#C62828"
                val = max(1, MAX_VOTES - resultado.votos_baja)
            ax.barh([0], [min(val, MAX_VOTES)], color=color, height=1.0, align="center")

        for step in (1, 2, 3):
            ax.axvline(step, color="#FFFFFF", linestyle="-", linewidth=1.2)

        ax.set_xlim(0, MAX_VOTES)
        ax.set_ylim(-0.5, 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#D0D5DD")
            spine.set_linewidth(0.8)

        self.gauge_figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.gauge_canvas.draw_idle()

    def update_homogeneity_details(self, resultado):
        if resultado is None:
            self.homog_votes_label.setText("Votos: Alta 0 · Media 0 · Baja 0")
            self.homog_m1_label.setText("M1 Int/Ent: --")
            self.homog_m2_label.setText("M2 Perfil:  --")
            self.homog_m3_label.setText("M3 GLCM:    --")
            self.homog_m4_label.setText("M4 Bloques: --")
            return

        self.homog_votes_label.setText(
            f"Votos: Alta {resultado.votos_alta} · Media {resultado.votos_media} · Baja {resultado.votos_baja}"
        )
        self.homog_m1_label.setText(
            f"M1 Int/Ent: {resultado.metodo1.split()[0]} (CV={resultado.cv1:.3f}, H={resultado.entropia1:.2f})"
        )
        self.homog_m2_label.setText(
            f"M2 Perfil:  {resultado.metodo2.split()[0]} (CV={resultado.cv2:.3f})"
        )
        self.homog_m3_label.setText(
            f"M3 GLCM:    {resultado.metodo3.split()[0]} (Hom={resultado.homogeneidad3:.3f})"
        )
        self.homog_m4_label.setText(
            f"M4 Bloques: {resultado.metodo4.split()[0]} (CV={resultado.cv4:.3f})"
        )

    # ------------------------------------------------------------------
    # CONTROL DE MOTOR DC VÍA SERIAL ARDUINO / L298N
    # ------------------------------------------------------------------
    def _find_motor_ports(self):
        current = self.motor_port_combo.currentText()
        self.motor_port_combo.clear()
        if not self.motor_controller.is_serial_available():
            self.motor_port_combo.addItem("pyserial no instalado")
            return

        ports = self.motor_controller.list_ports()
        if ports:
            self.motor_port_combo.addItems(ports)
            if current in ports:
                self.motor_port_combo.setCurrentText(current)
        else:
            self.motor_port_combo.addItem("No encontrado")

    def _toggle_motor_connection(self):
        if not self.motor_controller.is_serial_available():
            QMessageBox.warning(
                self,
                "PySerial requerido",
                f"No se pudo importar pyserial.\n{self.motor_controller.get_import_error()}",
            )
            return

        if self.motor_controller.is_connected():
            self._disconnect_motor()
            return

        port_name = self.motor_port_combo.currentText().strip()
        if not port_name or port_name in ("No encontrado", "Sin puertos", "pyserial no instalado"):
            QMessageBox.warning(self, "Motor", "No hay puerto Arduino seleccionado.")
            return

        try:
            self.motor_controller.connect(port_name)
            self.motor_connection_label.setText(f"Arduino: conectado ({port_name})")
            self.motor_connect_button.setText("Desconectar")
            print(f"[Motor] Conectado a {port_name}")
            self._send_motor_command("STATUS")
        except Exception as e:
            self.motor_controller.serial_port = None
            QMessageBox.critical(
                self, "Error Serial Motor", f"No se pudo conectar a {port_name}:\n{e}"
            )

    def _disconnect_motor(self):
        self.motor_controller.disconnect()
        self.motor_connection_label.setText("Arduino: desconectado")
        self.motor_connect_button.setText("Conectar")
        print("[Motor] Desconectado.")

    def _send_motor_command(self, cmd, quiet=False):
        if not self.motor_controller.is_connected():
            if not quiet:
                QMessageBox.warning(self, "Motor", "Conecta primero el Arduino.")
            return False
        try:
            return self.motor_controller.send_command(cmd, quiet=quiet)
        except Exception as e:
            print(f"[Motor] Error enviando '{cmd}': {e}")
            self._disconnect_motor()
            return False

    def _motor_start(self):
        if self._send_motor_command(f"SPEED {self.motor_speed}"):
            if self._send_motor_command("START"):
                self.motor_running = True

    def _motor_stop(self):
        if self._send_motor_command("STOP"):
            self.motor_running = False

    def _motor_forward(self):
        if self._send_motor_command("FORWARD"):
            self.motor_direction = "FORWARD"

    def _motor_reverse(self):
        if self._send_motor_command("REVERSE"):
            self.motor_direction = "REVERSE"

    def _motor_speed_changed(self, value):
        self.motor_speed = int(value)
        pct = int(round((self.motor_speed / 255.0) * 100.0))
        self.motor_speed_label.setText(f"PWM: {self.motor_speed}  |  {pct} %")
        if self.motor_controller.is_connected():
            self._send_motor_command(f"SPEED {self.motor_speed}", quiet=True)

    def _read_motor_serial(self):
        if not self.motor_controller.is_connected():
            return
        try:
            for line in self.motor_controller.read_lines():
                self.motor_response_label.setText(f"Respuesta Arduino: {line}")
                print(f"[Motor <-] {line}")
        except Exception as e:
            print(f"[Motor] Error de lectura serial: {e}")
            self._disconnect_motor()

    def closeEvent(self, event):
        self.timer.stop()
        self.video_timer.stop()
        self.motor_serial_timer.stop()
        if self.video_cap is not None:
            self.video_cap.release()
            self.video_cap = None
        if self.cap:
            self.cap.release()
        self._disconnect_motor()
        sys.stdout = self._orig_stdout
        sys.stderr = self._orig_stderr
        event.accept()
