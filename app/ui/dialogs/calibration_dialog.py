"""Diálogo técnico de calibración óptica intrínseca (K, D) y pose PnP (R, t)."""

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class ClickableFrameLabel(QLabel):
    """QLabel interactivo para seleccionar 4 puntos coplanares sobre el plano de inspección."""

    def __init__(self, on_points_changed=None):
        super().__init__()
        self.on_points_changed = on_points_changed
        self.base_bgr = None
        self.points = []
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(360, 220)
        self.setStyleSheet("background-color: #141414; border: 1px solid #D0D5DD; color: #D0D5DD;")

    def set_frame(self, bgr):
        self.base_bgr = bgr.copy() if bgr is not None else None
        self.points = []
        self._redraw()

    def clear_points(self):
        self.points = []
        self._redraw()
        if self.on_points_changed:
            self.on_points_changed(self.points)

    def mousePressEvent(self, event):
        if self.base_bgr is None or event.button() != Qt.LeftButton:
            return
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return

        lbl_w, lbl_h = self.width(), self.height()
        pm_w, pm_h = pm.width(), pm.height()
        off_x = (lbl_w - pm_w) * 0.5
        off_y = (lbl_h - pm_h) * 0.5
        px = event.x() - off_x
        py = event.y() - off_y
        if px < 0 or py < 0 or px > pm_w or py > pm_h:
            return

        img_h, img_w = self.base_bgr.shape[:2]
        real_x = float(px) * (img_w / float(pm_w))
        real_y = float(py) * (img_h / float(pm_h))

        if len(self.points) >= 4:
            self.points = []
        self.points.append((real_x, real_y))
        self._redraw()
        if self.on_points_changed:
            self.on_points_changed(self.points)

    def _redraw(self):
        if self.base_bgr is None:
            self.setPixmap(QPixmap())
            self.setText("Capture o cargue una imagen de referencia")
            return
        vis = self.base_bgr.copy()
        labels = ["1:Sup-Izq", "2:Sup-Der", "3:Inf-Der", "4:Inf-Izq"]
        for i, (x, y) in enumerate(self.points):
            pt = (int(round(x)), int(round(y)))
            cv2.circle(vis, pt, 6, (30, 145, 217), -1, cv2.LINE_AA)
            cv2.putText(
                vis, labels[i], (pt[0] + 8, pt[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA,
            )
        if len(self.points) >= 2:
            pts_arr = np.round(np.array(self.points)).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts_arr], len(self.points) == 4, (55, 142, 46), 2, cv2.LINE_AA)

        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        pm = QPixmap.fromImage(qimg).scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(pm)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.base_bgr is not None:
            self._redraw()


class OpticalCalibrationDialog(QDialog):
    """Diálogo técnico para calibración intrínseca (K, D) y estimación de pose PnP (R, t)."""

    def __init__(self, parent, sensor, capture_frame_cb=None):
        super().__init__(parent)
        self.sensor = sensor
        self.capture_frame_cb = capture_frame_cb
        self.calib_frames = []
        self.pnp_frame = None
        self.pnp_frame_undistorted = False

        self.setWindowTitle("Calibración Óptica Intrínseca y Pose PnP")
        self.setMinimumSize(740, 540)
        self._build_ui()
        self._load_sensor_into_fields()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        tabs = QTabWidget()

        tab_intr = QWidget()
        intr_layout = QVBoxLayout(tab_intr)

        form_intr = QFormLayout()
        self.sp_fx = self._dspin(50.0, 20000.0, 2, self.sensor.camera_matrix[0, 0])
        self.sp_fy = self._dspin(50.0, 20000.0, 2, self.sensor.camera_matrix[1, 1])
        self.sp_cx = self._dspin(0.0, 10000.0, 2, self.sensor.camera_matrix[0, 2])
        self.sp_cy = self._dspin(0.0, 10000.0, 2, self.sensor.camera_matrix[1, 2])
        self.sp_k1 = self._dspin(-10.0, 10.0, 6, self.sensor.dist_coeffs[0], step=0.001)
        self.sp_k2 = self._dspin(-10.0, 10.0, 6, self.sensor.dist_coeffs[1], step=0.001)
        self.sp_p1 = self._dspin(-5.0, 5.0, 6, self.sensor.dist_coeffs[2], step=0.0005)
        self.sp_p2 = self._dspin(-5.0, 5.0, 6, self.sensor.dist_coeffs[3], step=0.0005)
        self.sp_k3 = self._dspin(-10.0, 10.0, 6, self.sensor.dist_coeffs[4], step=0.001)

        row_f = QHBoxLayout()
        for lbl, sp in [("fx:", self.sp_fx), ("fy:", self.sp_fy), ("cx:", self.sp_cx), ("cy:", self.sp_cy)]:
            row_f.addWidget(QLabel(lbl))
            row_f.addWidget(sp)
        form_intr.addRow("Matriz K (px):", row_f)

        row_d = QHBoxLayout()
        for lbl, sp in [
            ("k1:", self.sp_k1), ("k2:", self.sp_k2), ("p1:", self.sp_p1),
            ("p2:", self.sp_p2), ("k3:", self.sp_k3),
        ]:
            row_d.addWidget(QLabel(lbl))
            row_d.addWidget(sp)
        form_intr.addRow("Distorsión D:", row_d)
        intr_layout.addLayout(form_intr)

        grp_chess = QGroupBox("Calibración automática por tablero de ajedrez (Zhang)")
        chess_l = QVBoxLayout(grp_chess)
        cfg_row = QHBoxLayout()
        self.sp_cb_cols = QSpinBox()
        self.sp_cb_cols.setRange(3, 25)
        self.sp_cb_cols.setValue(9)
        self.sp_cb_rows = QSpinBox()
        self.sp_cb_rows.setRange(3, 25)
        self.sp_cb_rows.setValue(6)
        self.sp_cb_sq = self._dspin(0.5, 200.0, 2, 10.0, step=0.5)
        cfg_row.addWidget(QLabel("Esquinas int. Cols:"))
        cfg_row.addWidget(self.sp_cb_cols)
        cfg_row.addWidget(QLabel("Filas:"))
        cfg_row.addWidget(self.sp_cb_rows)
        cfg_row.addWidget(QLabel("Lado cuadro (mm):"))
        cfg_row.addWidget(self.sp_cb_sq)
        chess_l.addLayout(cfg_row)

        btn_row = QHBoxLayout()
        self.btn_cap_chess = QPushButton("Capturar vista cámara")
        self.btn_load_chess = QPushButton("Cargar imágenes tablero...")
        self.btn_clear_chess = QPushButton("Limpiar vistas")
        self.btn_run_intr = QPushButton("Calcular K y D")
        self.btn_cap_chess.clicked.connect(self._capture_chess_view)
        self.btn_load_chess.clicked.connect(self._load_chess_images)
        self.btn_clear_chess.clicked.connect(self._clear_chess_views)
        self.btn_run_intr.clicked.connect(self._run_intrinsic_calibration)
        for b in (self.btn_cap_chess, self.btn_load_chess, self.btn_clear_chess, self.btn_run_intr):
            btn_row.addWidget(b)
        chess_l.addLayout(btn_row)

        self.lbl_chess_status = QLabel("Vistas capturadas: 0 (mínimo recomendado: 5-10)")
        chess_l.addWidget(self.lbl_chess_status)
        intr_layout.addWidget(grp_chess)
        intr_layout.addStretch(1)
        tabs.addTab(tab_intr, "1. Intrínseca (K, D)")

        tab_pnp = QWidget()
        pnp_layout = QVBoxLayout(tab_pnp)

        manual_grp = QGroupBox("Opción A: Pose geométrica directa")
        man_l = QHBoxLayout(manual_grp)
        self.sp_z_mm = self._dspin(10.0, 3000.0, 2, 180.0, step=5.0)
        self.sp_pitch = self._dspin(-85.0, 85.0, 2, 0.0, step=1.0)
        self.sp_roll = self._dspin(-85.0, 85.0, 2, 0.0, step=1.0)
        self.sp_yaw = self._dspin(-180.0, 180.0, 2, 0.0, step=1.0)
        self.btn_apply_manual_pose = QPushButton("Aplicar Pose Manual")
        self.btn_apply_manual_pose.clicked.connect(self._apply_manual_pose)
        for lbl, w in [
            ("Dist Z (mm):", self.sp_z_mm), ("Pitch (°):", self.sp_pitch),
            ("Roll (°):", self.sp_roll), ("Yaw (°):", self.sp_yaw),
        ]:
            man_l.addWidget(QLabel(lbl))
            man_l.addWidget(w)
        man_l.addWidget(self.btn_apply_manual_pose)
        pnp_layout.addWidget(manual_grp)

        pnp_grp = QGroupBox("Opción B: Estimación PnP (Tablero o 4 Puntos)")
        pnp_g_l = QVBoxLayout(pnp_grp)

        top_pnp = QHBoxLayout()
        self.btn_pnp_cap = QPushButton("Capturar frame actual")
        self.btn_pnp_load = QPushButton("Cargar imagen...")
        self.btn_pnp_chess = QPushButton("Resolver PnP con Tablero")
        self.btn_pnp_clear = QPushButton("Limpiar 4 puntos")
        self.btn_pnp_cap.clicked.connect(self._capture_pnp_frame)
        self.btn_pnp_load.clicked.connect(self._load_pnp_image)
        self.btn_pnp_chess.clicked.connect(self._solve_pnp_chessboard)
        self.btn_pnp_clear.clicked.connect(lambda: self.pnp_canvas.clear_points())
        for b in (self.btn_pnp_cap, self.btn_pnp_load, self.btn_pnp_chess, self.btn_pnp_clear):
            top_pnp.addWidget(b)
        pnp_g_l.addLayout(top_pnp)

        rect_row = QHBoxLayout()
        self.sp_rect_w = self._dspin(1.0, 1000.0, 2, 50.0, step=1.0)
        self.sp_rect_h = self._dspin(1.0, 1000.0, 2, 50.0, step=1.0)
        self.btn_pnp_4pt = QPushButton("Resolver PnP (4 Puntos)")
        self.btn_pnp_4pt.clicked.connect(self._solve_pnp_4_points)
        rect_row.addWidget(QLabel("Patrón rectangular -> Ancho (mm):"))
        rect_row.addWidget(self.sp_rect_w)
        rect_row.addWidget(QLabel("Alto (mm):"))
        rect_row.addWidget(self.sp_rect_h)
        rect_row.addWidget(self.btn_pnp_4pt)
        pnp_g_l.addLayout(rect_row)

        self.pnp_canvas = ClickableFrameLabel(self._on_pnp_points_changed)
        pnp_g_l.addWidget(self.pnp_canvas, 1)
        self.lbl_pnp_pts = QLabel("Clic en 4 esquinas: Sup-Izq -> Sup-Der -> Inf-Der -> Inf-Izq.")
        pnp_g_l.addWidget(self.lbl_pnp_pts)
        pnp_layout.addWidget(pnp_grp, 1)
        tabs.addTab(tab_pnp, "2. Pose PnP (R, t)")

        layout.addWidget(tabs, 1)

        self.txt_summary = QTextEdit()
        self.txt_summary.setReadOnly(True)
        self.txt_summary.setFixedHeight(85)
        layout.addWidget(self.txt_summary)

        footer = QHBoxLayout()
        btn_apply_close = QPushButton("Guardar y Aplicar")
        btn_apply_close.setObjectName("primaryBtn")
        btn_cancel = QPushButton("Cerrar")
        btn_apply_close.clicked.connect(self._save_and_accept)
        btn_cancel.clicked.connect(self.reject)
        footer.addStretch(1)
        footer.addWidget(btn_apply_close)
        footer.addWidget(btn_cancel)
        layout.addLayout(footer)

    @staticmethod
    def _dspin(mn, mx, dec, val, step=1.0):
        sp = QDoubleSpinBox()
        sp.setRange(mn, mx)
        sp.setDecimals(dec)
        sp.setSingleStep(step)
        sp.setValue(float(val))
        sp.setKeyboardTracking(False)
        return sp

    def _load_sensor_into_fields(self):
        K = self.sensor.camera_matrix
        D = self.sensor.dist_coeffs
        self.sp_fx.setValue(float(K[0, 0]))
        self.sp_fy.setValue(float(K[1, 1]))
        self.sp_cx.setValue(float(K[0, 2]))
        self.sp_cy.setValue(float(K[1, 2]))
        self.sp_k1.setValue(float(D[0]))
        self.sp_k2.setValue(float(D[1]))
        self.sp_p1.setValue(float(D[2]))
        self.sp_p2.setValue(float(D[3]))
        self.sp_k3.setValue(float(D[4]))

        perp_mm, _ = self.sensor.distancia_trabajo_mm()
        roll, pitch, yaw = self.sensor.angulos_euler_deg()
        self.sp_z_mm.setValue(max(10.0, perp_mm))
        self.sp_roll.setValue(roll)
        self.sp_pitch.setValue(pitch)
        self.sp_yaw.setValue(yaw)
        self._refresh_summary()

    def _sync_intrinsics_from_fields(self):
        self.sensor.establecer_intrinsecos(
            self.sp_fx.value(), self.sp_fy.value(), self.sp_cx.value(), self.sp_cy.value(),
            [self.sp_k1.value(), self.sp_k2.value(), self.sp_p1.value(), self.sp_p2.value(), self.sp_k3.value()],
        )

    def _refresh_summary(self):
        perp_mm, euclid_mm = self.sensor.distancia_trabajo_mm()
        roll, pitch, yaw = self.sensor.angulos_euler_deg()
        t = self.sensor.tvec.ravel()
        intr_txt = (
            f"Calibrada (RMS={self.sensor.intrinsic_rms:.3f}px)"
            if self.sensor.intrinsic_calibrated else "Manual / Inicial"
        )
        self.txt_summary.setPlainText(
            f"Intrínseca: {intr_txt} | Ref: {self.sensor.calib_width}x{self.sensor.calib_height}\n"
            f"Pose PnP ({self.sensor.pnp_method}): t = [{t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f}] mm | "
            f"Dist. plano = {perp_mm:.2f} mm (||t||={euclid_mm:.2f} mm) | Rot(R,P,Y) = ({roll:.1f}°, {pitch:.1f}°, {yaw:.1f}°)"
        )

    def _capture_chess_view(self):
        if not self.capture_frame_cb:
            return
        frame = self.capture_frame_cb()
        if frame is None:
            QMessageBox.warning(self, "Cámara", "Inicia la cámara, video o carga una imagen primero.")
            return
        self.calib_frames.append(frame.copy())
        self.lbl_chess_status.setText(f"Vistas capturadas: {len(self.calib_frames)}")

    def _load_chess_images(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Seleccionar imágenes de tablero de ajedrez", self.sensor.base_dir,
            "Imágenes (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        for path in files:
            data = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is not None:
                self.calib_frames.append(img)
        self.lbl_chess_status.setText(f"Vistas capturadas: {len(self.calib_frames)}")

    def _clear_chess_views(self):
        self.calib_frames.clear()
        self.lbl_chess_status.setText("Vistas capturadas: 0")

    def _run_intrinsic_calibration(self):
        try:
            res = self.sensor.calibrar_intrinseca_tableros(
                self.calib_frames,
                pattern_size=(self.sp_cb_cols.value(), self.sp_cb_rows.value()),
                square_size_mm=self.sp_cb_sq.value(),
            )
            self._load_sensor_into_fields()
            QMessageBox.information(
                self, "Calibración Intrínseca Exitosa",
                f"Calibración completada con {res['valid_views']} vistas.\nError RMS: {res['rms']:.4f} px.",
            )
        except Exception as e:
            QMessageBox.warning(self, "Error de Calibración", str(e))

    def _apply_manual_pose(self):
        self._sync_intrinsics_from_fields()
        self.sensor.establecer_pose_manual(
            z_mm=self.sp_z_mm.value(),
            pitch_deg=self.sp_pitch.value(),
            roll_deg=self.sp_roll.value(),
            yaw_deg=self.sp_yaw.value(),
        )
        self._refresh_summary()

    def _capture_pnp_frame(self):
        if not self.capture_frame_cb:
            return
        raw = self.capture_frame_cb()
        if raw is None:
            QMessageBox.warning(self, "Frame", "Inicia la cámara, video o carga una imagen primero.")
            return
        self._sync_intrinsics_from_fields()
        rect, already_undist = self.sensor.corregir_distorsion_frame(raw)
        self.pnp_frame = rect
        self.pnp_frame_undistorted = already_undist
        self.pnp_canvas.set_frame(rect)

    def _load_pnp_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar imagen de referencia", self.sensor.base_dir,
            "Imágenes (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if not path:
            return
        data = np.fromfile(path, dtype=np.uint8)
        raw = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if raw is None:
            return
        self._sync_intrinsics_from_fields()
        rect, already_undist = self.sensor.corregir_distorsion_frame(raw)
        self.pnp_frame = rect
        self.pnp_frame_undistorted = already_undist
        self.pnp_canvas.set_frame(rect)

    def _on_pnp_points_changed(self, pts):
        self.lbl_pnp_pts.setText(f"Puntos marcados: {len(pts)} / 4")

    def _solve_pnp_chessboard(self):
        if self.pnp_frame is None:
            self._capture_pnp_frame()
        if self.pnp_frame is None:
            return
        try:
            self._sync_intrinsics_from_fields()
            rms, _ = self.sensor.estimar_pose_pnp_tablero(
                self.pnp_frame,
                pattern_size=(self.sp_cb_cols.value(), self.sp_cb_rows.value()),
                square_size_mm=self.sp_cb_sq.value(),
                already_undistorted=self.pnp_frame_undistorted,
            )
            self._load_sensor_into_fields()
            QMessageBox.information(
                self, "Pose PnP Estimada",
                f"Pose PnP resuelta con tablero.\nError RMS: {rms:.3f} px.",
            )
        except Exception as e:
            QMessageBox.warning(self, "Error PnP", str(e))

    def _solve_pnp_4_points(self):
        if self.pnp_frame is None:
            QMessageBox.warning(self, "PnP 4 Puntos", "Primero captura un frame o carga una imagen.")
            return
        if len(self.pnp_canvas.points) != 4:
            QMessageBox.warning(self, "PnP 4 Puntos", "Marca exactamente 4 esquinas sobre la imagen.")
            return
        try:
            self._sync_intrinsics_from_fields()
            rms = self.sensor.estimar_pose_pnp_4_puntos(
                self.pnp_canvas.points,
                self.sp_rect_w.value(),
                self.sp_rect_h.value(),
                self.pnp_frame.shape,
                already_undistorted=self.pnp_frame_undistorted,
            )
            self._load_sensor_into_fields()
            QMessageBox.information(
                self, "Pose PnP Estimada",
                f"Pose PnP resuelta con 4 puntos.\nError RMS: {rms:.3f} px.",
            )
        except Exception as e:
            QMessageBox.warning(self, "Error PnP", str(e))

    def _save_and_accept(self):
        self._sync_intrinsics_from_fields()
        self.sensor.save()
        self.accept()
