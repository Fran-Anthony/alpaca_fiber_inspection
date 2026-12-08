"""Calibración óptica intrínseca (K, D), rectificación y estimación de pose PnP."""

import json
import os
import cv2
import numpy as np

from app.config import HILADO_OPTICAL_CALIB_FILENAME, resolve_config_file_path


class SensorOpticoCalibracion:
    """
    Calibración óptica intrínseca (K, D), corrección de distorsión del lente
    y estimación de pose PnP (rvec, tvec) sobre el plano de inspección.
    """

    def __init__(self, base_dir=""):
        self.base_dir = base_dir or os.getcwd()
        self.calib_path = resolve_config_file_path(
            HILADO_OPTICAL_CALIB_FILENAME, base_dir=self.base_dir, for_write=False
        )

        self.calib_width = 800
        self.calib_height = 600
        self.camera_matrix = np.array([
            [920.0, 0.0, 400.0],
            [0.0, 920.0, 300.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        self.dist_coeffs = np.zeros(5, dtype=np.float64)
        self.intrinsic_calibrated = False
        self.intrinsic_rms = 0.0

        self.rvec = np.zeros((3, 1), dtype=np.float64)
        self.tvec = np.array([[0.0], [0.0], [180.0]], dtype=np.float64)
        self.pnp_calibrated = False
        self.pnp_rms_px = 0.0
        self.pnp_method = "Estimación geométrica inicial"

        self.undistort_enabled = True
        self._remap_key = None
        self._map1 = None
        self._map2 = None
        self._K_new = None

        self.load()

    def _invalidate_cache(self):
        self._remap_key = None
        self._map1 = None
        self._map2 = None
        self._K_new = None

    def get_scaled_K(self, width, height):
        K = self.camera_matrix.copy()
        if self.calib_width > 0 and self.calib_height > 0 and (width != self.calib_width or height != self.calib_height):
            sx = float(width) / float(self.calib_width)
            sy = float(height) / float(self.calib_height)
            K[0, 0] *= sx
            K[0, 2] *= sx
            K[1, 1] *= sy
            K[1, 2] *= sy
        return K

    def has_nonzero_distortion(self):
        return bool(np.any(np.abs(self.dist_coeffs) > 1e-12))

    def get_active_geometry(self, width, height):
        K_scaled = self.get_scaled_K(width, height)
        if self.undistort_enabled and self.has_nonzero_distortion():
            key = (
                int(width),
                int(height),
                tuple(np.round(K_scaled.ravel(), 6)),
                tuple(np.round(self.dist_coeffs.ravel(), 8)),
            )
            if self._remap_key != key:
                K_new, _ = cv2.getOptimalNewCameraMatrix(
                    K_scaled, self.dist_coeffs, (width, height), alpha=0.0, newImgSize=(width, height)
                )
                map1, map2 = cv2.initUndistortRectifyMap(
                    K_scaled, self.dist_coeffs, None, K_new, (width, height), cv2.CV_32FC1
                )
                self._remap_key = key
                self._K_new = K_new
                self._map1 = map1
                self._map2 = map2
            return self._K_new, np.zeros(5, dtype=np.float64), self._map1, self._map2

        return K_scaled, self.dist_coeffs, None, None

    def corregir_distorsion_frame(self, frame_bgr):
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr, False
        h, w = frame_bgr.shape[:2]
        _, _, map1, map2 = self.get_active_geometry(w, h)
        if map1 is not None and map2 is not None:
            rectified = cv2.remap(frame_bgr, map1, map2, interpolation=cv2.INTER_LINEAR)
            return rectified, True
        return frame_bgr, False

    def distancia_trabajo_mm(self):
        R, _ = cv2.Rodrigues(self.rvec)
        t = self.tvec.reshape(3)
        normal_cam = R[:, 2]
        perp_mm = abs(float(np.dot(normal_cam, t)))
        euclid_mm = float(np.linalg.norm(t))
        return perp_mm, euclid_mm

    def angulos_euler_deg(self):
        R, _ = cv2.Rodrigues(self.rvec)
        sy = float(np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
        singular = sy < 1e-6
        if not singular:
            roll = np.arctan2(R[2, 1], R[2, 2])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = np.arctan2(R[1, 0], R[0, 0])
        else:
            roll = np.arctan2(-R[1, 2], R[1, 1])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = 0.0
        return tuple(float(np.degrees(a)) for a in (roll, pitch, yaw))

    def establecer_intrinsecos(self, fx, fy, cx, cy, dist_coeffs, width=None, height=None, calibrated=None, rms=None):
        self.camera_matrix = np.array([
            [float(fx), 0.0, float(cx)],
            [0.0, float(fy), float(cy)],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        self.dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)[:5]
        if len(self.dist_coeffs) < 5:
            padded = np.zeros(5, dtype=np.float64)
            padded[:len(self.dist_coeffs)] = self.dist_coeffs
            self.dist_coeffs = padded
        if width is not None and height is not None:
            self.calib_width = int(width)
            self.calib_height = int(height)
        if calibrated is not None:
            self.intrinsic_calibrated = bool(calibrated)
        if rms is not None:
            self.intrinsic_rms = float(rms)
        self._invalidate_cache()

    def establecer_pose_manual(self, z_mm, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0, tx_mm=0.0, ty_mm=0.0):
        rx, ry, rz = np.radians([roll_deg, pitch_deg, yaw_deg])
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]], dtype=np.float64)
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]], dtype=np.float64)
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]], dtype=np.float64)
        R = Rz @ Ry @ Rx
        rvec, _ = cv2.Rodrigues(R)
        self.rvec = rvec.reshape(3, 1).astype(np.float64)
        self.tvec = np.array([[float(tx_mm)], [float(ty_mm)], [float(z_mm)]], dtype=np.float64)
        self.pnp_calibrated = False
        self.pnp_rms_px = 0.0
        self.pnp_method = f"Pose manual (Z={float(z_mm):.1f} mm)"

    def calibrar_intrinseca_tableros(self, imagenes_bgr, pattern_size=(9, 6), square_size_mm=10.0):
        cols, rows = int(pattern_size[0]), int(pattern_size[1])
        objp = np.zeros((rows * cols, 3), np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_mm)

        objpoints = []
        imgpoints = []
        img_shape = None
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        for img in imagenes_bgr:
            if img is None or img.size == 0:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            img_shape = (gray.shape[1], gray.shape[0])
            found, corners = cv2.findChessboardCorners(
                gray, (cols, rows),
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
            )
            if found:
                refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                objpoints.append(objp)
                imgpoints.append(refined)

        if len(objpoints) < 3:
            raise ValueError(
                f"Solo se detectó el tablero ({cols}x{rows}) en {len(objpoints)} imágenes. "
                "Se requieren al menos 3 vistas válidas."
            )

        rms, K, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)
        self.establecer_intrinsecos(
            fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
            dist_coeffs=dist.ravel()[:5],
            width=img_shape[0], height=img_shape[1],
            calibrated=True, rms=rms,
        )
        return {
            "rms": float(rms),
            "valid_views": len(objpoints),
            "K": self.camera_matrix.copy(),
            "D": self.dist_coeffs.copy(),
            "size": img_shape,
        }

    def _solve_pnp_planar(self, obj_pts, img_pts, frame_shape, already_undistorted=False):
        h, w = frame_shape[:2]
        if already_undistorted:
            K_use, _, _, _ = self.get_active_geometry(w, h)
            D_use = None
        else:
            K_use = self.get_scaled_K(w, h)
            D_use = self.dist_coeffs if self.has_nonzero_distortion() else None

        obj_pts = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
        img_pts = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)

        flag = getattr(cv2, "SOLVEPNP_IPPE", cv2.SOLVEPNP_ITERATIVE)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K_use, D_use, flags=flag)
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K_use, D_use, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise RuntimeError("solvePnP no pudo converger con los puntos proporcionados.")

        if float(tvec[2, 0]) <= 0.0:
            ok2, rvec2, tvec2 = cv2.solvePnP(obj_pts, img_pts, K_use, D_use, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok2 and float(tvec2[2, 0]) > 0.0:
                rvec, tvec = rvec2, tvec2

        if hasattr(cv2, "solvePnPRefineLM"):
            try:
                rvec, tvec = cv2.solvePnPRefineLM(obj_pts, img_pts, K_use, D_use, rvec, tvec)
            except Exception:
                pass

        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K_use, D_use)
        err = np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)
        rms_px = float(np.sqrt(np.mean(err ** 2)))

        self.rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        self.tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        self.pnp_calibrated = True
        self.pnp_rms_px = rms_px
        return rms_px

    def estimar_pose_pnp_tablero(self, frame_bgr, pattern_size=(9, 6), square_size_mm=10.0, already_undistorted=False):
        cols, rows = int(pattern_size[0]), int(pattern_size[1])
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        found, corners = cv2.findChessboardCorners(
            gray, (cols, rows),
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if not found:
            raise ValueError(f"No se detectó el tablero de ajedrez ({cols}x{rows}) en la imagen.")

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        objp = np.zeros((rows * cols, 3), np.float64)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_mm)

        rms_px = self._solve_pnp_planar(
            objp, refined.reshape(-1, 2), frame_bgr.shape, already_undistorted=already_undistorted
        )
        self.pnp_method = f"PnP Tablero {cols}x{rows} ({square_size_mm:.1f}mm)"
        return rms_px, refined

    def estimar_pose_pnp_4_puntos(self, img_pts_px, width_mm, height_mm, frame_shape, already_undistorted=False):
        if len(img_pts_px) != 4:
            raise ValueError("Se requieren exactamente 4 puntos imagen.")
        w_mm = float(width_mm)
        h_mm = float(height_mm)
        objp = np.array([
            [0.0, 0.0, 0.0],
            [w_mm, 0.0, 0.0],
            [w_mm, h_mm, 0.0],
            [0.0, h_mm, 0.0],
        ], dtype=np.float64)

        rms_px = self._solve_pnp_planar(objp, img_pts_px, frame_shape, already_undistorted=already_undistorted)
        self.pnp_method = f"PnP 4 puntos ({w_mm:.1f}x{h_mm:.1f}mm)"
        return rms_px

    def save(self):
        self.calib_path = resolve_config_file_path(
            HILADO_OPTICAL_CALIB_FILENAME, base_dir=self.base_dir, for_write=True
        )
        data = {
            "calib_width": int(self.calib_width),
            "calib_height": int(self.calib_height),
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "intrinsic_calibrated": bool(self.intrinsic_calibrated),
            "intrinsic_rms": float(self.intrinsic_rms),
            "rvec": self.rvec.ravel().tolist(),
            "tvec": self.tvec.ravel().tolist(),
            "pnp_calibrated": bool(self.pnp_calibrated),
            "pnp_rms_px": float(self.pnp_rms_px),
            "pnp_method": self.pnp_method,
            "undistort_enabled": bool(self.undistort_enabled),
        }
        with open(self.calib_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    def load(self):
        if not os.path.exists(self.calib_path):
            return False
        try:
            with open(self.calib_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.calib_width = int(data.get("calib_width", self.calib_width))
            self.calib_height = int(data.get("calib_height", self.calib_height))
            if "camera_matrix" in data:
                self.camera_matrix = np.asarray(data["camera_matrix"], dtype=np.float64).reshape(3, 3)
            if "dist_coeffs" in data:
                self.dist_coeffs = np.asarray(data["dist_coeffs"], dtype=np.float64).reshape(-1)[:5]
            self.intrinsic_calibrated = bool(data.get("intrinsic_calibrated", False))
            self.intrinsic_rms = float(data.get("intrinsic_rms", 0.0))
            if "rvec" in data:
                self.rvec = np.asarray(data["rvec"], dtype=np.float64).reshape(3, 1)
            if "tvec" in data:
                self.tvec = np.asarray(data["tvec"], dtype=np.float64).reshape(3, 1)
            self.pnp_calibrated = bool(data.get("pnp_calibrated", False))
            self.pnp_rms_px = float(data.get("pnp_rms_px", 0.0))
            self.pnp_method = str(data.get("pnp_method", self.pnp_method))
            self.undistort_enabled = bool(data.get("undistort_enabled", True))
            self._invalidate_cache()
            return True
        except Exception as e:
            print(f"Aviso: no se pudo cargar calibración óptica: {e}")
            return False
