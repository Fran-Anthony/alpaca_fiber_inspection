"""Tracking multi-objeto anti-duplicados (Húngaro + Kalman + GIoU + Re-ID)."""

from dataclasses import dataclass
import numpy as np

from app.utils import normalize_class_label


def _hungarian_assignment(cost_matrix):
    """Algoritmo Húngaro (Kuhn-Munkres) en NumPy puro para asignación óptima 1-a-1."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.size == 0:
        return []

    n_rows, n_cols = cost.shape
    transposed = False
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = cost.shape
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)

        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            cur_row = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cur_row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break

        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignments = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r, c = int(p[j] - 1), int(j - 1)
            assignments.append((c, r) if transposed else (r, c))
    return assignments


def _bbox_iou(box_a, box_b):
    """Calcula IoU entre dos cajas (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-9 else 0.0


def _bbox_giou(box_a, box_b):
    """Calcula Generalized IoU (GIoU) en [-1, 1] para asociar cajas cercanas aunque no se traslapen."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    iou = _bbox_iou(box_a, box_b)

    cx1 = min(ax1, bx1)
    cy1 = min(ay1, by1)
    cx2 = max(ax2, bx2)
    cy2 = max(ay2, by2)
    c_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    if c_area <= 1e-9:
        return iou

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(iou - ((c_area - union) / c_area))


def _suppress_duplicate_detections(detections, iou_thresh=0.40, center_ratio_thresh=0.45):
    """
    Suprime detecciones duplicadas dentro del mismo frame (NMS espacial intra-frame)
    cuando dos cajas de la misma clase tienen alto IoU o sus centroides están
    cercanos respecto a la diagonal de la caja.
    """
    if len(detections) <= 1:
        return detections

    ordered = sorted(detections, key=lambda d: d["conf"], reverse=True)
    kept = []
    for det in ordered:
        bx1, by1, bx2, by2 = det["bbox_px"]
        diag_a = max(16.0, float(np.hypot(bx2 - bx1, by2 - by1)))
        cx_a, cy_a = det["centroid_px"]

        is_dup = False
        for prev in kept:
            if prev["cls_name"] != det["cls_name"]:
                continue
            iou = _bbox_iou(prev["bbox_px"], det["bbox_px"])
            if iou >= iou_thresh:
                is_dup = True
                break
            px1, py1, px2, py2 = prev["bbox_px"]
            diag_b = max(16.0, float(np.hypot(px2 - px1, py2 - py1)))
            cx_b, cy_b = prev["centroid_px"]
            dist = float(np.hypot(cx_a - cx_b, cy_a - cy_b))
            if dist <= center_ratio_thresh * max(diag_a, diag_b):
                is_dup = True
                break
        if not is_dup:
            kept.append(det)
    return kept


class Kalman2DPx:
    """Filtro de Kalman 2D con amortiguamiento de velocidad durante oclusiones/parpadeos."""

    def __init__(self, x_px, y_px):
        self.x = np.array([float(x_px), float(y_px), 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([225.0, 225.0, 400.0, 400.0]).astype(np.float64)
        self.F = np.array([
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 0.92, 0.0],
            [0.0, 0.0, 0.0, 0.92],
        ], dtype=np.float64)
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=np.float64)
        self.Q = np.diag([6.0, 6.0, 18.0, 18.0]).astype(np.float64)
        self.R = np.diag([20.0, 20.0]).astype(np.float64)
        self._I = np.eye(4, dtype=np.float64)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return float(self.x[0]), float(self.x[1])

    def update(self, meas_x, meas_y):
        z = np.array([float(meas_x), float(meas_y)], dtype=np.float64)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        self.P = (self._I - (K @ self.H)) @ self.P
        return float(self.x[0]), float(self.x[1])


@dataclass
class TrackUniversal:
    """Estado de tracking y validación única para cualquier proceso."""
    track_id: int
    cls_id: int
    cls_name: str
    kf: Kalman2DPx
    bbox_px: tuple
    centroid_px: tuple
    confidence: float
    hits: int = 1
    misses: int = 0
    counted: bool = False
    class_votes: dict = None
    ema_size: tuple = None

    def __post_init__(self):
        if self.class_votes is None:
            self.class_votes = {self.cls_name: 1}
        if self.ema_size is None:
            w = max(1.0, self.bbox_px[2] - self.bbox_px[0])
            h = max(1.0, self.bbox_px[3] - self.bbox_px[1])
            self.ema_size = (w, h)


class TrackerUniversalProceso:
    """
    Rastreador multi-objeto anti-duplicados con ventana espacial y temporal ampliada:
    1. Histéresis temporal configurable (min_hits frames para confirmar).
    2. Persistencia extendida (max_age frames) para absorber parpadeos de detección.
    3. Ventana espacial amplia (max_dist_px + factor diagonal + GIoU + Kalman).
    4. Memoria espacial de objetos ya contados (re-identificación ante
       desapariciones prolongadas) evitando contar dos o tres veces el mismo defecto.
    """

    def __init__(self, min_hits=4, max_age=45, max_dist_px=260.0, reid_memory_frames=180):
        self.min_hits = max(1, int(min_hits))
        self.max_age = max(1, int(max_age))
        self.max_dist_px = float(max_dist_px)
        self.reid_memory_frames = max(0, int(reid_memory_frames))
        self.reset()

    def reset(self):
        self.next_id = 1
        self.frame_step = 0
        self.tracks = []
        self.unique_counts = {}
        self.counted_records = {}
        self.counted_track_ids = set()
        self.recent_order = []
        self.counted_graveyard = []

    def reset_active_misses(self):
        self.tracks = [t for t in self.tracks if t.misses == 0]

    def _register_count(self, track):
        if track.counted or track.track_id in self.counted_track_ids:
            track.counted = True
            return
        best_cls = max(track.class_votes.items(), key=lambda kv: kv[1])[0]
        track.cls_name = best_cls
        track.counted = True
        self.counted_track_ids.add(track.track_id)
        self.unique_counts[best_cls] = self.unique_counts.get(best_cls, 0) + 1
        self.recent_order.append(track.track_id)
        self.counted_records[track.track_id] = {
            "id": track.track_id,
            "cls_name": best_cls,
        }

    def _archive_to_graveyard(self, tr):
        if not tr.counted or self.reid_memory_frames <= 0:
            return
        self.counted_graveyard.append({
            "track_id": tr.track_id,
            "cls_id": tr.cls_id,
            "cls_name": tr.cls_name,
            "centroid_px": tr.centroid_px,
            "bbox_px": tr.bbox_px,
            "ema_size": tr.ema_size,
            "vx": float(tr.kf.x[2]),
            "vy": float(tr.kf.x[3]),
            "last_step": self.frame_step,
        })

    def _match_graveyard_reid(self, det):
        """
        Verifica si una detección nueva corresponde a un objeto ya contado dentro
        de la ventana espacial/temporal ampliada, evitando contarlo nuevamente.
        """
        if not self.counted_graveyard or self.reid_memory_frames <= 0:
            return None

        best_idx = -1
        best_score = 1e9
        dx1, dy1, dx2, dy2 = det["bbox_px"]
        det_diag = max(24.0, float(np.hypot(dx2 - dx1, dy2 - dy1)))

        for idx, g in enumerate(self.counted_graveyard):
            dt = self.frame_step - g["last_step"]
            if dt < 0 or dt > self.reid_memory_frames:
                continue
            if g["cls_name"] != det["cls_name"]:
                continue

            eff_dt = min(dt, 25)
            pred_x = g["centroid_px"][0] + g["vx"] * eff_dt
            pred_y = g["centroid_px"][1] + g["vy"] * eff_dt
            dist = float(np.hypot(det["centroid_px"][0] - pred_x, det["centroid_px"][1] - pred_y))
            dist_raw = float(np.hypot(det["centroid_px"][0] - g["centroid_px"][0], det["centroid_px"][1] - g["centroid_px"][1]))
            min_dist = min(dist, dist_raw)

            gx1, gy1, gx2, gy2 = g["bbox_px"]
            g_diag = max(24.0, float(np.hypot(gx2 - gx1, gy2 - gy1)))
            gate = max(self.max_dist_px * 1.15, 2.20 * max(det_diag, g_diag))
            iou = _bbox_iou(g["bbox_px"], det["bbox_px"])

            if min_dist <= gate or iou >= 0.10:
                score = (min_dist / gate) - 0.5 * iou
                if score < best_score:
                    best_score = score
                    best_idx = idx

        if best_idx >= 0:
            rec = self.counted_graveyard.pop(best_idx)
            return rec["track_id"]
        return None

    def update(self, detections):
        self.frame_step += 1

        if self.counted_graveyard:
            self.counted_graveyard = [
                g for g in self.counted_graveyard
                if (self.frame_step - g["last_step"]) <= self.reid_memory_frames
            ]

        detections = _suppress_duplicate_detections(detections)

        pred_positions = []
        pred_boxes = []
        for tr in self.tracks:
            px, py = tr.kf.predict()
            pred_positions.append((px, py))
            ew, eh = tr.ema_size
            pred_boxes.append((px - 0.5 * ew, py - 0.5 * eh, px + 0.5 * ew, py + 0.5 * eh))

        n_tr = len(self.tracks)
        n_det = len(detections)
        matched_tr = set()
        matched_det = set()

        if n_tr > 0 and n_det > 0:
            BIG_COST = 1e6
            cost_mat = np.full((n_tr, n_det), BIG_COST, dtype=np.float64)

            for i, tr in enumerate(self.tracks):
                px, py = pred_positions[i]
                pbox = pred_boxes[i]
                tr_diag = max(24.0, float(np.hypot(tr.ema_size[0], tr.ema_size[1])))

                for j, det in enumerate(detections):
                    dx = det["centroid_px"][0] - px
                    dy = det["centroid_px"][1] - py
                    dist_pred = float(np.hypot(dx, dy))
                    dist_last = float(np.hypot(
                        det["centroid_px"][0] - tr.centroid_px[0],
                        det["centroid_px"][1] - tr.centroid_px[1],
                    ))
                    dist_px = min(dist_pred, dist_last)

                    dx1, dy1, dx2, dy2 = det["bbox_px"]
                    det_diag = max(24.0, float(np.hypot(dx2 - dx1, dy2 - dy1)))

                    adaptive_gate = max(self.max_dist_px, 2.35 * max(tr_diag, det_diag))
                    iou = max(_bbox_iou(tr.bbox_px, det["bbox_px"]), _bbox_iou(pbox, det["bbox_px"]))
                    giou = _bbox_giou(pbox, det["bbox_px"])
                    same_cls = (tr.cls_name == det["cls_name"])

                    stability_bonus = -0.10 if tr.counted else 0.0

                    if same_cls:
                        if dist_px <= adaptive_gate or iou >= 0.05 or giou >= 0.05:
                            norm_dist = dist_px / adaptive_gate
                            cost_mat[i, j] = (
                                0.55 * norm_dist
                                + 0.30 * (1.0 - iou)
                                + 0.15 * (0.5 * (1.0 - giou))
                                + stability_bonus
                            )
                    elif iou >= 0.40:
                        cost_mat[i, j] = 0.70 * (dist_px / adaptive_gate) + 0.30 * (1.0 - iou) + 0.35

            for r, c in _hungarian_assignment(cost_mat):
                if cost_mat[r, c] < BIG_COST * 0.5:
                    matched_tr.add(r)
                    matched_det.add(c)
                    tr = self.tracks[r]
                    det = detections[c]

                    cx_px, cy_px = tr.kf.update(det["centroid_px"][0], det["centroid_px"][1])
                    tr.bbox_px = det["bbox_px"]
                    tr.centroid_px = (cx_px, cy_px)
                    tr.confidence = det["conf"]
                    tr.hits += 1
                    tr.misses = 0
                    tr.class_votes[det["cls_name"]] = tr.class_votes.get(det["cls_name"], 0) + 1

                    w_new = max(1.0, det["bbox_px"][2] - det["bbox_px"][0])
                    h_new = max(1.0, det["bbox_px"][3] - det["bbox_px"][1])
                    tr.ema_size = (
                        0.75 * tr.ema_size[0] + 0.25 * w_new,
                        0.75 * tr.ema_size[1] + 0.25 * h_new,
                    )

                    if not tr.counted and tr.hits >= self.min_hits:
                        self._register_count(tr)

        surviving = []
        for i, tr in enumerate(self.tracks):
            if i not in matched_tr:
                tr.misses += 1
            if tr.misses <= self.max_age:
                surviving.append(tr)
            else:
                self._archive_to_graveyard(tr)
        self.tracks = surviving

        for j, det in enumerate(detections):
            if j in matched_det:
                continue

            reid_track_id = self._match_graveyard_reid(det)
            kf = Kalman2DPx(det["centroid_px"][0], det["centroid_px"][1])

            if reid_track_id is not None:
                tr = TrackUniversal(
                    track_id=reid_track_id,
                    cls_id=det["cls_id"],
                    cls_name=det["cls_name"],
                    kf=kf,
                    bbox_px=det["bbox_px"],
                    centroid_px=det["centroid_px"],
                    confidence=det["conf"],
                    hits=self.min_hits,
                    misses=0,
                    counted=True,
                )
            else:
                tr = TrackUniversal(
                    track_id=self.next_id,
                    cls_id=det["cls_id"],
                    cls_name=det["cls_name"],
                    kf=kf,
                    bbox_px=det["bbox_px"],
                    centroid_px=det["centroid_px"],
                    confidence=det["conf"],
                    hits=1,
                    misses=0,
                    counted=False,
                )
                self.next_id += 1
                if self.min_hits <= 1:
                    self._register_count(tr)

            self.tracks.append(tr)

        return self.get_summary()

    def get_summary(self):
        active_visible = [t for t in self.tracks if t.misses == 0]
        recent = [self.counted_records[tid] for tid in self.recent_order[-6:] if tid in self.counted_records]
        recent.reverse()
        counts_copy = dict(self.unique_counts)
        return {
            "counts": counts_copy,
            "total_unique": int(sum(counts_copy.values())),
            "active_in_frame": len(active_visible),
            "active_tracks": active_visible,
            "recent_records": recent,
        }


def extraer_detecciones_para_tracking(res, frame_shape, class_names):
    """Extrae detecciones normalizadas en píxeles para el tracker universal."""
    if res.boxes is None or len(res.boxes) == 0:
        return []

    h, w = frame_shape[:2]
    detections = []
    for box in res.boxes:
        cls_id = int(box.cls[0])
        raw_label = class_names.get(cls_id, str(cls_id)) if isinstance(class_names, dict) else class_names[cls_id]
        cls_name = normalize_class_label(raw_label)
        conf = float(box.conf[0])
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        x1 = max(0.0, min(x1, w - 1.0))
        y1 = max(0.0, min(y1, h - 1.0))
        x2 = max(0.0, min(x2, w - 1.0))
        y2 = max(0.0, min(y2, h - 1.0))
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        detections.append({
            "cls_id": cls_id,
            "cls_name": cls_name,
            "conf": conf,
            "bbox_px": (x1, y1, x2, y2),
            "centroid_px": (cx, cy),
        })
    return detections
