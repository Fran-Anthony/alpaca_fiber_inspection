"""Tracking en píxeles, independiente de Qt y de la geometría de Hilado."""
from dataclasses import dataclass, field

import numpy as np


class KalmanPixels:
    """Velocidad residual respecto a la faja; el avance se aplica una sola vez."""

    def __init__(self, center):
        self.state = np.array([*center, 0., 0.], dtype=float)
        self.cov = np.diag([25., 25., 100., 100.])

    def predict(self, dt, motion):
        transition = np.eye(4)
        transition[0, 2] = transition[1, 3] = dt
        self.state = transition @ self.state
        self.state[:2] += motion
        self.cov = transition @ self.cov @ transition.T + np.diag([1., 1., 4., 4.]) * max(dt, .01)
        return self.state[:2].copy()

    def update(self, center):
        innovation = np.asarray(center) - self.state[:2]
        gain = np.linalg.solve(self.cov[:2, :2] + np.eye(2)*1.5, self.cov[:2, :].copy()).T
        self.state += gain @ innovation
        self.cov = (np.eye(4) - gain @ np.eye(4)[:2]) @ self.cov


@dataclass
class BeltTrack:
    id: int
    box: np.ndarray
    kf: KalmanPixels
    hits: int = 1
    misses: int = 0
    counted: bool = False
    cls: int = 0
    votes: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)
    confidence: float = 0.

    def vote(self, detection):
        cls, score = detection['class_id'], detection['score']
        self.votes[cls] = self.votes.get(cls, 0) + 1
        self.scores[cls] = self.scores.get(cls, 0.) + score
        self.confidence = score
        if not self.counted:
            self.cls = max(self.votes, key=lambda c: (self.votes[c], self.scores[c]))


class FajaTracker:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.tracks = []
        self.next_id = 1
        self.counts = {0: 0, 1: 0}
        self.offset = np.zeros(2)
        # Memoria espacial de objetos ya contados, en coordenadas de material.
        self.records = {}
        self.buckets = {}

    def begin_segment(self):
        """Tras un intervalo sin fibra, el siguiente paquete es material nuevo."""
        counts, next_id = dict(self.counts), self.next_id
        self.reset()
        self.counts, self.next_id = counts, next_id

    def _remember(self, track):
        box = track.box - np.tile(self.offset, 2)
        center = (box[:2] + box[2:]) / 2
        bucket = tuple(np.floor(center / 120).astype(int))
        previous = self.records.get(track.id)
        if previous:
            self.buckets[previous[2]].discard(track.id)
        self.records[track.id] = (box.copy(), track.cls, bucket)
        self.buckets.setdefault(bucket, set()).add(track.id)

    def _recover(self, box, active_ids):
        world = box - np.tile(self.offset, 2)
        bucket = np.floor(((world[:2]+world[2:])/2) / 120).astype(int)
        candidates = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                candidates.update(self.buckets.get((bucket[0]+dx, bucket[1]+dy), ()))
        best, best_iou = None, self.config['tracking']['reid_iou']
        for identifier in candidates - active_ids:
            iou = _bbox_iou(world, self.records[identifier][0])
            if iou >= best_iou:
                best, best_iou = identifier, iou
        return best

    def update(self, detections, motion=(0., 0.), dt=1/15):
        self.offset += motion
        params = self.config['tracking']
        for tr in self.tracks:
            old = (tr.box[:2]+tr.box[2:])/2
            new = tr.kf.predict(max(dt, .001), motion)
            tr.box += np.tile(new-old, 2)

        high, low = [], []
        for det in detections:
            threshold = self.config['detection']['conf_particle' if det['class_id'] == 0 else 'conf_straw']
            if det['score'] >= threshold:
                high.append(det)
            elif det['score'] >= self.config['detection']['base_conf']:
                low.append(det)
        matched_tracks = set()

        def associate(candidates):
            indices = [i for i in range(len(self.tracks)) if i not in matched_tracks]
            if not indices or not candidates:
                return set()
            costs = np.full((len(indices), len(candidates)), 1e6)
            for row, index in enumerate(indices):
                tr = self.tracks[index]
                for col, det in enumerate(candidates):
                    box = np.asarray(det['bbox_xyxy'])
                    distance = np.linalg.norm((box[:2]+box[2:])/2 - tr.kf.state[:2])
                    iou = _bbox_iou(tr.box, box)
                    cross = det['class_id'] != tr.cls
                    if distance <= params['max_dist_px'] and (not cross or iou >= .5):
                        costs[row, col] = .65*distance/params['max_dist_px'] + .35*(1-iou) + .25*cross
            used = set()
            for row, col in _hungarian_assignment(costs):
                if costs[row, col] >= 1e5:
                    continue
                index, det = indices[row], candidates[col]
                tr = self.tracks[index]
                tr.box = np.asarray(det['bbox_xyxy'], dtype=float).copy()
                tr.kf.update((tr.box[:2]+tr.box[2:])/2)
                tr.hits += 1
                tr.misses = 0
                tr.vote(det)
                matched_tracks.add(index)
                used.add(col)
            return used

        used_high = associate(high)
        associate(low)  # Low nunca crea nuevos tracks.
        for index, tr in enumerate(self.tracks):
            if index not in matched_tracks:
                tr.misses += 1
        self.tracks = [tr for tr in self.tracks if tr.misses <= params['max_age']]
        active_ids = {tr.id for tr in self.tracks}
        for index, det in enumerate(high):
            if index in used_high:
                continue
            box = np.asarray(det['bbox_xyxy'], dtype=float).copy()
            recovered = self._recover(box, active_ids)
            identifier = recovered if recovered is not None else self.next_id
            if recovered is None:
                self.next_id += 1
            tr = BeltTrack(identifier, box, KalmanPixels((box[:2]+box[2:])/2))
            if recovered is not None:
                tr.counted, tr.cls = True, self.records[identifier][1]
                tr.hits = params['min_hits']
            tr.vote(det)
            self.tracks.append(tr)
            active_ids.add(identifier)

        for tr in self.tracks:
            if not tr.counted and tr.misses == 0 and tr.hits >= params['min_hits']:
                tr.counted = True
                self.counts[tr.cls] += 1
            if tr.counted and tr.misses == 0:
                self._remember(tr)
        return self.summary()

    def summary(self):
        return {'particle': self.counts[0], 'straw': self.counts[1],
                'tracks': [dict(id=tr.id, bbox_xyxy=tr.box.tolist(), class_id=tr.cls,
                                validated=tr.counted, score=tr.confidence, hits=tr.hits)
                           for tr in self.tracks if tr.misses == 0]}


def _hungarian_assignment(cost_matrix):
    """
    Algoritmo Húngaro (Kuhn-Munkres) en NumPy puro para asignación óptima 1-a-1.
    Acepta matrices rectangulares (n_rows x n_cols) y devuelve pares (row_idx, col_idx).
    """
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
        row_cost = cost[i - 1]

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
