"""Núcleo compartido: movimiento, cobertura, detector tiled y sesión de lavado."""
from time import perf_counter
import warnings

import cv2
import numpy as np

from .config import project_path
from .report import DirtinessSession, classify
from .tracker import FajaTracker
from ..tiler_detector import BOX_COLORS, TiledImpurityDetector, tile_grid


class LavadoDetector:
    def __init__(self, config):
        self.config = config
        self.weights = project_path(config['detection']['weights'])
        self.detector = None
        self.path = None
        self.fallback_note = ''

    @property
    def description(self):
        if self.path is None:
            return str(self.weights)
        return f"{self.path.name} ({'TensorRT' if self.path.suffix == '.engine' else 'PyTorch'} / {self.detector.device})"

    def _load(self, path):
        params = self.config['detection']
        self.detector = TiledImpurityDetector(path, tile_batch_size=params['batch_size'],
                                              device=params['device'], warmup_batches=2)
        self.path = path

    def _ensure_loaded(self):
        params = self.config['detection']
        if self.detector is None:
            engine = self.weights.with_suffix('.engine')
            candidate = engine if params['prefer_engine'] and engine.is_file() else self.weights
            try:
                self._load(candidate)
            except Exception as exc:
                if candidate.suffix != '.engine' or not self.weights.with_suffix('.pt').is_file():
                    raise
                self.fallback_note = f"TensorRT no disponible; usando PyTorch: {exc}"
                warnings.warn(self.fallback_note)
                self._load(self.weights.with_suffix('.pt'))

    def warmup(self):
        self._ensure_loaded()
        params = self.config['detection']
        blank = np.zeros((640,640,3),np.uint8)
        try:
            for _ in range(2):
                self.detector._predict([blank]*self.detector.tile_batch_size, params['base_conf'], params['nms_iou'])
            self.detector.warmup_batches = 0
        except Exception as exc:
            if self.path.suffix != '.engine' or not self.weights.with_suffix('.pt').is_file():
                raise
            self.fallback_note = f'Warm-up TensorRT falló; usando PyTorch: {exc}'
            warnings.warn(self.fallback_note)
            self._load(self.weights.with_suffix('.pt'))
            self.warmup()

    def predict(self, frame, static=False):
        self._ensure_loaded()
        params = self.config['detection']
        kwargs = dict(conf_particle=params['conf_particle'], conf_straw=params['conf_straw'],
                      base_conf=params['base_conf'], retain_low=not static,
                      roi=self.config['camera']['roi'], dedup='cross_tile_merge' if static else 'batched_nms',
                      class_agnostic=params['class_agnostic'], nms_iou=params['nms_iou'])
        try:
            return self.detector.predict_frame(frame, **kwargs)
        except Exception as exc:
            if self.path.suffix != '.engine' or not self.weights.with_suffix('.pt').is_file():
                raise
            self.fallback_note = f"Motor TensorRT incompatible; usando PyTorch: {exc}"
            warnings.warn(self.fallback_note)
            self._load(self.weights.with_suffix('.pt'))
            return self.detector.predict_frame(frame, **kwargs)


class MotionCoverage:
    def __init__(self, config):
        self.config = config
        self.previous = self.window = None
        self.previous_active = False

    def reset(self):
        self.previous = self.window = None
        self.previous_active = False

    def observe(self, frame):
        height, width = frame.shape[:2]
        roi = self.config['camera']['roi'] or [0, 0, width, height]
        # También valida que cada dimensión de ROI permita un tile nativo.
        tile_grid(height, width, tuple(roi))
        x1, y1, x2, y2 = roi
        crop = frame[y1:y2, x1:x2]
        small_h = max(16, round(crop.shape[0]*320/crop.shape[1]))
        gray = cv2.cvtColor(cv2.resize(crop, (320, small_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        params = self.config['coverage']
        mode = cv2.THRESH_BINARY + (cv2.THRESH_OTSU if params['mode'] == 'otsu' else 0)
        threshold, mask = cv2.threshold(gray, 0 if params['mode'] == 'otsu' else params['fixed_luma_threshold'], 255, mode)
        if params['mode'] == 'otsu':
            # Otsu puro clasifica una faja oscura uniforme como 100% de fibra.
            _, mask = cv2.threshold(gray, max(threshold, params['fixed_luma_threshold']), 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        coverage = float(np.mean(mask > 0))
        active = coverage >= params['min_coverage']
        new_segment = active and self.previous is not None and not self.previous_active
        current = gray.astype(np.float32)
        first = self.previous is None or self.previous.shape != current.shape or not self.previous_active or not active
        motion, response, valid = (0., 0.), 1., True
        if first:
            self.window = cv2.createHanningWindow((320, small_h), cv2.CV_32F)
        else:
            # phaseCorrelate puede modificar sus entradas al aplicar la ventana.
            shift, response = cv2.phaseCorrelate(self.previous.copy(), current.copy(), self.window)
            motion = (shift[0]*(x2-x1)/320, shift[1]*(y2-y1)/small_h)
            t = self.config['tracking']
            valid = bool(np.isfinite([*motion, response]).all() and response >= t['phase_corr_min_response']
                         and abs(motion[0]) <= t['max_motion_fraction']*(x2-x1)
                         and abs(motion[1]) <= t['max_motion_fraction']*(y2-y1))
            if not valid or np.linalg.norm(motion) < .25:
                motion = (0., 0.)
        self.previous = current.copy()
        self.previous_active = active
        return dict(coverage=coverage, mask=mask, motion=motion, valid_motion=valid,
                    response=response, dimensions=(x2-x1, y2-y1), first=first, roi=roi,
                    new_segment=new_segment)


def incoming_coverage(observation, axis):
    dx, dy = observation['motion']
    mask, dimensions = observation['mask'], observation['dimensions']
    if axis == 'auto':
        axis = 'x' if abs(dx) > abs(dy) else 'y'
    if axis == 'x':
        span = min(mask.shape[1], max(1, round(abs(dx)*mask.shape[1]/dimensions[0])))
        strip = mask[:, :span] if dx > 0 else mask[:, -span:]
    else:
        span = min(mask.shape[0], max(1, round(abs(dy)*mask.shape[0]/dimensions[1])))
        strip = mask[:span, :] if dy > 0 else mask[-span:, :]
    return float(np.mean(strip > 0))


class FajaPipeline:
    def __init__(self, config, detector=None, source='cámara'):
        self.config, self.source = config, source
        self.detector = detector or LavadoDetector(config)
        self.analysis = MotionCoverage(config)
        self.tracker = FajaTracker(config)
        self.session = None
        self.last_timestamp = None
        self.final_snapshot = None

    def reset(self, counting=False):
        self.analysis.reset()
        self.tracker.reset()
        self.last_timestamp = None
        self.final_snapshot = None
        self.session = DirtinessSession(self.config, {'source': self.source}) if counting else None

    def process(self, frame, timestamp, *, detections=None, metrics=None, static=False):
        started = perf_counter()
        simulated = detections is not None
        obs = self.analysis.observe(frame)
        if detections is None:
            detections, metrics = self.detector.predict(frame, static=static)
        metrics = metrics or {'tiles': tile_grid(*frame.shape[:2], tuple(obs['roi']))}
        high = [d for d in detections if d['score'] >= self.config['detection']['conf_particle' if d['class_id'] == 0 else 'conf_straw']]
        active = obs['coverage'] >= self.config['coverage']['min_coverage']
        # Usar parche alrededor del centro evita excluir la propia impureza oscura.
        def near_fiber(det):
            x1, y1, x2, y2 = det['bbox_xyxy']
            roi = obs['roi']
            mx = round(((x1+x2)/2-roi[0])*obs['mask'].shape[1]/obs['dimensions'][0])
            my = round(((y1+y2)/2-roi[1])*obs['mask'].shape[0]/obs['dimensions'][1])
            if not 0 <= mx < obs['mask'].shape[1] or not 0 <= my < obs['mask'].shape[0]:
                return False
            patch = obs['mask'][max(0,my-3):my+4, max(0,mx-3):mx+4]
            return bool(np.any(patch))
        detections = [d for d in detections if near_fiber(d)] if active else []
        high = [d for d in high if near_fiber(d)] if active else []
        instantaneous = [sum(d['class_id'] == cls for d in high) for cls in (0, 1)]
        dt = max(0., timestamp-self.last_timestamp) if self.last_timestamp is not None else 0.
        self.last_timestamp = timestamp
        tracks = []
        if static:
            area = obs['coverage']
            counts = dict(particle=instantaneous[0], straw=instantaneous[1])
            doi = sum(self.config['scoring'][key]*counts[name] for key, name in
                      (('w_particle', 'particle'), ('w_straw', 'straw')))/area if active else 0.
            verdict, action = classify(doi, counts['straw']/area if active else 0., self.config['scoring'])
            state = dict(**counts, total=sum(counts.values()), area=area, doi=doi,
                         d_particle=counts['particle']/area if active else 0.,
                         d_straw=counts['straw']/area if active else 0., coverage=area,
                         state=verdict if active else 'FAJA VACÍA', verdict=verdict if active else 'SIN MUESTRA',
                         action=action, finalized=False, static=True)
            tracks = [dict(**d, id=i+1, validated=True) for i, d in enumerate(high)]
        elif self.session is not None and self.session.end_time is None:
            if obs['new_segment']:
                self.tracker.begin_segment()
            # Ante reversa sostenida se suspende el conteo; el reporte queda marcado.
            if not self.session.reversed:
                summary = self.tracker.update(detections if active and obs['valid_motion'] else [],
                                              obs['motion'], max(dt, .001))
            else:
                summary = self.tracker.summary()
            tracks = summary['tracks']
            self.session.metadata.update(model='Detecciones sintéticas (sin YOLO)' if simulated else self.detector.description,
                                         resolution=f'{frame.shape[1]}x{frame.shape[0]}', tiles=len(metrics['tiles']))
            state = self.session.update(obs['coverage'], summary, instantaneous, dt, obs['motion'],
                                        obs['valid_motion'], obs['dimensions'],
                                        incoming_coverage(obs, self.session.axis), new_segment=obs['new_segment'])
        elif self.final_snapshot is not None:
            state = dict(self.final_snapshot)
        else:
            state = dict(particle=0, straw=0, total=0, area=0., doi=0., d_particle=0., d_straw=0.,
                         coverage=obs['coverage'], state='ESPERANDO' if active else 'FAJA VACÍA', finalized=False)
            tracks = [dict(**d, id=0, validated=False) for d in high]
        elapsed = (perf_counter()-started)*1000
        state.update(ms=elapsed, fps=1000/max(.001, elapsed), response=obs['response'],
                     counting=self.session is not None and self.session.end_time is None,
                     tiles=len(metrics['tiles']), model='Detecciones sintéticas (sin YOLO)' if simulated else self.detector.description)
        if self.session is not None and self.session.end_time is None:
            self.session.latency_ms = elapsed
            self.session.processing_ms += elapsed
        return render_tracking(frame, tracks, state), state

    def finish(self, output_dir=None):
        if self.session is None:
            raise ValueError('Primero inicia el conteo.')
        if not self.session.frames:
            raise ValueError('La sesión aún no tiene frames procesados.')
        path = self.session.write_report(output_dir)
        self.final_snapshot = self.session.snapshot()
        return path, self.final_snapshot


def render_tracking(frame, tracks, state):
    # Anotar directamente sobre la copia reducida; tracking sigue en coordenadas nativas.
    scale = min(1., 1280/frame.shape[1])
    canvas = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for track in tracks:
        x1, y1, x2, y2 = [round(v*scale) for v in track['bbox_xyxy']]
        color = BOX_COLORS[track['class_id']] if track['validated'] else (150,150,150)
        cv2.rectangle(canvas, (x1,y1), (x2,y2), color, 2)
        cv2.putText(canvas, f"#{track['id']}" if track['id'] else '?', (x1, max(65,y1-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0,0), (canvas.shape[1],57), (25,25,25), -1)
    lines = [f"LAVADO/ESCARMENADO [{'CONTANDO' if state.get('counting') else 'ESPERA'}] | Straw: {state['straw']} Particle: {state['particle']} DOI: {state['doi']:.1f}",
             f"{state['state']} | Cobertura: {state['coverage']:.0%} | Fibra: {state['area']:.2f} fr-eq | {state['fps']:.1f} FPS"]
    for i, line in enumerate(lines):
        cv2.putText(canvas, line.encode('ascii','replace').decode(), (8,20+i*25),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, (240,240,240), 1, cv2.LINE_AA)
    return canvas
