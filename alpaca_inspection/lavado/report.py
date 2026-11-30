"""Acumulación de sesiones e informe operativo UTF-8, sin dependencias de Qt."""
from datetime import datetime, timedelta
import json
import math

import numpy as np

from .config import project_path


def classify(doi, straw_density, scoring):
    if doi >= scoring['T2_reproceso'] or straw_density >= scoring['S2_straw_reproceso']:
        return 'REPROCESO', 'Reprocesar antes de continuar; revisar presencia de pajilla.'
    if doi >= scoring['T1_apta'] or straw_density >= scoring['S1_straw_obs']:
        return 'OBSERVADA', 'Revisar velocidad y parámetros de limpieza.'
    return 'APTA', 'Fibra apta según los umbrales operativos configurados.'


class DirtinessSession:
    def __init__(self, config, metadata=None):
        self.config = config
        self.metadata = metadata or {}
        self.start_time = datetime.now().astimezone()
        self.end_time = None
        self.frames = self.active_frames = self.invalid_motion_frames = 0
        self.duration = self.active_seconds = self.empty_seconds = 0.
        self.coverage_sum = 0.
        self.area = 0.
        self.started_area = False
        self.segments = 0
        self.samples = []
        self.max_instantaneous = 0.
        self.cached_p90 = None
        self.peaks = []
        self.counts = {'particle': 0, 'straw': 0}
        self.axis = config['camera']['belt_axis']
        self.direction = 0
        self.pending_motion = np.zeros(2)
        self.reverse_distance = 0.
        self.reversed = False
        self.coverage = 0.
        self.last_valid = True
        self.latency_ms = 0.
        self.processing_ms = 0.

    def update(self, coverage, counts, instantaneous, dt, motion, valid_motion,
               dimensions, incoming_coverage=None, latency_ms=0., new_segment=False):
        if self.end_time is not None:
            return self.snapshot()
        self.frames += 1
        self.duration += max(0., dt)
        self.coverage, self.latency_ms = coverage, latency_ms
        self.counts = {key: int(counts[key]) for key in self.counts}
        active = coverage >= self.config['coverage']['min_coverage']
        self.last_valid = valid_motion
        if not active:
            self.empty_seconds += max(0., dt)
            return self.snapshot()
        self.active_frames += 1
        self.active_seconds += max(0., dt)
        self.coverage_sum += coverage
        if not self.started_area or new_segment:
            self.area += coverage  # Incluye el área inicial de cada paquete de fibra.
            self.started_area = True
            self.segments += 1
        if valid_motion:
            dx, dy = motion
            if self.direction == 0:
                self.pending_motion += motion
                dx, dy = self.pending_motion
            if self.axis == 'auto' and math.hypot(dx, dy) >= self.config['tracking']['min_motion_px']:
                self.axis = 'x' if abs(dx) > abs(dy) else 'y'
            if self.axis != 'auto':
                advance = dx if self.axis == 'x' else dy
                if self.direction == 0 and abs(advance) >= self.config['tracking']['min_motion_px']:
                    self.direction = 1 if advance > 0 else -1
                    self.pending_motion[:] = 0
                signed = advance*self.direction
                if signed < 0:
                    self.reverse_distance += -signed
                elif signed > 0:
                    # Recuperar retrocesos pequeños antes de sumar material nuevo.
                    recovered = min(signed, self.reverse_distance)
                    self.reverse_distance -= recovered
                    signed -= recovered
                if self.reverse_distance > max(6., 3*self.config['tracking']['min_motion_px']):
                    self.reversed = True
                if signed > 0 and not self.reversed:
                    length = dimensions[0 if self.axis == 'x' else 1]
                    self.area += (coverage if incoming_coverage is None else incoming_coverage)*signed/length
        else:
            self.invalid_motion_frames += 1
        scoring = self.config['scoring']
        inst = (scoring['w_particle']*instantaneous[0] + scoring['w_straw']*instantaneous[1])/coverage
        self.samples.append(inst)
        self.max_instantaneous = max(self.max_instantaneous, inst)
        moment = dict(seconds=self.duration, doi=inst, particle=instantaneous[0],
                      straw=instantaneous[1], coverage=coverage)
        separation = self.config['report']['top_separation_s']
        nearby = [p for p in self.peaks if abs(p['seconds']-moment['seconds']) < separation]
        if not nearby or inst > max(p['doi'] for p in nearby):
            self.peaks = [p for p in self.peaks if p not in nearby] + [moment]
            self.peaks = sorted(self.peaks, key=lambda p: p['doi'], reverse=True)[:3]
        return self.snapshot()

    def snapshot(self):
        # P90 se usa en el informe: evitar recorrer toda la sesión en cada frame.
        if self.end_time is not None and self.cached_p90 is None:
            self.cached_p90 = float(np.percentile(self.samples,90)) if self.samples else 0.
        area = self.area
        densities = {key: value/area if area > 0 else 0. for key, value in self.counts.items()}
        scoring = self.config['scoring']
        doi = scoring['w_particle']*densities['particle'] + scoring['w_straw']*densities['straw']
        verdict, action = classify(doi, densities['straw'], scoring)
        if self.reversed:
            verdict, action = 'REVERSA — REINICIAR', 'Reiniciar la evaluación tras invertir la faja.'
        elif self.invalid_motion_frames:
            verdict, action = 'MEDICIÓN INCOMPLETA', 'Revisar textura, iluminación y velocidad; repetir la medición.'
        elif not self.active_frames:
            verdict, action = 'SIN MUESTRA', 'No se evaluó suficiente fibra.'
        elif self.active_frames < self.config['tracking']['min_hits']:
            verdict, action = 'MUESTRA INSUFICIENTE', 'Procesar más frames para validar el tracking.'
        state = verdict
        if self.end_time is None and self.coverage < self.config['coverage']['min_coverage']:
            state = 'FAJA VACÍA'
        return dict(**self.counts, total=sum(self.counts.values()), area=area, doi=doi,
                    d_particle=densities['particle'], d_straw=densities['straw'],
                    coverage=self.coverage, state=state, verdict=verdict, action=action,
                    frames=self.frames, active_frames=self.active_frames, segments=self.segments,
                    empty_frames=self.frames-self.active_frames, duration=self.duration,
                    active_seconds=self.active_seconds, empty_seconds=self.empty_seconds,
                    invalid_motion_frames=self.invalid_motion_frames,
                    processing_fps=self.frames*1000/self.processing_ms if self.processing_ms else 0.,
                    mean_coverage=self.coverage_sum/max(1, self.active_frames),
                    p90=self.cached_p90 or 0., peak=self.max_instantaneous, tops=list(self.peaks),
                    fps=1000/self.latency_ms if self.latency_ms else 0., ms=self.latency_ms,
                    finalized=self.end_time is not None)

    def finish(self):
        if self.end_time is None:
            self.end_time = datetime.now().astimezone()
        return self.snapshot()

    def write_report(self, output_dir=None):
        self.finish()
        folder = project_path(output_dir or self.config['report']['output_dir'])
        folder.mkdir(parents=True, exist_ok=True)
        # Microsegundos + creación exclusiva: nunca sobreescribir otra evaluación.
        path = folder / f"reporte_fibra_{self.start_time:%Y%m%d_%H%M%S_%f}.txt"
        s, d, t = self.snapshot(), self.config['detection'], self.config['tracking']
        meta = self.metadata
        lines = ['='*70, 'REPORTE DE SUCIEDAD DE FIBRA DE ALPACA (ESCARMENADO / LAVADO)', '='*70,
                 f"Inicio              : {self.start_time:%Y-%m-%d %H:%M:%S %z}",
                 f"Fin                 : {self.end_time:%Y-%m-%d %H:%M:%S %z}",
                 f"Duración analizada  : {s['duration']:.2f} s (tiempo de la fuente)",
                 f"Modo / fuente       : {meta.get('source', 'sin especificar')}",
                 f"Modelo / backend    : {meta.get('model', 'sin especificar')}",
                 f"Incidencia           : {meta.get('error', 'ninguna')}",
                 f"Resolución / tiles  : {meta.get('resolution', '--')} | {meta.get('tiles', '--')}",
                 f"ROI / eje           : {self.config['camera']['roi']} | {self.axis}",
                 f"Detección           : base={d['base_conf']:.2f} | particle>={d['conf_particle']:.2f} | straw>={d['conf_straw']:.2f} | min_hits={t['min_hits']}",
                 '-'*70, f"VEREDICTO OPERATIVO : [ {s['verdict']} ]", f"ACCIÓN SUGERIDA     : {s['action']}", '-'*70,
                 'RESUMEN DE FLUJO EN FAJA',
                 f"  Frames procesados         : {s['frames']}",
                 f"  FPS procesamiento medio   : {s['processing_fps']:.2f}",
                 f"  Frames con fibra / vacíos : {s['active_frames']} / {s['empty_frames']}",
                 f"  Paquetes de fibra         : {s['segments']}",
                 f"  Tiempo con fibra / vacío : {s['active_seconds']:.2f} s / {s['empty_seconds']:.2f} s",
                 f"  Movimiento no confiable   : {s['invalid_motion_frames']} frames",
                 f"  Cobertura promedio fibra  : {s['mean_coverage']:.1%}",
                 f"  Fibra equivalente medida  : {s['area']:.4f} fr-eq (incluye área inicial)",
                 'CONTEO ÚNICO Y DENSIDAD NORMALIZADA',
                 f"  Total impurezas únicas    : {s['total']}",
                 f"  Partículas (particle)     : {s['particle']} | {s['d_particle']:.2f} imp/fr-eq",
                 f"  Pajillas (straw)          : {s['straw']} | {s['d_straw']:.2f} imp/fr-eq",
                 f"  DOI único                : {s['doi']:.2f} imp/fr-eq",
                 f"  DOI instantáneo P90 / Max : {s['p90']:.2f} / {s['peak']:.2f}",
                 'TRAMOS MÁS SUCIOS DETECTADOS (TOP 3)']
        for index, moment in enumerate(s['tops'], 1):
            stamp = self.start_time + timedelta(seconds=moment['seconds'])
            lines.append(f"  {index}) +{moment['seconds']:.2f}s ({stamp:%H:%M:%S}) -> DOI {moment['doi']:.2f} | straw={moment['straw']} particle={moment['particle']} cobertura={moment['coverage']:.1%}")
        lines += ['', 'Índice óptico operativo propio; no certifica cumplimiento IWTO/USDA.',
                  self.config['scoring']['calibrated_note'],
                  'Configuración de la evaluación:', json.dumps(self.config, ensure_ascii=False, sort_keys=True), '='*70]
        # Guardado idempotente: un fallo de escritura permite reintentar el mismo informe.
        if getattr(self, 'report_path', None):
            return self.report_path
        with path.open('x', encoding='utf-8') as stream:
            stream.write('\n'.join(lines)+'\n')
        self.report_path = path
        return path
