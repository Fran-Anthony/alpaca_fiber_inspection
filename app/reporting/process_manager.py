"""Contenedores de estado y gestor estrictamente aislado por proceso."""

from dataclasses import dataclass, field

from app.config import PROCESS_MODELS
from app.utils import normalize_class_label, safe_datetime_now


def _now_display_str():
    return safe_datetime_now().strftime("%Y-%m-%d %H:%M:%S")


def _now_time_str():
    return safe_datetime_now().strftime("%H:%M:%S")


@dataclass
class DatosProceso:
    """Contenedor estrictamente aislado para un solo proceso (Escarmenado, Cardado o Hilado)."""
    process_key: str
    operario: str = "No especificado"
    cantidad_fibra: float = 0.0
    unidad_fibra: str = "kg"
    calidad_fibra: str = "Baby"
    started_at: str = field(default_factory=_now_display_str)
    updated_at: str = field(default_factory=_now_display_str)
    frames_procesados: int = 0
    total_detecciones_frame: int = 0
    max_impurezas_frame: int = 0
    ultimo_estado_fibra: str = "ESPERANDO"
    conteo_clases: dict = field(default_factory=dict)
    ultima_homogeneidad: dict = field(default_factory=dict)
    eventos: list = field(default_factory=list)

    def registrar_evento(self, msg):
        ts = _now_time_str()
        self.updated_at = _now_display_str()
        self.eventos.append(f"[{ts}] {msg}")
        if len(self.eventos) > 300:
            self.eventos = self.eventos[-300:]

    def reiniciar_metricas(self):
        self.frames_procesados = 0
        self.total_detecciones_frame = 0
        self.max_impurezas_frame = 0
        self.ultimo_estado_fibra = "ESPERANDO"
        self.conteo_clases.clear()
        self.ultima_homogeneidad.clear()
        self.registrar_evento("Métricas del proceso reiniciadas.")

    def to_rows(self):
        label = PROCESS_MODELS.get(self.process_key, {}).get("short_label", self.process_key)
        homog = self.ultima_homogeneidad or {}
        votos_str = (
            f"{homog.get('votos_alta', 0)}/{homog.get('votos_media', 0)}/{homog.get('votos_baja', 0)}"
            if homog else "-"
        )
        if not self.conteo_clases:
            return [{
                "Proceso": label,
                "Operario": self.operario,
                "Cantidad Fibra": round(float(self.cantidad_fibra), 2),
                "Unidad": self.unidad_fibra,
                "Calidad": self.calidad_fibra,
                "Estado Fibra": self.ultimo_estado_fibra,
                "Frames Analizados": int(self.frames_procesados),
                "Máx. en Frame": int(self.max_impurezas_frame),
                "Tipo Imperfección": "Sin detecciones",
                "Cantidad Contada": 0,
                "Homogeneidad": homog.get("decision", "-"),
                "Votos A/M/B": votos_str,
                "Última Actualización": self.updated_at,
            }]

        rows = []
        for cls_name, cnt in sorted(self.conteo_clases.items(), key=lambda kv: (-kv[1], kv[0])):
            rows.append({
                "Proceso": label,
                "Operario": self.operario,
                "Cantidad Fibra": round(float(self.cantidad_fibra), 2),
                "Unidad": self.unidad_fibra,
                "Calidad": self.calidad_fibra,
                "Estado Fibra": self.ultimo_estado_fibra,
                "Frames Analizados": int(self.frames_procesados),
                "Máx. en Frame": int(self.max_impurezas_frame),
                "Tipo Imperfección": cls_name,
                "Cantidad Contada": int(cnt),
                "Homogeneidad": homog.get("decision", "-"),
                "Votos A/M/B": votos_str,
                "Última Actualización": self.updated_at,
            })
        return rows

    def format_boleta_text(self, session_finalized=False, finalized_at=""):
        """Formatea la vista previa estilo boleta de inspección para la interfaz."""
        label = PROCESS_MODELS.get(self.process_key, {}).get("short_label", self.process_key).upper()
        estado_sesion = f"CERRADA {finalized_at}" if session_finalized else "ACTIVA (EN CURSO)"
        total_unicos = sum(int(v) for v in self.conteo_clases.values())
        lines = [
            "==========================================",
            "     BOLETA DE CONTROL DE CALIDAD         ",
            "        FIBRA DE ALPACA · VISIÓN IA       ",
            "==========================================",
            f"PROCESO : {label}",
            f"SESIÓN  : {estado_sesion}",
            "------------------------------------------",
            f"OPERARIO: {self.operario}",
            f"LOTE    : {self.cantidad_fibra:.2f} {self.unidad_fibra} ({self.calidad_fibra})",
            f"ESTADO  : {self.ultimo_estado_fibra}",
            f"FRAMES  : {self.frames_procesados}  |  MÁX/FR: {self.max_impurezas_frame}",
            "------------------------------------------",
            "DETALLE DE DETECCIONES              CANT. ",
            "------------------------------------------",
        ]
        if self.conteo_clases:
            for cls_name, cnt in sorted(self.conteo_clases.items(), key=lambda kv: (-kv[1], kv[0])):
                lines.append(f" {cls_name:<30} {int(cnt):>8}")
        else:
            lines.append(" (Sin detecciones registradas)          0")

        lines.extend([
            "------------------------------------------",
            f"TOTAL IMPERFECCIONES ÚNICAS     {total_unicos:>8}",
        ])

        if self.ultima_homogeneidad:
            h = self.ultima_homogeneidad
            lines.extend([
                "------------------------------------------",
                "EVALUACIÓN HOMOGENEIDAD (CARDADO)",
                f" RESULTADO : {h.get('decision', '--')}",
                f" VOTOS A/M/B: {h.get('votos_alta', 0)} / {h.get('votos_media', 0)} / {h.get('votos_baja', 0)}",
                f" M1 CV/H   : {h.get('cv1', 0.0):.3f} / {h.get('entropia1', 0.0):.2f}",
                f" M2 PERFIL : {h.get('cv2', 0.0):.3f}",
                f" M3 GLCM   : {h.get('homogeneidad3', 0.0):.3f}",
                f" M4 BLOQUES: {h.get('cv4', 0.0):.3f}",
            ])

        lines.extend([
            "==========================================",
            f"EMISIÓN: {self.updated_at}",
            "==========================================",
        ])
        return "\n".join(lines)


class GestorProcesosIndependiente:
    """Mantiene datos, conteos y reportes completamente separados para cada proceso."""

    def __init__(self):
        self.procesos = {
            k: DatosProceso(process_key=k) for k in PROCESS_MODELS.keys()
        }

    def get(self, process_key):
        if process_key not in self.procesos:
            self.procesos[process_key] = DatosProceso(process_key=process_key)
        return self.procesos[process_key]

    def configurar_proceso(self, process_key, operario, cantidad_fibra, unidad_fibra, calidad_fibra):
        p = self.get(process_key)
        p.operario = operario.strip() or "No especificado"
        p.cantidad_fibra = float(cantidad_fibra)
        p.unidad_fibra = unidad_fibra
        p.calidad_fibra = calidad_fibra
        p.registrar_evento(
            f"Configurado: Operario={p.operario}, Fibra={p.cantidad_fibra:.2f} {p.unidad_fibra}, Calidad={p.calidad_fibra}"
        )

    def sincronizar_conteo_unico_proceso(
        self, process_key, counts_by_label, estado_fibra, active_in_frame=0, homog_dict=None
    ):
        """Sincroniza el conteo único trackeado para el proceso indicado."""
        p = self.get(process_key)
        p.frames_procesados += 1
        p.ultimo_estado_fibra = estado_fibra
        p.updated_at = _now_display_str()
        p.total_detecciones_frame += int(active_in_frame)
        if int(active_in_frame) > p.max_impurezas_frame:
            p.max_impurezas_frame = int(active_in_frame)

        p.conteo_clases.clear()
        for cls_name, cnt in counts_by_label.items():
            norm = normalize_class_label(cls_name)
            p.conteo_clases[norm] = int(cnt)

        if homog_dict:
            p.ultima_homogeneidad = dict(homog_dict)
