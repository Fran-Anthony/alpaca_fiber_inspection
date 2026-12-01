# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "matplotlib>=3.11.2",
#     "numpy>=2.5.5",
#     "opencv-python>=5.1.0.95",
#     "pyqt5>=5.15.11",
#     "pyserial>=3.5",
#     "torch>=2.15.0",
#     "ultralytics>=8.4.218",
# ]
# ///
import sys
import os
import io
import gc
import time
import zipfile
import subprocess
import json
import glob
import platform
import traceback
from xml.sax.saxutils import escape as xml_escape
from datetime import datetime
from dataclasses import dataclass, field

# PySerial es necesario solo para el control Arduino/L298N.
# Si no está instalado, la parte de visión puede seguir iniciando.
try:
    import serial
    SERIAL_IMPORT_ERROR = None
except Exception as e:
    serial = None
    SERIAL_IMPORT_ERROR = e

# Orden de imports dependiente de la plataforma:
# - Windows: PyTorch/Ultralytics primero para reducir conflictos de DLL (c10.dll).
# - Jetson/Ubuntu: PyQt5 antes de OpenCV/PyTorch para reducir conflictos TLS/OpenGL.
YOLO = None
YOLO_IMPORT_ERROR = None
torch = None

if platform.system() == "Windows":
    try:
        import torch
        from ultralytics import YOLO
    except Exception as e:
        YOLO_IMPORT_ERROR = e

    from PyQt5.QtWidgets import *
    from PyQt5.QtGui import QImage, QPixmap, QKeySequence
    from PyQt5.QtCore import QTimer, Qt, QSize

    import cv2
    import numpy as np
else:
    # Jetson / Ubuntu: mantener PyQt5 antes de OpenCV.
    from PyQt5.QtWidgets import *
    from PyQt5.QtGui import QImage, QPixmap, QKeySequence
    from PyQt5.QtCore import QTimer, Qt, QSize

    import cv2
    import numpy as np

    try:
        import torch
        from ultralytics import YOLO
    except Exception as e:
        YOLO_IMPORT_ERROR = e

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


CALIBRATION_PROFILE_PATH = "mindvision_color_profile.json"
HILADO_OPTICAL_CALIB_PATH = "hilado_optical_calibration.json"
REPORTS_DIR = "reportes_inspeccion"
SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm")

DEFAULT_COLOR_PARAMS = {
    "blue_scale": 1.05,
    "green_scale": 0.80,
    "red_scale": 1.15,
    "direct_beta": 4,
    "gray_strength": 0.15,
    "gray_max_gain": 1.30,
    "gray_min_gain": 0.80,
    "vis_alpha": 1.05,
    "vis_beta": 6,
    "color_fix_enabled": True,
}

# Configuración de modelos y paletas diferenciadas (BGR para OpenCV) por etapa
# con variantes sobrias de alto contraste adaptadas al tema claro de la interfaz.
PROCESS_MODELS = {
    "escarmenado": {
        "label": "Escarmenado\ny Lavado",
        "short_label": "Escarmenado",
        "filename": "bestE.pt",
        "task": "detect",
        "default_conf": 0.60,
        "default_imgsz": 1280,
        "desc": "Detección + Tracking Ventana Amplia (Suciedad / Pajilla)",
        "class_names_override": {
            0: "Suciedad",
            1: "Pajilla",
        },
        "colors": {
            0: (48, 59, 198),      # Rojo sobrio (Suciedad)
            1: (30, 145, 217),     # Ámbar / Ocre (Pajilla)
            2: (155, 75, 175),     # Morado
            3: (50, 120, 180),     # Terracota
        },
        "counter_hex": {
            "a": "#C62828",
            "a_bg": "#FDF3F3",
            "a_bd": "#E5B8B8",
            "b": "#B26A00",
            "b_bg": "#FEF9EC",
            "b_bd": "#E8D299",
        },
    },
    "cardado": {
        "label": "Cardado",
        "short_label": "Cardado",
        "filename": "bestC.pt",
        "task": "segment",
        "default_conf": 0.30,
        "default_imgsz": 512,
        "desc": "Segmentación + Tracking (Suciedad / Pajilla / Homogeneidad)",
        "class_names_override": {
            0: "Suciedad",
            1: "Pajilla",
        },
        # Rojo (Clase 0: Suciedad) y Verde (Clase 1: Pajilla)
        "colors": {
            0: (48, 59, 198),      # Rojo (Clase 0: Suciedad)
            1: (55, 142, 46),      # Verde bosque (Clase 1: Pajilla)
            2: (155, 85, 190),     # Violeta
        },
        "counter_hex": {
            "a": "#C62828",
            "a_bg": "#FDF3F3",
            "a_bd": "#E5B8B8",
            "b": "#2E7D32",
            "b_bg": "#F2F8F3",
            "b_bd": "#B7D9BC",
        },
    },
    "hilado": {
        "label": "Hilado",
        "short_label": "Hilado",
        "filename": "bestH.pt",
        "task": "segment",
        "default_conf": 0.45,
        "default_imgsz": 1280,
        "desc": "Segmentación + Tracking + Óptica K/D + PnP (Nep / Vellosidad)",
        "class_names_override": {
            0: "Nep",
            1: "Vellosidad",
        },
        "colors": {
            0: (55, 142, 46),      # Verde esmeralda sobrio (Nep)
            1: (168, 58, 142),     # Ciruela / Magenta sobrio (Vellosidad)
            2: (45, 140, 190),     # Ocre
            3: (165, 110, 50),     # Azul acero
        },
        "counter_hex": {
            "a": "#2E7D32",
            "a_bg": "#F2F8F3",
            "a_bd": "#B7D9BC",
            "b": "#8E24AA",
            "b_bg": "#F9F3FB",
            "b_bd": "#D8B4E2",
        },
    },
}

# Sub-modos seleccionables dentro de la etapa de Cardado (Suciedad = Rojo, Pajilla = Verde)
CARDADO_MODES = {
    "segmentacion": {
        "label": "Segmentación (Homogeneidad)",
        "filename": "bestC.pt",
        "task": "segment",
        "default_conf": 0.30,
        "default_imgsz": 512,
        "desc": "Segmentación + Tracking (Suciedad / Pajilla / Homogeneidad)",
        "class_names_override": {
            0: "Suciedad",
            1: "Pajilla",
        },
        "colors": {
            0: (48, 59, 198),      # Rojo (Suciedad)
            1: (55, 142, 46),      # Verde (Pajilla)
            2: (155, 85, 190),
        },
    },
    "imperfecciones": {
        "label": "Imperfecciones (Bounding Boxes)",
        "filename": "bestS.pt",
        "task": "detect",
        "default_conf": 0.35,
        "default_imgsz": 1280,
        "desc": "Detección + Tracking de imperfecciones (Suciedad / Pajilla)",
        "class_names_override": {
            0: "Suciedad",
            1: "Pajilla",
        },
        "colors": {
            0: (48, 59, 198),      # Rojo (Suciedad)
            1: (55, 142, 46),      # Verde (Pajilla)
            2: (155, 85, 190),
            3: (130, 100, 200),
        },
    },
}

DEFAULT_FALLBACK_COLORS_BGR = [
    (48, 59, 198),
    (55, 142, 46),
    (30, 145, 217),
    (180, 115, 45),
]


def _bgr_to_hex(bgr):
    b, g, r = [int(max(0, min(255, c))) for c in bgr[:3]]
    return f"#{r:02X}{g:02X}{b:02X}"


def _format_seconds_mmss(seconds):
    if seconds is None or seconds < 0:
        return "00:00"
    total_sec = int(seconds)
    mins = total_sec // 60
    secs = total_sec % 60
    return f"{mins:02d}:{secs:02d}"


def _normalize_class_label(raw_name):
    """Normaliza nombres de clases a etiquetas estándar por proceso."""
    s = str(raw_name).strip()
    low = s.lower()
    if low in ("paja", "pajilla", "pajillas", "straw"):
        return "Pajilla"
    if low in ("suciedad", "suciedades", "dirt", "impureza", "impurezas", "cinta", "velo", "web"):
        return "Suciedad"
    if low in ("nep", "neps"):
        return "Nep"
    if low in ("vellosidad", "vellosidades", "hairiness"):
        return "Vellosidad"
    return s.capitalize() if s else "Desconocida"


def _col_letter(col_idx_1based):
    """Convierte índice de columna 1-based a letra Excel (1 -> A, 2 -> B...)."""
    result = ""
    n = int(col_idx_1based)
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result = chr(65 + rem) + result
    return result


def _write_xlsx_fallback(filepath, sheets_data):
    """
    Genera un archivo .xlsx válido (OpenXML) sin dependencias externas.
    sheets_data: lista de tuplas (sheet_title, rows_list_of_lists).
    """
    now_iso = datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ")

    content_types_overrides = []
    rel_entries = []
    sheet_entries = []
    sheet_xml_files = {}

    for idx, (raw_title, rows) in enumerate(sheets_data, start=1):
        safe_title = "".join(ch for ch in str(raw_title) if ch not in r"[]:*?/\\")[:31] or f"Hoja{idx}"
        sheet_path = f"xl/worksheets/sheet{idx}.xml"
        r_id = f"rId{idx}"

        content_types_overrides.append(
            f'<Override PartName="/{sheet_path}" '
            f'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
        rel_entries.append(
            f'<Relationship Id="{r_id}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{idx}.xml"/>'
        )
        sheet_entries.append(
            f'<sheet name="{xml_escape(safe_title)}" sheetId="{idx}" r:id="{r_id}"/>'
        )

        row_xml_parts = []
        for r_idx, row_vals in enumerate(rows, start=1):
            cell_xml_parts = []
            for c_idx, val in enumerate(row_vals, start=1):
                coord = f"{_col_letter(c_idx)}{r_idx}"
                if isinstance(val, bool):
                    cell_xml_parts.append(f'<c r="{coord}" t="b"><v>{1 if val else 0}</v></c>')
                elif isinstance(val, (int, float)) and not isinstance(val, bool):
                    if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
                        txt = xml_escape(str(val))
                        cell_xml_parts.append(f'<c r="{coord}" t="inlineStr"><is><t>{txt}</t></is></c>')
                    else:
                        cell_xml_parts.append(f'<c r="{coord}"><v>{val}</v></c>')
                else:
                    txt = xml_escape(str(val if val is not None else ""))
                    cell_xml_parts.append(f'<c r="{coord}" t="inlineStr"><is><t xml:space="preserve">{txt}</t></is></c>')
            row_xml_parts.append(f'<row r="{r_idx}">{"".join(cell_xml_parts)}</row>')

        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(row_xml_parts)}</sheetData>'
            '</worksheet>'
        )
        sheet_xml_files[sheet_path] = sheet_xml.encode("utf-8")

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '<Override PartName="/docProps/core.xml" '
        'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        '<Override PartName="/docProps/app.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
        f'{"".join(content_types_overrides)}'
        '</Types>'
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        '<Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/metadata/core-properties" '
        'Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" '
        'Target="docProps/app.xml"/>'
        '</Relationships>'
    )

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>{"".join(sheet_entries)}</sheets>'
        '</workbook>'
    )

    workbook_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(rel_entries)}'
        '<Relationship Id="rId99" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
        '</Relationships>'
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="2"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
        '</styleSheet>'
    )

    core_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        '<dc:title>Informe de Inspección de Fibra de Alpaca</dc:title>'
        '<dc:creator>Sistema de Inspección de Fibra de Alpaca</dc:creator>'
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{now_iso}</dcterms:created>'
        '</cp:coreProperties>'
    )

    app_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        '<Application>Sistema de Inspección de Fibra de Alpaca</Application>'
        '</Properties>'
    )

    with zipfile.ZipFile(filepath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
        zf.writestr("_rels/.rels", root_rels_xml.encode("utf-8"))
        zf.writestr("xl/workbook.xml", workbook_xml.encode("utf-8"))
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml.encode("utf-8"))
        zf.writestr("xl/styles.xml", styles_xml.encode("utf-8"))
        zf.writestr("docProps/core.xml", core_xml.encode("utf-8"))
        zf.writestr("docProps/app.xml", app_xml.encode("utf-8"))
        for path_in_zip, data_bytes in sheet_xml_files.items():
            zf.writestr(path_in_zip, data_bytes)

    return filepath


# ==============================================================================
# GESTOR INDEPENDIENTE POR PROCESO Y REPORTE DE SESIÓN (EXCEL)
# ==============================================================================

@dataclass
class DatosProceso:
    """Contenedor estrictamente aislado para un solo proceso (Escarmenado, Cardado o Hilado)."""
    process_key: str
    operario: str = "No especificado"
    cantidad_fibra: float = 0.0
    unidad_fibra: str = "kg"
    calidad_fibra: str = "Baby"
    started_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    updated_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    frames_procesados: int = 0
    total_detecciones_frame: int = 0
    max_impurezas_frame: int = 0
    ultimo_estado_fibra: str = "ESPERANDO"
    conteo_clases: dict = field(default_factory=dict)
    ultima_homogeneidad: dict = field(default_factory=dict)
    eventos: list = field(default_factory=list)

    def registrar_evento(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        self.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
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
        votos_str = f"{homog.get('votos_alta', 0)}/{homog.get('votos_media', 0)}/{homog.get('votos_baja', 0)}" if homog else "-"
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

    def sincronizar_conteo_unico_proceso(self, process_key, counts_by_label, estado_fibra, active_in_frame=0, homog_dict=None):
        """Sincroniza el conteo único trackeado para el proceso indicado."""
        p = self.get(process_key)
        p.frames_procesados += 1
        p.ultimo_estado_fibra = estado_fibra
        p.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        p.total_detecciones_frame += int(active_in_frame)
        if int(active_in_frame) > p.max_impurezas_frame:
            p.max_impurezas_frame = int(active_in_frame)

        p.conteo_clases.clear()
        for cls_name, cnt in counts_by_label.items():
            norm = _normalize_class_label(cls_name)
            p.conteo_clases[norm] = int(cnt)

        if homog_dict:
            p.ultima_homogeneidad = dict(homog_dict)


def escribir_reporte_excel(filepath, procesos_lista, eventos_por_proceso=None, finalized_at=""):
    """Escribe un informe Excel (.xlsx) limpio y ordenado con hojas de Resumen y Eventos."""
    cierre_str = finalized_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    headers = [
        "Proceso",
        "Operario",
        "Cantidad Fibra",
        "Unidad",
        "Calidad",
        "Estado Fibra",
        "Frames Analizados",
        "Máx. en Frame",
        "Tipo Imperfección",
        "Cantidad Contada",
        "Homogeneidad",
        "Votos A/M/B",
        "Última Actualización",
    ]

    summary_rows = [
        ["INFORME DE INSPECCIÓN DE FIBRA DE ALPACA", "", "", "", "", "", "", "", "", "", "", "", ""],
        ["Fecha de Cierre de Sesión", cierre_str, "", "", "", "", "", "", "", "", "", "", ""],
        [],
        headers,
    ]

    for p in procesos_lista:
        for row_dict in p.to_rows():
            summary_rows.append([row_dict.get(col, "") for col in headers])

    event_rows = [
        ["INFORME DE INSPECCIÓN — BITÁCORA DE EVENTOS", "", ""],
        ["Fecha de Cierre de Sesión", cierre_str, ""],
        [],
        ["Proceso", "Hora y Detalle", "Operario"],
    ]
    for p in procesos_lista:
        p_label = PROCESS_MODELS.get(p.process_key, {}).get("short_label", p.process_key)
        evs = (eventos_por_proceso or {}).get(p.process_key, p.eventos[-40:])
        for ev in evs:
            event_rows.append([p_label, str(ev), p.operario])

    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment

        wb = openpyxl.Workbook()
        ws_res = wb.active
        ws_res.title = "Resumen_Inspeccion"

        title_font = Font(name="Calibri", size=14, bold=True, color="1F2328")
        meta_font = Font(name="Calibri", size=10, italic=True, color="57606A")
        hdr_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        hdr_fill = PatternFill(start_color="1F2328", end_color="1F2328", fill_type="solid")
        zebra_fill = PatternFill(start_color="F6F8FA", end_color="F6F8FA", fill_type="solid")

        for r_idx, r_vals in enumerate(summary_rows, start=1):
            ws_res.append(r_vals)
            if r_idx == 1:
                ws_res.cell(row=r_idx, column=1).font = title_font
            elif r_idx == 2:
                ws_res.cell(row=r_idx, column=1).font = meta_font
                ws_res.cell(row=r_idx, column=2).font = meta_font
            elif r_idx == 4:
                for c_idx in range(1, len(headers) + 1):
                    cell = ws_res.cell(row=r_idx, column=c_idx)
                    cell.font = hdr_font
                    cell.fill = hdr_fill
                    cell.alignment = Alignment(horizontal="center" if c_idx in (3, 7, 8, 10) else "left", vertical="center")
            elif r_idx > 4 and r_vals:
                for c_idx in range(1, len(headers) + 1):
                    cell = ws_res.cell(row=r_idx, column=c_idx)
                    if r_idx % 2 == 1:
                        cell.fill = zebra_fill
                    cell.alignment = Alignment(horizontal="center" if c_idx in (3, 7, 8, 10) else "left", vertical="center")

        col_widths = [16, 20, 15, 9, 15, 22, 18, 15, 20, 18, 20, 14, 21]
        for idx, width in enumerate(col_widths, start=1):
            ws_res.column_dimensions[_col_letter(idx)].width = width

        ws_ev = wb.create_sheet(title="Eventos_Sesion")
        for r_idx, r_vals in enumerate(event_rows, start=1):
            ws_ev.append(r_vals)
            if r_idx == 1:
                ws_ev.cell(row=r_idx, column=1).font = title_font
            elif r_idx == 4:
                for c_idx in range(1, 4):
                    cell = ws_ev.cell(row=r_idx, column=c_idx)
                    cell.font = hdr_font
                    cell.fill = hdr_fill

        ws_ev.column_dimensions["A"].width = 18
        ws_ev.column_dimensions["B"].width = 68
        ws_ev.column_dimensions["C"].width = 22

        wb.save(filepath)
        return filepath
    except Exception:
        return _write_xlsx_fallback(
            filepath,
            [
                ("Resumen_Inspeccion", summary_rows),
                ("Eventos_Sesion", event_rows),
            ],
        )


# ==============================================================================
# DIÁLOGO DE DATOS PREVIOS POR PROCESO (OPERARIO, FIBRA, CALIDAD)
# ==============================================================================

class SessionSetupDialog(QDialog):
    """Solicita datos clave de la sesión y del proceso antes de iniciar."""

    CALIDADES = ["Super Baby", "Baby", "Fleece", "Medium Fleece", "Huarizo", "Corto", "No Aplica"]

    def __init__(self, parent, gestor_procesos, initial_process="escarmenado"):
        super().__init__(parent)
        self.gestor = gestor_procesos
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


# ==============================================================================
# WIDGET DE SECCIÓN MINIMIZABLE (COLLAPSIBLE)
# ==============================================================================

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


# ==============================================================================
# UTILIDADES DE DIBUJO Y PREDICCIONES YOLO
# ==============================================================================

def _get_class_color(cls_id, color_map=None):
    """Devuelve un color BGR determinístico según el mapa de la etapa activa."""
    if color_map:
        if cls_id in color_map:
            return color_map[cls_id]
        palette = list(color_map.values())
        return palette[cls_id % len(palette)]
    return DEFAULT_FALLBACK_COLORS_BGR[cls_id % len(DEFAULT_FALLBACK_COLORS_BGR)]


def draw_custom_predictions(image, results, class_names, draw_masks=False, mask_alpha=0.36, color_map=None):
    """
    Dibuja predicciones personalizadas sobre la imagen:
- Si draw_masks=True y existen máscaras, dibuja máscara semitransparente + contorno.
- En todos los casos dibuja bounding boxes y etiquetas con fondo sólido legible.
    """
    res = results[0]
    if res.boxes is None or len(res.boxes) == 0:
        return image

    h, w = image.shape[:2]

    if draw_masks and getattr(res, "masks", None) is not None:
        overlay = image.copy()
        polys = getattr(res.masks, "xy", None)

        if polys is not None and len(polys) == len(res.boxes):
            for idx, box in enumerate(res.boxes):
                cls_id = int(box.cls[0])
                color = _get_class_color(cls_id, color_map)
                poly = polys[idx]
                if poly is not None and len(poly) >= 3:
                    pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
                    cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, mask_alpha, image, 1.0 - mask_alpha, 0, image)

            for idx, box in enumerate(res.boxes):
                cls_id = int(box.cls[0])
                color = _get_class_color(cls_id, color_map)
                poly = polys[idx]
                if poly is not None and len(poly) >= 3:
                    pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(image, [pts], True, color, 2, cv2.LINE_AA)
        elif getattr(res.masks, "data", None) is not None:
            mask_data = res.masks.data.cpu().numpy()
            for idx, box in enumerate(res.boxes):
                if idx >= len(mask_data):
                    break
                cls_id = int(box.cls[0])
                color = _get_class_color(cls_id, color_map)
                m = cv2.resize(mask_data[idx], (w, h), interpolation=cv2.INTER_NEAREST)
                m_bool = m > 0.5
                overlay[m_bool] = color
            cv2.addWeighted(overlay, mask_alpha, image, 1.0 - mask_alpha, 0, image)

    for box in res.boxes:
        cls_id = int(box.cls[0])
        raw_label = class_names.get(cls_id, str(cls_id)) if isinstance(class_names, dict) else class_names[cls_id]
        label = _normalize_class_label(raw_label)
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        color = _get_class_color(cls_id, color_map)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        font_scale = 0.5
        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)

        label_y1 = y1 - th - 6
        label_y2 = y1
        if label_y1 < 0:
            label_y1 = y1
            label_y2 = min(h - 1, y1 + th + 6)

        label_x2 = min(w - 1, x1 + tw + 6)
        cv2.rectangle(image, (x1, label_y1), (label_x2, label_y2), color, -1)
        cv2.putText(
            image,
            text,
            (x1 + 3, label_y2 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return image


def count_detections_by_class(results, class_names):
    """Devuelve un diccionario {nombre_clase_normalizado: cantidad_en_frame}."""
    counts = {}
    if results[0].boxes is None or len(results[0].boxes) == 0:
        return counts
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        raw_label = class_names.get(cls_id, str(cls_id)) if isinstance(class_names, dict) else class_names[cls_id]
        norm_label = _normalize_class_label(raw_label)
        counts[norm_label] = counts.get(norm_label, 0) + 1
    return counts


# ==============================================================================
# SERVICIO DE HOMOGENEIDAD EN CARDADO (640x640 + 4 MÉTODOS + VOTACIÓN)
# ==============================================================================

@dataclass(frozen=True)
class ResultadoHomogeneidad:
    """Resultado completo del análisis de homogeneidad del velo cardado."""
    decision: str
    metodo1: str
    metodo2: str
    metodo3: str
    metodo4: str
    cv1: float
    entropia1: float
    cv2: float
    homogeneidad3: float
    cv4: float
    votos_alta: int
    votos_media: int
    votos_baja: int


class ServicioHomogeneidad:
    """
    Evalúa la homogeneidad del velo segmentado en 640x640 mediante 4 métodos
    (intensidad/entropía, perfil del velo, textura GLCM y bloques 4x4) y votación.
    """

    SIZE = 640

    def __init__(self):
        self.ultima_mascara = None
        self.ultima_gris_roi = None
        self.ultima_gris_original = None

    def extraer_mascara_yolo(self, res, frame_shape):
        masks = getattr(res, "masks", None)
        if masks is None or res.boxes is None or len(res.boxes) == 0:
            return None

        h, w = frame_shape[:2]
        mask_640 = np.zeros((self.SIZE, self.SIZE), dtype=np.uint8)

        polys = getattr(masks, "xy", None)
        if polys is not None and len(polys) > 0:
            scale_x = self.SIZE / float(w)
            scale_y = self.SIZE / float(h)
            has_poly = False
            for poly in polys:
                if poly is not None and len(poly) >= 3:
                    scaled = np.empty_like(poly, dtype=np.float32)
                    scaled[:, 0] = poly[:, 0] * scale_x
                    scaled[:, 1] = poly[:, 1] * scale_y
                    pts = np.round(scaled).astype(np.int32).reshape((-1, 1, 2))
                    cv2.fillPoly(mask_640, [pts], 1)
                    has_poly = True
            if has_poly and np.any(mask_640 > 0):
                return mask_640.astype(np.float32)

        mask_data = getattr(masks, "data", None)
        if mask_data is not None and len(mask_data) > 0:
            data_np = mask_data.cpu().numpy()
            combined = np.any(data_np > 0.5, axis=0).astype(np.uint8)
            resized = cv2.resize(combined, (self.SIZE, self.SIZE), interpolation=cv2.INTER_NEAREST)
            if np.any(resized > 0):
                return resized.astype(np.float32)

        return None

    def analizar_con_mascara(self, frame_bgr, mascara_velo=None):
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        redimensionada = cv2.resize(frame_bgr, (self.SIZE, self.SIZE), interpolation=cv2.INTER_LINEAR)
        gris = self._a_gris(redimensionada)

        if mascara_velo is not None:
            if mascara_velo.shape != (self.SIZE, self.SIZE):
                mascara_velo = cv2.resize(
                    mascara_velo.astype(np.float32),
                    (self.SIZE, self.SIZE),
                    interpolation=cv2.INTER_NEAREST,
                )
            mascara_limpia = self._limpiar_mascara(mascara_velo)
        else:
            mascara_limpia = self._limpiar_mascara(self._segmentar_con_otsu(gris))

        roi_gris = self._aplicar_mascara(gris, mascara_limpia)

        self.ultima_mascara = mascara_limpia
        self.ultima_gris_roi = roi_gris
        self.ultima_gris_original = gris

        m1 = self._metodo1_intensidad_entropia(gris, mascara_limpia)
        m2 = self._metodo2_perfil_velo(mascara_limpia)
        m3 = self._metodo3_glcm(roi_gris, mascara_limpia)
        m4 = self._metodo4_bloques(roi_gris, mascara_limpia)

        votos = self._votar_final(m1["clase"], m2["clase"], m3["clase"], m4["clase"])

        return ResultadoHomogeneidad(
            decision=votos["decision"],
            metodo1=m1["clase"],
            metodo2=m2["clase"],
            metodo3=m3["clase"],
            metodo4=m4["clase"],
            cv1=m1["cv"],
            entropia1=m1["entropia"],
            cv2=m2["cv"],
            homogeneidad3=m3["homogeneidad"],
            cv4=m4["cv"],
            votos_alta=votos["altas"],
            votos_media=votos["medias"],
            votos_baja=votos["bajas"],
        )

    def _limpiar_mascara(self, mascara):
        suavizada = self._filtro_mayoria(mascara, minimo_vecinos=4)
        cerrada = self._erosionar(self._dilatar(suavizada))
        principal = self._componente_principal(cerrada)
        return principal if principal is not None else mascara

    def _filtro_mayoria(self, mascara, minimo_vecinos=4):
        binary = (mascara > 0.5).astype(np.uint8)
        kernel = np.ones((3, 3), dtype=np.uint8)
        vecinos = cv2.filter2D(binary, cv2.CV_16U, kernel, borderType=cv2.BORDER_CONSTANT)
        salida = (vecinos >= minimo_vecinos).astype(np.float32)
        salida[0, :] = 0.0
        salida[-1, :] = 0.0
        salida[:, 0] = 0.0
        salida[:, -1] = 0.0
        return salida

    def _dilatar(self, mascara):
        binary = (mascara > 0.5).astype(np.uint8)
        kernel = np.ones((3, 3), dtype=np.uint8)
        salida = cv2.dilate(binary, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
        salida[0, :] = 0.0
        salida[-1, :] = 0.0
        salida[:, 0] = 0.0
        salida[:, -1] = 0.0
        return salida

    def _erosionar(self, mascara):
        binary = (mascara > 0.5).astype(np.uint8)
        kernel = np.ones((3, 3), dtype=np.uint8)
        salida = cv2.erode(binary, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
        salida[0, :] = 0.0
        salida[-1, :] = 0.0
        salida[:, 0] = 0.0
        salida[:, -1] = 0.0
        return salida

    def _componente_principal(self, mascara):
        binary = (mascara > 0.5).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
        if num_labels <= 1:
            return None

        areas = stats[1:, cv2.CC_STAT_AREA]
        mejor_idx = int(np.argmax(areas)) + 1
        mejor_tamano = int(stats[mejor_idx, cv2.CC_STAT_AREA])
        if mejor_tamano < 500:
            return None

        return (labels == mejor_idx).astype(np.float32)

    def _segmentar_con_otsu(self, gris):
        idx = np.clip(np.rint(gris / 256.0 * 255.0), 0, 255).astype(np.int32).ravel()
        histograma = np.bincount(idx, minlength=256).astype(np.float64)
        total = float(gris.size)
        suma_total = float(np.dot(np.arange(256, dtype=np.float64), histograma))

        mejor_var = 0.0
        mejor_umbral = 127
        peso0 = 0.0
        suma0 = 0.0

        for t in range(256):
            peso0 += histograma[t]
            if peso0 == 0.0:
                continue
            peso1 = total - peso0
            if peso1 == 0.0:
                break

            suma0 += t * histograma[t]
            media0 = suma0 / peso0
            media1 = (suma_total - suma0) / peso1
            varianza = peso0 * peso1 * (media0 - media1) ** 2
            if varianza > mejor_var:
                mejor_var = varianza
                mejor_umbral = t

        limite = mejor_umbral * 256.0 / 255.0
        return (gris > limite).astype(np.float32)

    def _a_gris(self, imagen_bgr):
        b = imagen_bgr[:, :, 0].astype(np.float32)
        g = imagen_bgr[:, :, 1].astype(np.float32)
        r = imagen_bgr[:, :, 2].astype(np.float32)
        return 0.299 * r + 0.587 * g + 0.114 * b

    def _aplicar_mascara(self, gris, mascara):
        return np.where(mascara > 0.5, gris, 0.0).astype(np.float32)

    def _metodo1_intensidad_entropia(self, gris, mascara):
        valores = gris[mascara > 0.5]
        if valores.size == 0:
            return {"cv": 0.0, "entropia": 0.0, "clase": "BAJA HOMOGENEIDAD"}

        valores_f64 = valores.astype(np.float64)
        media = float(np.mean(valores_f64))
        varianza = float(np.mean((valores_f64 - media) ** 2))
        std = float(np.sqrt(varianza))
        cv = std / media if media > 0.0 else 0.0

        idx = np.clip(valores_f64, 0.0, 255.0).astype(np.int32)
        histograma = np.bincount(idx, minlength=256)
        probs = histograma[histograma > 0].astype(np.float64) / float(valores_f64.size)
        entropia = float(-np.sum(probs * np.log(probs)))

        if cv < 0.10 and entropia < 4.0:
            clase = "ALTA HOMOGENEIDAD"
        elif cv < 0.15 and entropia < 5.0:
            clase = "MEDIA HOMOGENEIDAD"
        else:
            clase = "BAJA HOMOGENEIDAD"

        return {"cv": cv, "entropia": entropia, "clase": clase}

    def _metodo2_perfil_velo(self, mascara):
        perfil = np.sum(mascara > 0.5, axis=0).astype(np.float64)
        media = float(np.mean(perfil))
        std = float(np.sqrt(np.mean((perfil - media) ** 2)))
        cv = std / media if media > 0.0 else 0.0

        if cv < 0.10:
            clase = "ALTA HOMOGENEIDAD"
        elif cv < 0.20:
            clase = "MEDIA HOMOGENEIDAD"
        else:
            clase = "BAJA HOMOGENEIDAD"

        return {"cv": cv, "clase": clase}

    def _metodo3_glcm(self, roi_gris, mascara):
        cuantizada = np.clip(roi_gris / 4.0, 0.0, 63.0).astype(np.int32)
        distancia = 5
        valid = (mascara[:, :-distancia] > 0.5) & (mascara[:, distancia:] > 0.5)
        i_vals = cuantizada[:, :-distancia][valid]
        j_vals = cuantizada[:, distancia:][valid]

        cuenta = int(i_vals.size * 2)
        if cuenta == 0:
            return {"homogeneidad": 0.0, "clase": "BAJA HOMOGENEIDAD"}

        n_niveles = 64
        flat_ij = i_vals * n_niveles + j_vals
        flat_ji = j_vals * n_niveles + i_vals
        glcm = (
            np.bincount(flat_ij, minlength=n_niveles * n_niveles)
            + np.bincount(flat_ji, minlength=n_niveles * n_niveles)
        ).reshape(n_niveles, n_niveles).astype(np.float64)
        glcm /= float(cuenta)

        ii, jj = np.indices((n_niveles, n_niveles))
        homogeneidad = float(np.sum(glcm / (1.0 + np.abs(ii - jj))))

        if homogeneidad > 0.85:
            clase = "ALTA HOMOGENEIDAD"
        elif homogeneidad > 0.70:
            clase = "MEDIA HOMOGENEIDAD"
        else:
            clase = "BAJA HOMOGENEIDAD"

        return {"homogeneidad": homogeneidad, "clase": clase}

    def _metodo4_bloques(self, roi_gris, mascara):
        n = 4
        tamano = self.SIZE // n
        medias = []

        for bi in range(n):
            y1, y2 = bi * tamano, (bi + 1) * tamano
            for bj in range(n):
                x1, x2 = bj * tamano, (bj + 1) * tamano
                block_mask = mascara[y1:y2, x1:x2] > 0.5
                cuenta = int(np.count_nonzero(block_mask))
                if cuenta > 10:
                    medias.append(float(np.mean(roi_gris[y1:y2, x1:x2][block_mask])))

        if not medias:
            return {"cv": 0.0, "clase": "BAJA HOMOGENEIDAD"}

        medias_arr = np.asarray(medias, dtype=np.float64)
        media = float(np.mean(medias_arr))
        std = float(np.sqrt(np.mean((medias_arr - media) ** 2)))
        cv = std / media if media > 0.0 else 0.0

        if cv < 0.08:
            clase = "ALTA HOMOGENEIDAD"
        elif cv < 0.15:
            clase = "MEDIA HOMOGENEIDAD"
        else:
            clase = "BAJA HOMOGENEIDAD"

        return {"cv": cv, "clase": clase}

    def _votar_final(self, r1, r2, r3, r4):
        resultados = (r1, r2, r3, r4)
        altas = sum(1 for r in resultados if "ALTA" in r)
        medias = sum(1 for r in resultados if "MEDIA" in r)
        bajas = sum(1 for r in resultados if "BAJA" in r)

        if bajas >= 2:
            decision = "BAJA HOMOGENEIDAD"
        elif bajas == 0 and altas >= 2:
            decision = "HOMOGÉNEO"
        else:
            decision = "MEDIA HOMOGENEIDAD"

        return {"decision": decision, "altas": altas, "medias": medias, "bajas": bajas}


# ==============================================================================
# CALIBRACIÓN ÓPTICA (K, D, PNP) Y TRACKING ANTI-DUPLICADOS EN TODOS LOS PROCESOS
# ==============================================================================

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


class SensorOpticoCalibracion:
    """
    Calibración óptica intrínseca (K, D), corrección de distorsión del lente
    y estimación de pose PnP (rvec, tvec) sobre el plano de inspección.
    """

    def __init__(self, base_dir=""):
        self.base_dir = base_dir or os.getcwd()
        self.calib_path = os.path.join(self.base_dir, HILADO_OPTICAL_CALIB_PATH)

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

        # 1. Supresión intra-frame de cajas duplicadas sobre la misma impureza
        detections = _suppress_duplicate_detections(detections)

        # 2. Predicción Kalman de todos los tracks activos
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
        cls_name = _normalize_class_label(raw_label)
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


def draw_tracked_predictions(image, results, tracks_or_dets, class_names, draw_masks=False, mask_alpha=0.34, color_map=None, min_hits=3, is_static=False):
    """Dibuja máscaras/cajas con ID de tracking y etiqueta normalizada usando el mismo color del proceso."""
    out = draw_custom_predictions(
        image.copy(),
        results,
        class_names,
        draw_masks=draw_masks,
        mask_alpha=mask_alpha,
        color_map=color_map,
    )
    if not tracks_or_dets or is_static:
        return out

    h, w = out.shape[:2]
    for tr in tracks_or_dets:
        x1, y1, x2, y2 = map(int, tr.bbox_px)
        cx, cy = map(int, tr.centroid_px)
        color = _get_class_color(tr.cls_id, color_map)
        cv2.drawMarker(out, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)
        tag = f"#{tr.track_id} {tr.cls_name}" if tr.counted else f"#{tr.track_id} {tr.cls_name} ({tr.hits}/{min_hits})"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        bx1 = max(0, min(x1, w - tw - 8))
        by1 = min(h - 1, max(th + 6, y2 + th + 6))
        cv2.rectangle(out, (bx1, by1 - th - 4), (min(w - 1, bx1 + tw + 6), by1), color, -1)
        cv2.putText(out, tag, (bx1 + 3, by1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    return out


# ==============================================================================
# DIÁLOGO DE CALIBRACIÓN ÓPTICA Y POSE PNP
# ==============================================================================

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
            cv2.putText(vis, labels[i], (pt[0] + 8, pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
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
        for lbl, sp in [("k1:", self.sp_k1), ("k2:", self.sp_k2), ("p1:", self.sp_p1), ("p2:", self.sp_p2), ("k3:", self.sp_k3)]:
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
        for lbl, w in [("Dist Z (mm):", self.sp_z_mm), ("Pitch (°):", self.sp_pitch), ("Roll (°):", self.sp_roll), ("Yaw (°):", self.sp_yaw)]:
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
        self.txt_summary.setPlainText(
            f"Intrínseca: {'Calibrada (RMS=' + f'{self.sensor.intrinsic_rms:.3f}px)' if self.sensor.intrinsic_calibrated else 'Manual / Inicial'} "
            f"| Ref: {self.sensor.calib_width}x{self.sensor.calib_height}\n"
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
            QMessageBox.information(self, "Pose PnP Estimada", f"Pose PnP resuelta con tablero.\nError RMS: {rms:.3f} px.")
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
            QMessageBox.information(self, "Pose PnP Estimada", f"Pose PnP resuelta con 4 puntos.\nError RMS: {rms:.3f} px.")
        except Exception as e:
            QMessageBox.warning(self, "Error PnP", str(e))

    def _save_and_accept(self):
        self._sync_intrinsics_from_fields()
        self.sensor.save()
        self.accept()


# ==============================================================================
# CORRECCIÓN DE COLOR Y ADAPTADOR DE CÁMARA USB
# ==============================================================================

class USBCamera:
    """Adaptador para cámara UVC/V4L2 usando OpenCV."""

    def __init__(self, device="/dev/video0", width=800, height=600, fps=30, fourcc="YUYV"):
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc
        self.cap = None
        self.opened = False

    def _configure_v4l2(self):
        if platform.system() != "Linux":
            return
        try:
            subprocess.run([
                "v4l2-ctl", "-d", str(self.device),
                "--set-ctrl=exposure_auto=1",
                "--set-ctrl=exposure_absolute=83",
                "--set-ctrl=power_line_frequency=2",
            ], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f"Aviso: no se pudo aplicar configuración V4L2: {e}")

    def open(self):
        self._configure_v4l2()
        if platform.system() == "Windows":
            cam_idx = 0 if str(self.device).startswith("/dev/") else int(self.device)
            self.cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)

        if not self.cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la cámara USB en {self.device}.")

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.cap.release()
            self.cap = None
            raise RuntimeError("La cámara abrió, pero no entregó frames.")

        self.opened = True
        print(
            f"Cámara USB abierta: {self.device} | "
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ "
            f"{self.cap.get(cv2.CAP_PROP_FPS):.1f} FPS | {self.fourcc}"
        )
        return True

    def isOpened(self):
        return self.opened and self.cap is not None and self.cap.isOpened()

    def read(self):
        if not self.isOpened():
            return False, None
        return self.cap.read()

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.opened = False
        print("Cámara USB liberada.")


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


# ==============================================================================
# VENTANA PRINCIPAL DE INSPECCIÓN DE FIBRA DE ALPACA (ESTILO INSTITUCIONAL CLARO)
# ==============================================================================

class MainWindow(QMainWindow):
    """
    Ventana principal responsiva y táctil de la aplicación de inspección de fibra de alpaca.
    """

    def __init__(self):
        super().__init__()

        self.base_dir = os.path.dirname(os.path.abspath(__file__))

        self.params = DEFAULT_COLOR_PARAMS.copy()
        self.color_fix_enabled = bool(self.params.get("color_fix_enabled", True))

        # --- Gestor aislado por proceso y estado de cierre de sesión ---
        self.gestor_procesos = GestorProcesosIndependiente()
        self.session_finalized = False
        self.session_finalized_at = ""

        # --- Trackers independientes anti-duplicados por proceso ---
        self.trackers_por_proceso = {
            "escarmenado": TrackerUniversalProceso(min_hits=4, max_age=45, max_dist_px=260.0, reid_memory_frames=180),
            "cardado": TrackerUniversalProceso(min_hits=3, max_age=32, max_dist_px=190.0, reid_memory_frames=120),
            "hilado": TrackerUniversalProceso(min_hits=2, max_age=20, max_dist_px=140.0, reid_memory_frames=75),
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

        self._init_ui()
        self._enable_touch_scrolling()
        self._apply_styles()

        self.fullscreen_shortcut = QShortcut(QKeySequence("F11"), self)
        self.fullscreen_shortcut.activated.connect(self._toggle_fullscreen)
        self.sidebar_shortcut = QShortcut(QKeySequence("Ctrl+B"), self)
        self.sidebar_shortcut.activated.connect(self._toggle_sidebar)

        self.cap = None

        # --- Control de motor Arduino/L298N ---
        self.serial_port = None
        self.motor_speed = 90
        self.motor_running = False
        self.motor_direction = "FORWARD"

        self.motor_serial_timer = QTimer(self)
        self.motor_serial_timer.timeout.connect(self._read_motor_serial)
        self.motor_serial_timer.start(50)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        self.video_timer = QTimer(self)
        self.video_timer.timeout.connect(self._update_video_frame)

        sys.stdout = StreamToLogger(self.log)
        sys.stderr = StreamToLogger(self.log)

        self.select_process_stage("escarmenado", load_now=False)
        self._sync_export_buttons_state()
        self._configure_initial_window_geometry()
        QTimer.singleShot(120, self._prompt_initial_session_data)

    def _get_current_tracker(self, process_key=None):
        pk = process_key or self.current_stage_key or "escarmenado"
        if pk not in self.trackers_por_proceso:
            self.trackers_por_proceso[pk] = TrackerUniversalProceso(
                min_hits=4, max_age=45, max_dist_px=260.0, reid_memory_frames=180
            )
        return self.trackers_por_proceso[pk]

    def _is_video_running(self):
        return self.video_cap is not None and self.video_cap.isOpened() and (self.video_timer.isActive() or self.video_paused)

    def _reopen_session_if_needed(self):
        """Reabre la sesión si el usuario modifica datos o inicia una nueva inspección tras finalizar."""
        if self.session_finalized:
            self.session_finalized = False
            self.session_finalized_at = ""
            self._sync_export_buttons_state()
            self._refresh_report_preview()

    def _prompt_initial_session_data(self):
        dlg = SessionSetupDialog(self, self.gestor_procesos, initial_process=self.current_stage_key or "escarmenado")
        if dlg.exec_() == QDialog.Accepted and getattr(dlg, "selected_process", None):
            self._reopen_session_if_needed()
            if dlg.selected_process != self.current_stage_key:
                self.select_process_stage(dlg.selected_process, load_now=False)
            self._refresh_session_summary_label()
            self._refresh_class_counts_ui()
            self._refresh_report_preview()

    def _open_session_dialog(self):
        dlg = SessionSetupDialog(self, self.gestor_procesos, initial_process=self.current_stage_key or "escarmenado")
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
        for path in (os.path.join(self.base_dir, filename), filename):
            if os.path.exists(path):
                pm = QPixmap(path)
                if not pm.isNull():
                    return pm
        return None

    def _init_ui(self):
        """Inicializa la interfaz clara institucional con exportación exclusiva a Excel (.xlsx)."""
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        main_layout = QVBoxLayout(self.central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # --- Barra Superior ---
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

        # --- Área de Contenido Principal ---
        content_area = QWidget()
        content_area.setObjectName("contentArea")
        self.content_layout = QHBoxLayout(content_area)
        self.content_layout.setContentsMargins(12, 12, 12, 12)
        self.content_layout.setSpacing(0)

        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(10)
        self.main_splitter.splitterMoved.connect(self._on_splitter_moved)

        self.video_label = QLabel("Seleccione una etapa e inicie la detección, analice un video o cargue una imagen")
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

        # --- 1. Selector de Etapa ---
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

        # Selector de modo de Cardado VISIBLE AFUERA ni bien se selecciona Cardado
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

        # Resumen compacto de sesión + botón editar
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

        # Botón principal de detección en tiempo real (cámara)
        self.detect_button = QPushButton("Iniciar detección")
        self.detect_button.setObjectName("detectButton")
        self.detect_button.setMinimumHeight(40)
        self.detect_button.setCursor(Qt.PointingHandCursor)
        self.detect_button.clicked.connect(self.start_detection)
        self.sidebar_layout.addWidget(self.detect_button)

        # --- Sección Minimizable: Grabar / Video / Probar Imagen ---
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

        # Contador de tiempo y frame del video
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

        # --- 2. Estado + Barra + Cuadros Contadores de Colores ---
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

        # Cuadros contadores de colores sincronizados con el proceso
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

        # --- 3. Secciones Minimizables ---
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

        # Sección minimizable de Análisis Especializado por Etapa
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
        for lbl in (self.homog_m1_label, self.homog_m2_label, self.homog_m3_label, self.homog_m4_label, self.cardado_track_lbl):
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

        # Sección minimizable: Control de motor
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

        # --- Finalizar Sesión + Boleta Excel ---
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

        # Sección minimizable: Registro de eventos
        self.sec_log = CollapsibleSection("Registro de eventos", expanded=False)
        self.log_area = QTextEdit()
        self.log_area.setReadOnly(True)
        self.log_area.setMinimumHeight(95)
        self.sec_log.addWidget(self.log_area)
        self.sidebar_layout.addWidget(self.sec_log)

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
        self.session_finalized_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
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
            out_dir = os.path.join(self.base_dir, REPORTS_DIR)
            os.makedirs(out_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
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
            saved_path = escribir_reporte_excel(chosen_path, procs, evs, finalized_at=self.session_finalized_at)
            self.log(f"Informe Excel guardado correctamente: {saved_path}")
            QMessageBox.information(self, "Informe Excel guardado", f"Informe Excel guardado en:\n{saved_path}")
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
        """
        Actualiza los cuadros contadores de colores con el tipo contado y los mismos
        colores de bounding boxes asignados al proceso activo, manteniendo el tema claro.
        """
        pk = self.current_stage_key or "escarmenado"
        p = self.gestor_procesos.get(pk)
        cfg = self._get_stage_config(pk)
        proc_label = cfg.get("short_label", pk)
        colors_map = cfg.get("colors", {})

        c0_hex = _bgr_to_hex(colors_map.get(0, (48, 59, 198)))
        c1_hex = _bgr_to_hex(colors_map.get(1, (55, 142, 46)))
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
        cardado_mode = self.loaded_cardado_mode if self.loaded_model_key == "cardado" else self.current_cardado_mode
        return stage_key == "cardado" and cardado_mode == "segmentacion"

    def _is_hilado_mode(self):
        stage_key = self.loaded_model_key or self.current_stage_key
        return stage_key == "hilado"

    def _sync_stage_ui_mode(self):
        """Muestra el selector de Cardado afuera al elegir Cardado y adapta la sección de análisis."""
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
        if self.test_image_bgr is not None and not self.timer.isActive() and not self._is_video_running() and self.current_stage_key == "hilado":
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
            if self.test_image_bgr is not None and not self.timer.isActive() and not self._is_video_running() and self.current_stage_key == "hilado":
                self._run_test_image_inference()

    def _refresh_optical_calib_label(self):
        if not hasattr(self, "hilado_calib_status_lbl"):
            return
        perp_mm, _ = self.optico_sensor.distancia_trabajo_mm()
        intr_txt = f"K Calib (RMS {self.optico_sensor.intrinsic_rms:.2f}px)" if self.optico_sensor.intrinsic_calibrated else "K Inicial"
        pnp_txt = f"PnP ({self.optico_sensor.pnp_rms_px:.2f}px)" if self.optico_sensor.pnp_calibrated else "Pose manual"
        self.hilado_calib_status_lbl.setText(f"{intr_txt} | {pnp_txt} | Z={perp_mm:.1f} mm")

    def _resolve_model_path(self, filename):
        direct_path = os.path.join(self.base_dir, filename)
        if os.path.exists(direct_path):
            return direct_path
        cwd_path = os.path.join(os.getcwd(), filename)
        if os.path.exists(cwd_path):
            return cwd_path
        raise FileNotFoundError(f"No se encontró '{filename}' en '{self.base_dir}'.")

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
        mode = self.loaded_cardado_mode if self.loaded_model_key == "cardado" else self.current_cardado_mode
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
    # ANÁLISIS DE VIDEO (.WEBM, .MP4, ETC.) CON CONTADOR DE TIEMPO Y VELOCIDAD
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
        cur_str = _format_seconds_mmss(cur_sec)
        tot_str = _format_seconds_mmss(tot_sec) if tot_sec > 0 else "--:--"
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

        print(f"Iniciando análisis de video: {os.path.basename(file_path)} ({fps:.1f} FPS, vel={self.video_speed:.2f}x)")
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
            cur_str = _format_seconds_mmss(est_sec)
            tot_str = _format_seconds_mmss(tot_sec) if tot_sec > 0 else "--:--"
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
            self.video_label.setText("Seleccione una etapa e inicie la detección, analice un video o cargue una imagen")
            self._sync_stage_ui_mode()
        print("Imagen de prueba limpiada.")

    # ------------------------------------------------------------------
    # ESTILOS (PALETA CLARA SOBRIA ADAPTADA A LA IMAGEN DE REFERENCIA)
    # ------------------------------------------------------------------
    def _apply_styles(self):
        self.setStyleSheet("""
- {
                font-family: 'Segoe UI', 'Ubuntu', 'Arial', sans-serif;
                color: #1F2328;
            }
            QMainWindow, #contentArea, QDialog {
                background-color: #F2F3F5;
            }
            QSplitter::handle {
                background-color: #F2F3F5;
            }
            QSplitter::handle:hover {
                background-color: #D8DCE3;
            }
            #titleBar {
                background-color: #FFFFFF;
                border-bottom: 1px solid #E1E4E8;
            }
            #logoBox {
                background: transparent;
                color: #6E7781;
                font-size: 11px;
            }
            #videoLabel {
                background-color: #151515;
                border: 1px solid #D0D5DD;
                border-radius: 3px;
                color: #D0D5DD;
                font-size: 14px;
                padding: 12px;
            }
            #sidebarScroll {
                background-color: #FFFFFF;
                border: 1px solid #DCE0E5;
                border-radius: 3px;
            }
            #sidebar {
                background-color: #FFFFFF;
                border: none;
            }
            #toggleSidebarBtn {
                background-color: #8E2424;
                border: 1px solid #7A1E1E;
                border-radius: 4px;
                color: #FFFFFF;
                font-size: 14px;
                font-weight: 700;
                padding: 0px;
            }
            #toggleSidebarBtn:hover {
                background-color: #A32A2A;
                border-color: #8E2424;
            }
            #toggleSidebarBtn:pressed {
                background-color: #6E1A1A;
            }
            #fullscreenBtn {
                background-color: #F8F9FA;
                border: 1px solid #D0D5DD;
                border-radius: 4px;
                color: #1F2328;
                font-size: 14px;
                font-weight: 600;
                padding: 0px;
            }
            #fullscreenBtn:hover {
                background-color: #EEF1F4;
                border-color: #B6BEC8;
            }
            #touchStepBtn {
                background-color: #F8F9FA;
                border: 1px solid #D0D5DD;
                border-radius: 4px;
                color: #1F2328;
                font-size: 14px;
                font-weight: 700;
                padding: 0px;
            }
            #touchStepBtn:hover {
                background-color: #EEF1F4;
            }
            #touchStepBtn:pressed {
                background-color: #E2E6EC;
            }
            #collapseBtn {
                background-color: #F8F9FA;
                border: 1px solid #DCE0E5;
                border-radius: 3px;
                text-align: left;
                padding: 5px 8px;
                font-size: 11px;
                font-weight: 600;
                color: #1F2328;
            }
            #collapseBtn:hover {
                background-color: #F0F2F5;
            }
            #collapseBtn:checked {
                background-color: #F3F4F6;
                border-color: #C8CED6;
            }
            #collapsibleContent, #classCountsBox, #cardadoModeBox {
                background-color: #FAFBFD;
                border: 1px solid #E1E4E8;
                border-radius: 3px;
            }
            #tileLabel {
                font-size: 11px;
                font-weight: 600;
                color: #424A53;
                background: transparent;
            }
            #tileNum {
                font-family: 'Consolas', 'DejaVu Sans Mono', 'Courier New', monospace;
                font-size: 18px;
                font-weight: 700;
                color: #1F2328;
                background: transparent;
            }
            #miniBtn {
                padding: 2px 7px;
                font-size: 10px;
            }
            #sectionLabel {
                font-size: 12px;
                font-weight: 700;
                color: #1F2328;
                background: transparent;
            }
            #mutedLabel {
                font-size: 11px;
                color: #57606A;
                background: transparent;
            }
            #monoValue {
                font-family: 'Consolas', 'DejaVu Sans Mono', 'Courier New', monospace;
                font-size: 11px;
                font-weight: 600;
                color: #1F2328;
                background: transparent;
            }
            #monoMuted {
                font-family: 'Consolas', 'DejaVu Sans Mono', 'Courier New', monospace;
                font-size: 10px;
                color: #656D76;
                background: transparent;
            }
            #stageBtn {
                background-color: #F8F9FA;
                border: 1px solid #D0D5DD;
                border-radius: 3px;
                padding: 6px 4px;
                font-size: 11px;
                font-weight: 600;
                color: #24292F;
            }
            #stageBtn:hover {
                background-color: #EEF1F4;
            }
            #stageBtn:checked {
                background-color: #1F2328;
                color: #FFFFFF;
                border: 1px solid #1F2328;
                font-weight: 700;
            }
            #detectButton, #primaryBtn {
                background-color: #1F2328;
                color: #FFFFFF;
                font-size: 13px;
                font-weight: 700;
                padding: 10px 12px;
                border: 1px solid #1F2328;
                border-radius: 3px;
            }
            #detectButton:hover, #primaryBtn:hover {
                background-color: #32383F;
            }
            #detectButton:pressed, #primaryBtn:pressed {
                background-color: #14171A;
            }
            #detectButton[running="true"] {
                background-color: #FDF3F3;
                color: #8E2424;
                border: 1px solid #C94A4A;
            }
            #detectButton[running="true"]:hover {
                background-color: #FAE6E6;
            }
            #finalizeSessionBtn {
                background-color: #8E2424;
                color: #FFFFFF;
                font-size: 12px;
                font-weight: 700;
                padding: 8px 10px;
                border: 1px solid #7A1E1E;
                border-radius: 3px;
            }
            #finalizeSessionBtn:hover {
                background-color: #A32A2A;
            }
            #statusLabel {
                font-size: 12px;
                font-weight: 700;
                padding: 8px 10px;
                border-radius: 3px;
            }
            #statusLabel[status="clean"] {
                background-color: #EDF7EE;
                color: #1E5E24;
                border: 1px solid #B7DEC0;
                border-left: 4px solid #2E7D32;
            }
            #statusLabel[status="warning"] {
                background-color: #FEF8E8;
                color: #7A4F01;
                border: 1px solid #EBD396;
                border-left: 4px solid #D9822B;
            }
            #statusLabel[status="danger"] {
                background-color: #FDF2F2;
                color: #8E2424;
                border: 1px solid #E6B8B8;
                border-left: 4px solid #C62828;
            }
            #statusLabel[status="neutral"] {
                background-color: #F4F5F7;
                color: #57606A;
                border: 1px solid #D0D5DD;
                border-left: 4px solid #8C959F;
            }
            #homogeneityPanel, #hiladoPanel, #stageAnalysisPanel {
                background-color: #FFFFFF;
                border: 1px solid #E1E4E8;
                border-radius: 3px;
            }
            QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {
                background-color: #FFFFFF;
                border: 1px solid #D0D5DD;
                border-radius: 3px;
                padding: 4px 5px;
                font-size: 11px;
                color: #1F2328;
            }
            QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover, QLineEdit:hover {
                border-color: #AEB7C2;
            }
            QComboBox QAbstractItemView {
                background-color: #FFFFFF;
                color: #1F2328;
                selection-background-color: #E9ECEF;
                selection-color: #1F2328;
            }
            QCheckBox {
                font-size: 11px;
                color: #1F2328;
                spacing: 6px;
            }
            QPushButton {
                background-color: #FFFFFF;
                border: 1px solid #D0D5DD;
                border-radius: 3px;
                padding: 6px 8px;
                font-size: 11px;
                font-weight: 500;
                color: #1F2328;
            }
            QPushButton:hover {
                background-color: #F3F4F6;
                border-color: #B6BEC8;
            }
            QPushButton:pressed {
                background-color: #E6E9ED;
            }
            QPushButton:disabled {
                color: #9AA2AC;
                background-color: #F6F8FA;
                border-color: #E1E4E8;
            }
            #motorActionBtn {
                border-left: 3px solid #2E7D32;
            }
            #motorStopBtn {
                border-left: 3px solid #C62828;
            }
            QSlider::groove:horizontal {
                height: 7px;
                background: #E1E4E8;
                border-radius: 3px;
            }
            QSlider::sub-page:horizontal {
                background: #57606A;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #1F2328;
                border: 1px solid #1F2328;
                width: 22px;
                height: 22px;
                margin: -8px 0;
                border-radius: 11px;
            }
            QTextEdit {
                background-color: #F8F9FA;
                border: 1px solid #D8DCE3;
                border-radius: 3px;
                padding: 5px;
                font-family: 'Consolas', 'DejaVu Sans Mono', 'Courier New', monospace;
                font-size: 10px;
                color: #24292F;
            }
            QGroupBox {
                border: 1px solid #D8DCE3;
                border-radius: 3px;
                margin-top: 8px;
                padding-top: 8px;
                color: #1F2328;
                font-weight: 600;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
            QTabWidget::pane {
                border: 1px solid #D8DCE3;
                background-color: #FFFFFF;
            }
            QTabBar::tab {
                background-color: #F2F3F5;
                color: #57606A;
                padding: 6px 12px;
                border: 1px solid #D8DCE3;
            }
            QTabBar::tab:selected {
                background-color: #FFFFFF;
                color: #1F2328;
                font-weight: 600;
            }
            QScrollBar:vertical {
                background: #F4F5F7;
                width: 10px;
                margin: 0px;
            }
            QScrollBar::handle:vertical {
                background: #C4C9D1;
                min-height: 24px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical:hover {
                background: #A6AEBA;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
        """)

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
    # INDICADORES DE ESTADO Y BARRA DE PROGRESO (ESTILO CLARO SOBRIO)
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
            self.gauge_value_label.setText(f"Alta: {resultado.votos_alta}/4 · Baja: {resultado.votos_baja}/4")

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
        if serial is None:
            self.motor_port_combo.addItem("pyserial no instalado")
            return

        ports = []
        if platform.system() == "Windows":
            try:
                from serial.tools import list_ports
                ports = [p.device for p in list_ports.comports()]
            except Exception:
                ports = []
        else:
            ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))

        if ports:
            self.motor_port_combo.addItems(ports)
            if current in ports:
                self.motor_port_combo.setCurrentText(current)
        else:
            self.motor_port_combo.addItem("No encontrado")

    def _toggle_motor_connection(self):
        if serial is None:
            QMessageBox.warning(
                self,
                "PySerial requerido",
                f"No se pudo importar pyserial.\n{SERIAL_IMPORT_ERROR}",
            )
            return

        if self.serial_port is not None and self.serial_port.is_open:
            self._disconnect_motor()
            return

        port_name = self.motor_port_combo.currentText().strip()
        if not port_name or port_name in ("No encontrado", "Sin puertos", "pyserial no instalado"):
            QMessageBox.warning(self, "Motor", "No hay puerto Arduino seleccionado.")
            return

        try:
            self.serial_port = serial.Serial(port_name, 115200, timeout=0.05)
            time.sleep(2.0)
            self.serial_port.reset_input_buffer()
            self.motor_connection_label.setText(f"Arduino: conectado ({port_name})")
            self.motor_connect_button.setText("Desconectar")
            print(f"[Motor] Conectado a {port_name}")
            self._send_motor_command("STATUS")
        except Exception as e:
            self.serial_port = None
            QMessageBox.critical(self, "Error Serial Motor", f"No se pudo conectar a {port_name}:\n{e}")

    def _disconnect_motor(self):
        if self.serial_port is not None:
            try:
                if self.serial_port.is_open:
                    self._send_motor_command("STOP", quiet=True)
                    self.serial_port.close()
            except Exception:
                pass
            self.serial_port = None
        self.motor_running = False
        self.motor_connection_label.setText("Arduino: desconectado")
        self.motor_connect_button.setText("Conectar")
        print("[Motor] Desconectado.")

    def _send_motor_command(self, cmd, quiet=False):
        if self.serial_port is None or not self.serial_port.is_open:
            if not quiet:
                QMessageBox.warning(self, "Motor", "Conecta primero el Arduino.")
            return False
        try:
            self.serial_port.write((cmd.strip() + "\n").encode("utf-8"))
            self.serial_port.flush()
            if not quiet:
                print(f"[Motor ->] {cmd.strip()}")
            return True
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
        if self.serial_port is not None and self.serial_port.is_open:
            self._send_motor_command(f"SPEED {self.motor_speed}", quiet=True)

    def _read_motor_serial(self):
        if self.serial_port is None or not self.serial_port.is_open:
            return
        try:
            while self.serial_port.in_waiting > 0:
                line = self.serial_port.readline().decode("utf-8", errors="ignore").strip()
                if line:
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
        event.accept()


if __name__ == "__main__":
    if hasattr(Qt, "AA_EnableHighDpiScaling"):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, "AA_UseHighDpiPixmaps"):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    window = MainWindow()
    sys.exit(app.exec_())