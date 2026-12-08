"""Utilidades comunes compartidas entre visión, reportes e interfaz."""

from datetime import datetime


def bgr_to_hex(bgr):
    """Convierte una tupla BGR (0-255) a color hexadecimal #RRGGBB."""
    b, g, r = [int(max(0, min(255, c))) for c in bgr[:3]]
    return f"#{r:02X}{g:02X}{b:02X}"


def format_seconds_mmss(seconds):
    """Formatea una duración en segundos a cadena MM:SS."""
    if seconds is None or seconds < 0:
        return "00:00"
    total_sec = int(seconds)
    mins = total_sec // 60
    secs = total_sec % 60
    return f"{mins:02d}:{secs:02d}"


def normalize_class_label(raw_name):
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


def safe_datetime_now():
    """Obtiene datetime.now() de forma segura incluso si el reloj del sistema falla."""
    try:
        return datetime.now()
    except Exception:
        return datetime(2025, 1, 1, 0, 0, 0)


def safe_zip_datetime_tuple(dt=None):
    """
    Devuelve una tupla (Y, M, D, h, m, s) válida para cabeceras ZIP DOS (años 1980..2107).
    Evita 'ValueError: ZIP does not support timestamps before 1980' cuando el reloj del PC
    se desconfigura (ej. 1970-01-01 o > 2107).
    """
    ref = dt if dt is not None else safe_datetime_now()
    year = max(1980, min(2107, int(ref.year)))
    return (year, int(ref.month), int(ref.day), int(ref.hour), int(ref.minute), int(ref.second))


def safe_iso_timestamp(dt=None):
    """Devuelve timestamp ISO-8601 (W3CDTF) válido de 4 dígitos de año para metadatos XML."""
    y, m, d, hh, mm, ss = safe_zip_datetime_tuple(dt)
    return f"{y:04d}-{m:02d}-{d:02d}T{hh:02d}:{mm:02d}:{ss:02d}Z"


def safe_filename_timestamp(dt=None):
    """Devuelve sello YYYYMMDD_HHMMSS seguro para nombres de archivo en cualquier reloj."""
    ref = dt if dt is not None else safe_datetime_now()
    year = max(1980, min(9999, int(ref.year)))
    return f"{year:04d}{int(ref.month):02d}{int(ref.day):02d}_{int(ref.hour):02d}{int(ref.minute):02d}{int(ref.second):02d}"
