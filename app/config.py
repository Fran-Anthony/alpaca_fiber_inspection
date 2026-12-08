"""Rutas, constantes globales y configuración de procesos del sistema."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
IMAGES_DIR = ASSETS_DIR / "images"
MODELS_DIR = BASE_DIR / "models"
CONFIG_DIR = BASE_DIR / "config"
REPORTS_DIR_NAME = "reportes_inspeccion"
REPORTS_DIR = BASE_DIR / REPORTS_DIR_NAME

CALIBRATION_PROFILE_FILENAME = "mindvision_color_profile.json"
HILADO_OPTICAL_CALIB_FILENAME = "hilado_optical_calibration.json"
CALIBRATION_PROFILE_PATH = CALIBRATION_PROFILE_FILENAME
HILADO_OPTICAL_CALIB_PATH = HILADO_OPTICAL_CALIB_FILENAME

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


def resolve_model_path(filename, base_dir=None):
    """Busca el archivo de pesos en models/, modelos/, base_dir y directorio actual."""
    root = Path(base_dir) if base_dir else BASE_DIR
    candidates = [
        MODELS_DIR / filename,
        root / "models" / filename,
        root / "modelos" / filename,
        root / filename,
        Path.cwd() / "models" / filename,
        Path.cwd() / filename,
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    raise FileNotFoundError(
        f"No se encontró '{filename}' en '{MODELS_DIR}' ni en '{root}'."
    )


def resolve_asset_image_path(filename, base_dir=None):
    """Busca un archivo de imagen en assets/images/, assets/ y raíz del proyecto."""
    root = Path(base_dir) if base_dir else BASE_DIR
    candidates = [
        IMAGES_DIR / filename,
        root / "assets" / "images" / filename,
        ASSETS_DIR / filename,
        root / "assets" / filename,
        root / filename,
        Path(filename),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return None


def resolve_config_file_path(filename, base_dir=None, for_write=False):
    """
    Resuelve la ruta de un archivo de calibración JSON.
    Lee de config/ o raíz (compatibilidad previa); al escribir crea config/ si no existe en raíz.
    """
    root = Path(base_dir) if base_dir else BASE_DIR
    cfg_dir = root / "config" if base_dir else CONFIG_DIR
    cfg_candidate = cfg_dir / filename
    root_candidate = root / filename

    if cfg_candidate.exists():
        return str(cfg_candidate)
    if root_candidate.exists():
        return str(root_candidate)

    if for_write:
        cfg_dir.mkdir(parents=True, exist_ok=True)
    return str(cfg_candidate)
