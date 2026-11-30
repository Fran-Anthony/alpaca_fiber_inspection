"""Configuración compartida por producción y simulación de lavado."""
import copy
import json
import math
import os
from pathlib import Path

from ..paths import CONFIG_DIR, PROJECT_DIR

DEFAULT_CONFIG_PATH = CONFIG_DIR / "dirtiness_config.json"


DEFAULT_CONFIG = {
    "camera": {"backend": "mindvision", "source": "/dev/video0", "width": 2448,
               "height": 2048, "fps": 15, "roi": None, "belt_axis": "auto"},
    "detection": {"weights": "models/bestS.pt", "tile_size": 640, "overlap": 128,
                  "base_conf": 0.08, "conf_particle": 0.10, "conf_straw": 0.15,
                  "nms_iou": 0.45, "class_agnostic": False, "batch_size": 4,
                  "device": None, "prefer_engine": True},
    "tracking": {"min_hits": 3, "max_age": 8, "max_dist_px": 120.0,
                 "min_motion_px": 2.0, "phase_corr_min_response": 0.15,
                 "max_motion_fraction": 0.30, "reid_iou": 0.5},
    "coverage": {"mode": "otsu", "fixed_luma_threshold": 110, "min_coverage": 0.15},
    "scoring": {"w_particle": 1.0, "w_straw": 1.0, "T1_apta": 12.0,
                "T2_reproceso": 25.0, "S1_straw_obs": 7.0, "S2_straw_reproceso": 15.0,
                "calibrated_note": "Umbrales provisionales. Validar con especialista textil; índice óptico propio."},
    "report": {"output_dir": "runtime/reportes_fibra", "top_separation_s": 5.0},
}


def validate_config(config):
    def number(section, key, low, high=None, integer=False):
        value = config[section][key]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < low
                or (high is not None and value > high)
                or (integer and type(value) is not int)):
            raise ValueError(f"Valor inválido para {section}.{key}: {value}")

    for key in ("width", "height"):
        number("camera", key, 640, integer=True)
    number("camera", "fps", 0.1, 240)
    if config["camera"]["backend"] not in ("mindvision", "uvc", "video", "images", "synthetic"):
        raise ValueError("Backend de cámara desconocido.")
    if config["camera"]["belt_axis"] not in ("auto", "x", "y"):
        raise ValueError("belt_axis debe ser auto, x o y.")
    for section, key in (("detection","class_agnostic"), ("detection","prefer_engine")):
        if type(config[section][key]) is not bool:
            raise ValueError(f'{section}.{key} debe ser booleano.')
    for section, key in (("detection","weights"), ("report","output_dir")):
        if not isinstance(config[section][key],str) or not config[section][key].strip():
            raise ValueError(f'{section}.{key} debe ser una ruta no vacía.')
    roi = config["camera"]["roi"]
    if roi is not None:
        if not isinstance(roi, list) or len(roi) != 4 or any(type(v) is not int for v in roi):
            raise ValueError("La ROI debe contener cuatro enteros.")
        x1, y1, x2, y2 = roi
        if not (0 <= x1 < x2 <= config["camera"]["width"] and
                0 <= y1 < y2 <= config["camera"]["height"] and
                x2-x1 >= 640 and y2-y1 >= 640):
            raise ValueError("ROI fuera de límites o menor de 640 × 640.")
    if (config["detection"]["tile_size"], config["detection"]["overlap"]) != (640, 128):
        raise ValueError("El modelo requiere tiling nativo 640/128.")
    for key in ("base_conf", "conf_particle", "conf_straw", "nms_iou"):
        number("detection", key, 0.001, 1)
    if config["detection"]["base_conf"] > min(config["detection"]["conf_particle"], config["detection"]["conf_straw"]):
        raise ValueError("base_conf debe ser menor o igual que los umbrales altos.")
    number("detection", "batch_size", 1, integer=True)
    number("tracking", "min_hits", 1, 10, integer=True)
    number("tracking", "max_age", 0, integer=True)
    number("tracking", "max_dist_px", 1)
    number("tracking", "min_motion_px", 0)
    number("tracking", "phase_corr_min_response", 0, 1)
    number("tracking", "max_motion_fraction", 0.001, 0.49)
    number("tracking", "reid_iou", 0.1, 1)
    if config["coverage"]["mode"] not in ("otsu", "fixed_threshold"):
        raise ValueError("coverage.mode debe ser otsu o fixed_threshold.")
    number("coverage", "fixed_luma_threshold", 0, 255)
    number("coverage", "min_coverage", 0.001, 1)
    for key in ("w_particle", "w_straw", "T1_apta", "T2_reproceso", "S1_straw_obs", "S2_straw_reproceso"):
        number("scoring", key, 0)
    for a, b in (("T1_apta", "T2_reproceso"), ("S1_straw_obs", "S2_straw_reproceso")):
        if not config["scoring"][a] < config["scoring"][b]:
            raise ValueError(f"{a} debe ser menor que {b}.")
    number("report", "top_separation_s", 0)
    return config


def load_config(path=None):
    path = Path(path or os.environ.get("ALPACA_DIRTINESS_CONFIG", DEFAULT_CONFIG_PATH))
    config = copy.deepcopy(DEFAULT_CONFIG)
    if path.exists():
        supplied = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(supplied, dict):
            raise ValueError("La configuración debe ser un objeto JSON.")
        for section, values in supplied.items():
            if section not in config or not isinstance(values, dict):
                raise ValueError(f"Sección de configuración inválida: {section}")
            unknown = values.keys() - config[section].keys()
            if unknown:
                raise ValueError(f"Parámetros desconocidos en {section}: {sorted(unknown)}")
            config[section].update(values)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return validate_config(config)


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_DIR / path
