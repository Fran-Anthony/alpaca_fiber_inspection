"""Utilidades de dibujo y conteo por clase sobre frames anotados."""

import cv2
import numpy as np

from app.config import DEFAULT_FALLBACK_COLORS_BGR
from app.utils import normalize_class_label


def get_class_color(cls_id, color_map=None):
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
                color = get_class_color(cls_id, color_map)
                poly = polys[idx]
                if poly is not None and len(poly) >= 3:
                    pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
                    cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, mask_alpha, image, 1.0 - mask_alpha, 0, image)

            for idx, box in enumerate(res.boxes):
                cls_id = int(box.cls[0])
                color = get_class_color(cls_id, color_map)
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
                color = get_class_color(cls_id, color_map)
                m = cv2.resize(mask_data[idx], (w, h), interpolation=cv2.INTER_NEAREST)
                m_bool = m > 0.5
                overlay[m_bool] = color
            cv2.addWeighted(overlay, mask_alpha, image, 1.0 - mask_alpha, 0, image)

    for box in res.boxes:
        cls_id = int(box.cls[0])
        raw_label = class_names.get(cls_id, str(cls_id)) if isinstance(class_names, dict) else class_names[cls_id]
        label = normalize_class_label(raw_label)
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        color = get_class_color(cls_id, color_map)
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


def draw_tracked_predictions(
    image,
    results,
    tracks_or_dets,
    class_names,
    draw_masks=False,
    mask_alpha=0.34,
    color_map=None,
    min_hits=3,
    is_static=False,
):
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
        color = get_class_color(tr.cls_id, color_map)
        cv2.drawMarker(out, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)
        tag = f"#{tr.track_id} {tr.cls_name}" if tr.counted else f"#{tr.track_id} {tr.cls_name} ({tr.hits}/{min_hits})"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        bx1 = max(0, min(x1, w - tw - 8))
        by1 = min(h - 1, max(th + 6, y2 + th + 6))
        cv2.rectangle(out, (bx1, by1 - th - 4), (min(w - 1, bx1 + tw + 6), by1), color, -1)
        cv2.putText(out, tag, (bx1 + 3, by1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    return out


def count_detections_by_class(results, class_names):
    """Devuelve un diccionario {nombre_clase_normalizado: cantidad_en_frame}."""
    counts = {}
    if results[0].boxes is None or len(results[0].boxes) == 0:
        return counts
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        raw_label = class_names.get(cls_id, str(cls_id)) if isinstance(class_names, dict) else class_names[cls_id]
        norm_label = normalize_class_label(raw_label)
        counts[norm_label] = counts.get(norm_label, 0) + 1
    return counts
