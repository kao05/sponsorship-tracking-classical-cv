"""Métricas de evaluación (Etapa 3: solo IoU; el resto llega en la Etapa 7)."""
import math


def iou_xywh(a, b):
    """IoU entre dos cajas (x, y, w, h). Devuelve 0.0 si alguna es None o NaN."""
    if a is None or b is None or any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (*a, *b)):
        return 0.0
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0