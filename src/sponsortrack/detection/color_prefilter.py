"""Prefiltro cromático mediante retroproyección de histogramas HSV y CIE Lab (Etapa 4)."""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from sponsortrack import config
from sponsortrack.ingestion.logo_loader import load_logo


@dataclass
class ModeloColor:
    nombre: str
    espacio: str                     # "hsv" o "lab"
    hist: Optional[np.ndarray]       # histograma 2D normalizado [0, 255] o None si es acromático
    es_acromatico: bool
    fraccion_cromatica: float
    aspecto_ref: float               # relación ancho/alto de la máscara del logo


def _convertir_y_mascara_cromatica(img_bgr, mascara_base, espacio):
    """Convierte BGR al espacio elegido y filtra píxeles neutros o muy oscuros."""
    esp = espacio.strip().lower()
    if esp == "hsv":
        img_esp = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        s = img_esp[..., 1]
        v = img_esp[..., 2]
        croma_ok = (s >= config.COLOR_MIN_SAT) & (v >= config.COLOR_MIN_VAL)
    elif esp == "lab":
        img_esp = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
        l_ch = img_esp[..., 0].astype(np.float32)
        a_ch = img_esp[..., 1].astype(np.float32) - 128.0
        b_ch = img_esp[..., 2].astype(np.float32) - 128.0
        chroma = np.hypot(a_ch, b_ch)
        croma_ok = (chroma >= config.COLOR_MIN_CHROMA_LAB) & (l_ch >= config.COLOR_MIN_L_LAB)
    else:
        raise ValueError(f"Espacio de color no soportado: '{espacio}'. Use 'hsv' o 'lab'.")

    valida = ((mascara_base > 0) & croma_ok).astype(np.uint8) * 255
    return img_esp, valida


def _params_espacio(espacio):
    """Devuelve (canales, bins, rangos) para cv2.calcHist y cv2.calcBackProject."""
    esp = espacio.strip().lower()
    if esp == "hsv":
        return [0, 1], list(config.COLOR_BINS_HSV), [0, 180, 0, 256]
    if esp == "lab":
        return [1, 2], list(config.COLOR_BINS_LAB), [0, 256, 0, 256]
    raise ValueError(f"Espacio de color no soportado: '{espacio}'. Use 'hsv' o 'lab'.")


def construir_modelo_color(archivo, solo_borde, espacio=config.COLOR_ESPACIO):
    """Precalcula offline el histograma cromático 2D del logotipo dentro de su máscara."""
    img, mask = load_logo(config.LOGOS_DIR / archivo, solo_borde)
    h, w = img.shape[:2]
    ancho = config.SIFT_LOGO_WIDTH
    tam = (ancho, max(1, round(h * ancho / w)))
    img = cv2.resize(img, tam, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, tam, interpolation=cv2.INTER_NEAREST)

    _, _, bw, bh = cv2.boundingRect(mask)
    aspecto = float(bw) / max(1.0, float(bh))

    esp = espacio.strip().lower()
    img_esp, mask_croma = _convertir_y_mascara_cromatica(img, mask, esp)
    total_logo = int(np.count_nonzero(mask))
    total_croma = int(np.count_nonzero(mask_croma))
    fraccion = float(total_croma) / max(1, total_logo)

    if fraccion < config.COLOR_MIN_CHROMA_FRAC or total_croma < 10:
        return ModeloColor(
            nombre=archivo,
            espacio=esp,
            hist=None,
            es_acromatico=True,
            fraccion_cromatica=round(fraccion, 4),
            aspecto_ref=round(aspecto, 3),
        )

    canales, bins, rangos = _params_espacio(esp)
    hist = cv2.calcHist([img_esp], canales, mask_croma, bins, rangos)
    cv2.normalize(hist, hist, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    return ModeloColor(
        nombre=archivo,
        espacio=esp,
        hist=hist,
        es_acromatico=False,
        fraccion_cromatica=round(fraccion, 4),
        aspecto_ref=round(aspecto, 3),
    )


def retroproyectar(frame_bgr, modelo, excluir_franja=True):
    """Calcula el mapa de probabilidad cromática uint8 [0, 255] del modelo en el fotograma."""
    alto, ancho = frame_bgr.shape[:2]
    if modelo.es_acromatico or modelo.hist is None:
        mapa = np.full((alto, ancho), 255, dtype=np.uint8)
        if excluir_franja:
            mapa[: round(alto * config.EXCLUDE_TOP_FRAC)] = 0
        return mapa

    esp = modelo.espacio
    if esp == "hsv":
        img_esp = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    else:
        img_esp = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2Lab)

    canales, _, rangos = _params_espacio(esp)
    prob = cv2.calcBackProject([img_esp], canales, modelo.hist, rangos, scale=1)
    # Suavizado ligero para unir franjas o letras cercanas de un mismo logotipo
    prob = cv2.GaussianBlur(prob, (5, 5), 0)

    if excluir_franja:
        prob[: round(alto * config.EXCLUDE_TOP_FRAC)] = 0
    return prob


def _fusionar_solapadas(cajas, umbral_iou=0.45):
    """Combina cajas candidatas con alto solapamiento tras aplicar margen."""
    if len(cajas) <= 1:
        return cajas
    ordenadas = sorted(cajas, key=lambda c: c[4], reverse=True)
    resultado = []
    for cand in ordenadas:
        cx, cy, cw, ch, cscore = cand
        fusionada = False
        for i, (rx, ry, rw, rh, rscore) in enumerate(resultado):
            ix0 = max(cx, rx)
            iy0 = max(cy, ry)
            ix1 = min(cx + cw, rx + rw)
            iy1 = min(cy + ch, ry + rh)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            union = cw * ch + rw * rh - inter
            if union > 0 and (inter / union) >= umbral_iou:
                nx0 = min(cx, rx)
                ny0 = min(cy, ry)
                nx1 = max(cx + cw, rx + rw)
                ny1 = max(cy + ch, ry + rh)
                resultado[i] = (nx0, ny0, nx1 - nx0, ny1 - ny0, max(cscore, rscore))
                fusionada = True
                break
        if not fusionada:
            resultado.append(cand)
    return resultado


def extraer_rois_color(
    frame_bgr,
    modelo,
    umbral_prob=config.COLOR_BACKPROJ_THRESH,
    escala_proceso=config.COLOR_ESCALA_PROCESO,
    pad_frac=config.COLOR_ROI_PAD_FRAC,
    max_rois=config.COLOR_MAX_ROIS,
    permitir_fallback_acromatico=True,
):
    """Devuelve lista de tuplas (x, y, w, h) de regiones candidatas en resolución original."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    alto_orig, ancho_orig = frame_bgr.shape[:2]
    top_excl_orig = round(alto_orig * config.EXCLUDE_TOP_FRAC)

    if modelo.es_acromatico or modelo.hist is None:
        if permitir_fallback_acromatico and alto_orig > top_excl_orig:
            return [(0, top_excl_orig, ancho_orig, alto_orig - top_excl_orig)]
        return []

    if 0 < escala_proceso < 1.0:
        w_proc = max(1, round(ancho_orig * escala_proceso))
        h_proc = max(1, round(alto_orig * escala_proceso))
        frame_proc = cv2.resize(frame_bgr, (w_proc, h_proc), interpolation=cv2.INTER_AREA)
    else:
        escala_proceso = 1.0
        frame_proc = frame_bgr

    prob = retroproyectar(frame_proc, modelo, excluir_franja=True)
    _, binaria = cv2.threshold(prob, int(umbral_prob), 255, cv2.THRESH_BINARY)

    # Cierre morfológico para consolidar rayas/letras de un mismo logo y apertura para ruido
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, k_close)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, k_open)

    n_comp, _, stats, _ = cv2.connectedComponentsWithStats(binaria)
    inv = 1.0 / escala_proceso
    area_min_orig = config.MIN_LOGO_AREA_PX * 0.45
    area_max_orig = (ancho_orig * alto_orig) * 0.45

    candidatos = []
    for idx in range(1, n_comp):
        x, y, w, h, area_proc = stats[idx]
        area_orig = area_proc * (inv ** 2)
        if area_orig < area_min_orig or area_orig > area_max_orig:
            continue

        parche_prob = prob[y : y + h, x : x + w]
        score = float(parche_prob.mean()) if parche_prob.size > 0 else 0.0

        pad_x = max(6, round(w * pad_frac))
        pad_y = max(6, round(h * pad_frac))
        x0 = max(0, int(round((x - pad_x) * inv)))
        y0 = max(top_excl_orig, int(round((y - pad_y) * inv)))
        x1 = min(ancho_orig, int(round((x + w + pad_x) * inv)))
        y1 = min(alto_orig, int(round((y + h + pad_y) * inv)))
        if x1 > x0 and y1 > y0:
            candidatos.append((x0, y0, x1 - x0, y1 - y0, score))

    fusionados = _fusionar_solapadas(candidatos)
    fusionados.sort(key=lambda c: c[4], reverse=True)
    return [(x, y, w, h) for (x, y, w, h, _) in fusionados[:max_rois]]


def validar_bbox_color(
    frame_bgr,
    bbox,
    modelo,
    umbral_prob=config.COLOR_BACKPROJ_THRESH,
    min_cobertura=config.COLOR_MIN_COBERTURA,
):
    """Verifica si una caja propuesta contiene suficiente evidencia cromática del logotipo."""
    if modelo.es_acromatico or modelo.hist is None:
        return True, 1.0

    alto, ancho = frame_bgr.shape[:2]
    x, y, w, h = (int(v) for v in bbox)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(ancho, x + w), min(alto, y + h)
    if x1 <= x0 or y1 <= y0:
        return False, 0.0

    recorte = frame_bgr[y0:y1, x0:x1]
    prob = retroproyectar(recorte, modelo, excluir_franja=False)
    cobertura = float(np.count_nonzero(prob >= umbral_prob)) / float(prob.size)
    return (cobertura >= min_cobertura), round(cobertura, 4)


def dibujar_rois_color(frame_bgr, rois, color=(255, 220, 0), etiqueta=None):
    """Dibuja las regiones candidatas sobre una copia o fotograma BGR para inspección."""
    for i, (x, y, w, h) in enumerate(rois):
        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
        if etiqueta and i == 0:
            cv2.putText(
                frame_bgr,
                f"{etiqueta} ({len(rois)} ROIs)",
                (x, max(22, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )
    return frame_bgr