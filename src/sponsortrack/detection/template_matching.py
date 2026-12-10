"""Detector de respaldo por Template Matching multiescala con bordes Canny (Etapa 4)."""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from sponsortrack import config
from sponsortrack.ingestion.logo_loader import load_logo
from sponsortrack.geometry.homography import Deteccion
from sponsortrack.detection.color_prefilter import validar_bbox_color


@dataclass
class EscalaPlantilla:
    ancho_ref: int
    angulo: float
    edges_blur: np.ndarray   # float32 suavizado a escala de procesamiento


@dataclass
class PlantillaCanny:
    nombre: str
    escala_frame: float
    escalas: list            # lista de EscalaPlantilla


@dataclass
class CoincidenciaTemplate:
    variante: str
    bbox: tuple              # (x, y, w, h) en resolución original del fotograma
    score: float             # correlación base en bordes Canny [0, 1]
    score_final: float       # score + bonificación cromática opcional
    ancho_ref: int
    angulo: float
    deteccion: Deteccion


def _extraer_bordes_suavizados(gray, canny_low, canny_high, k_blur, mascara=None):
    """Calcula bordes Canny y los suaviza ligeramente para tolerar deformaciones de 1-2 px."""
    bordes = cv2.Canny(gray, int(canny_low), int(canny_high))
    if mascara is not None:
        bordes = cv2.bitwise_and(bordes, bordes, mask=mascara)
    k = int(k_blur)
    if k > 1:
        if k % 2 == 0:
            k += 1
        bordes = cv2.GaussianBlur(bordes, (k, k), 0)
    return bordes.astype(np.float32)


def _rotar_parche(img, mask, angulo):
    """Rota imagen y máscara manteniendo el contorno completo sin recortes."""
    if abs(angulo) < 1e-3:
        return img, mask
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angulo, 1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    nw = int(round(h * sin_a + w * cos_a))
    nh = int(round(h * cos_a + w * sin_a))
    M[0, 2] += (nw / 2.0) - cx
    M[1, 2] += (nh / 2.0) - cy
    img_r = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    mask_r = cv2.warpAffine(mask, M, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=0)
    return img_r, mask_r


def preparar_plantilla_canny(
    archivo,
    solo_borde,
    anchos=config.TM_ANCHOS_BUSQUEDA,
    angulos=config.TM_ANGULOS,
    escala_frame=config.TM_ESCALA_FRAME,
    canny_low=config.TM_CANNY_LOW,
    canny_high=config.TM_CANNY_HIGH,
    k_blur=config.TM_BLUR_KERNEL,
):
    """Precalcula offline la pirámide multiescala de bordes Canny para una variante."""
    img, mask = load_logo(config.LOGOS_DIR / archivo, solo_borde)
    x, y, bw, bh = cv2.boundingRect(mask)
    if bw <= 0 or bh <= 0:
        raise ValueError(f"Máscara vacía en logotipo: {archivo}")

    # Recortar estrictamente al bounding box del logotipo
    img_crop = img[y : y + bh, x : x + bw]
    mask_crop = mask[y : y + bh, x : x + bw]
    gray_base = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)

    escalas = []
    for ang in angulos:
        gray_r, mask_r = _rotar_parche(gray_base, mask_crop, ang)
        rx, ry, rbw, rbh = cv2.boundingRect(mask_r)
        if rbw <= 0 or rbh <= 0:
            continue
        gray_r = gray_r[ry : ry + rbh, rx : rx + rbw]
        mask_r = mask_r[ry : ry + rbh, rx : rx + rbw]

        for ancho_ref in anchos:
            tw = max(1, round(ancho_ref * escala_frame))
            th = max(1, round(rbh * (ancho_ref / float(rbw)) * escala_frame))
            if tw < 12 or th < 10:
                continue
            g_s = cv2.resize(gray_r, (tw, th), interpolation=cv2.INTER_AREA)
            m_s = cv2.resize(mask_r, (tw, th), interpolation=cv2.INTER_NEAREST)
            # Dilatar 1 px la máscara para conservar el borde exterior del logotipo
            m_dil = cv2.dilate(m_s, np.ones((3, 3), np.uint8), iterations=1)
            edges_blur = _extraer_bordes_suavizados(g_s, canny_low, canny_high, k_blur, mascara=m_dil)
            if float(edges_blur.std()) < 1e-4:
                continue
            escalas.append(EscalaPlantilla(int(ancho_ref), float(ang), edges_blur))

    return PlantillaCanny(nombre=archivo, escala_frame=float(escala_frame), escalas=escalas)


def preprocesar_bordes_frame(
    frame_bgr,
    escala_frame=config.TM_ESCALA_FRAME,
    canny_low=config.TM_CANNY_LOW,
    canny_high=config.TM_CANNY_HIGH,
    k_blur=config.TM_BLUR_KERNEL,
):
    """Prepara el mapa de bordes Canny suavizados del fotograma excluyendo la franja superior."""
    alto_orig, ancho_orig = frame_bgr.shape[:2]
    top_excl = round(alto_orig * config.EXCLUDE_TOP_FRAC)
    roi_valid = frame_bgr[top_excl:, :]

    if 0 < escala_frame < 1.0:
        w_proc = max(1, round(ancho_orig * escala_frame))
        h_proc = max(1, round(roi_valid.shape[0] * escala_frame))
        roi_proc = cv2.resize(roi_valid, (w_proc, h_proc), interpolation=cv2.INTER_AREA)
    else:
        escala_frame = 1.0
        roi_proc = roi_valid

    gray = cv2.cvtColor(roi_proc, cv2.COLOR_BGR2GRAY)
    edges_blur = _extraer_bordes_suavizados(gray, canny_low, canny_high, k_blur, mascara=None)
    return edges_blur, top_excl, float(escala_frame)


def _nms_candidatos(candidatos, umbral_iou=config.TM_NMS_IOU):
    """Supresión de no máximos sobre candidatos (x, y, w, h, score, score_final, ancho, ang)."""
    if len(candidatos) <= 1:
        return candidatos
    ordenados = sorted(candidatos, key=lambda c: c[5], reverse=True)
    seleccionados = []
    for cand in ordenados:
        cx, cy, cw, ch = cand[:4]
        solapa = False
        for sel in seleccionados:
            sx, sy, sw, sh = sel[:4]
            ix0 = max(cx, sx)
            iy0 = max(cy, sy)
            ix1 = min(cx + cw, sx + sw)
            iy1 = min(cy + ch, sy + sh)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            union = cw * ch + sw * sh - inter
            if union > 0 and (inter / union) >= umbral_iou:
                solapa = True
                break
        if not solapa:
            seleccionados.append(cand)
    return seleccionados


def _construir_deteccion_desde_bbox(bbox, score, n_escalas):
    """Empaqueta una caja (x, y, w, h) en la estructura estándar Deteccion."""
    x, y, w, h = (int(v) for v in bbox)
    quad = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    H = np.array(
        [
            [float(w) / config.SIFT_LOGO_WIDTH, 0.0, float(x)],
            [0.0, float(h) / config.SIFT_LOGO_WIDTH, float(y)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    inliers_equiv = max(1, int(round(score * 100)))
    return Deteccion(H=H, cuadrilatero=quad, bbox=(x, y, w, h), inliers=inliers_equiv, n_buenos=n_escalas)


def detectar_template_multiescala(
    frame_bgr,
    plantilla: PlantillaCanny,
    edges_frame_cache=None,
    umbral_score=config.TM_UMBRAL_SCORE,
    modelo_color=None,
    peso_color=config.TM_PESO_COLOR,
    max_candidatos=3,
) -> list[CoincidenciaTemplate]:
    """Busca una variante de logotipo en el fotograma mediante pirámide de bordes Canny."""
    if not plantilla.escalas:
        return []

    alto_orig, ancho_orig = frame_bgr.shape[:2]
    if edges_frame_cache is None:
        edges_frame, top_excl, esc = preprocesar_bordes_frame(
            frame_bgr, escala_frame=plantilla.escala_frame
        )
    else:
        edges_frame, top_excl, esc = edges_frame_cache

    fh, fw = edges_frame.shape[:2]
    inv = 1.0 / esc
    area_min_orig = config.MIN_LOGO_AREA_PX * (ancho_orig / config.REF_WIDTH) ** 2

    brutos = []
    for item in plantilla.escalas:
        th, tw = item.edges_blur.shape[:2]
        if tw >= fw or th >= fh:
            continue

        res = cv2.matchTemplate(edges_frame, item.edges_blur, cv2.TM_CCOEFF_NORMED)
        # Buscar picos locales por encima de un margen ligeramente inferior al umbral base
        umbral_busqueda = max(0.25, umbral_score - peso_color)
        ys, xs = np.where(res >= umbral_busqueda)
        if xs.size == 0:
            continue

        # Conservar los top-5 picos de esta escala para evitar explosión combinatoria
        vals = res[ys, xs]
        if vals.size > 5:
            top_idx = np.argpartition(vals, -5)[-5:]
            xs, ys, vals = xs[top_idx], ys[top_idx], vals[top_idx]

        for px, py, score_raw in zip(xs, ys, vals):
            bx = max(0, int(round(px * inv)))
            by = max(top_excl, int(round(top_excl + py * inv)))
            bw = min(ancho_orig - bx, int(round(tw * inv)))
            bh = min(alto_orig - by, int(round(th * inv)))
            if bw * bh < area_min_orig:
                continue

            score = float(score_raw)
            bonus = 0.0
            if modelo_color is not None and not modelo_color.es_acromatico and peso_color > 0:
                _, cob = validar_bbox_color(frame_bgr, (bx, by, bw, bh), modelo_color)
                bonus = float(peso_color) * cob

            score_final = score + bonus
            if score_final >= umbral_score:
                brutos.append((bx, by, bw, bh, score, score_final, item.ancho_ref, item.angulo))

    filtrados = _nms_candidatos(brutos)
    filtrados.sort(key=lambda c: c[5], reverse=True)

    resultados = []
    for bx, by, bw, bh, score, score_final, ancho_ref, angulo in filtrados[:max_candidatos]:
        det = _construir_deteccion_desde_bbox((bx, by, bw, bh), score_final, len(plantilla.escalas))
        resultados.append(
            CoincidenciaTemplate(
                variante=plantilla.nombre,
                bbox=(bx, by, bw, bh),
                score=round(score, 4),
                score_final=round(score_final, 4),
                ancho_ref=ancho_ref,
                angulo=angulo,
                deteccion=det,
            )
        )
    return resultados


def detectar_mejor_template_marca(
    frame_bgr,
    plantillas_variantes: list[PlantillaCanny],
    edges_frame_cache=None,
    umbral_score=config.TM_UMBRAL_SCORE,
    modelos_color_por_variante=None,
) -> Optional[CoincidenciaTemplate]:
    """Evalúa todas las variantes de una marca y devuelve la coincidencia de mayor puntuación."""
    if edges_frame_cache is None:
        escala = plantillas_variantes[0].escala_frame if plantillas_variantes else config.TM_ESCALA_FRAME
        edges_frame_cache = preprocesar_bordes_frame(frame_bgr, escala_frame=escala)

    mejor = None
    for plantilla in plantillas_variantes:
        mod_color = None
        if modelos_color_por_variante is not None:
            mod_color = modelos_color_por_variante.get(plantilla.nombre)
        cands = detectar_template_multiescala(
            frame_bgr,
            plantilla,
            edges_frame_cache=edges_frame_cache,
            umbral_score=umbral_score,
            modelo_color=mod_color,
            max_candidatos=1,
        )
        if cands and (mejor is None or cands[0].score_final > mejor.score_final):
            mejor = cands[0]
    return mejor