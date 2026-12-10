"""Extracción de características. Etapa 3: solo SIFT (ORB y AKAZE llegan en la Etapa 4)."""
from dataclasses import dataclass

import cv2
import numpy as np

from sponsortrack import config
from sponsortrack.ingestion.logo_loader import load_logo


def crear_detector(nombre="sift", contraste=0.04):
    if nombre != "sift":
        raise NotImplementedError("Etapa 3: solo SIFT")
    return cv2.SIFT_create(contrastThreshold=contraste)


@dataclass
class Referencia:
    nombre: str
    img: np.ndarray        # BGR, ancho SIFT_LOGO_WIDTH
    mascara: np.ndarray    # 255 = logo
    kps: tuple
    desc: object           # ndarray o None si no hay keypoints
    esquinas: np.ndarray   # (4,1,2) float32: caja del logo dentro de la referencia


def extraer(gray, detector, mascara=None):
    return detector.detectAndCompute(gray, mascara)


def preparar_referencia(archivo, solo_borde, detector, ancho=config.SIFT_LOGO_WIDTH):
    """Carga el logo, lo lleva a `ancho` px y precalcula sus descriptores (offline)."""
    img, mask = load_logo(config.LOGOS_DIR / archivo, solo_borde)
    h, w = img.shape[:2]
    tam = (ancho, max(1, round(h * ancho / w)))
    img = cv2.resize(img, tam, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, tam, interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kps, desc = extraer(gray, detector, mask)
    x, y, bw, bh = cv2.boundingRect(mask)
    esquinas = np.float32([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]]).reshape(-1, 1, 2)
    return Referencia(archivo, img, mask, kps, desc, esquinas)


def mascara_franja(alto, ancho):
    """Máscara del fotograma que deja fuera la franja superior de gráficos de transmisión."""
    m = np.full((alto, ancho), 255, np.uint8)
    m[: round(alto * config.EXCLUDE_TOP_FRAC)] = 0
    return m


def extraer_frame(frame_bgr, detector):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return extraer(gray, detector, mascara_franja(*gray.shape))