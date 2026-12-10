"""Extracción de características unificada: SIFT, ORB y AKAZE (Etapa 4)."""
from dataclasses import dataclass

import cv2
import numpy as np

from sponsortrack import config
from sponsortrack.ingestion.logo_loader import load_logo


def _inferir_metodo(detector):
    """Deduce el nombre del detector ('sift', 'orb', 'akaze') a partir de la instancia OpenCV."""
    clase = detector.__class__.__name__.lower()
    for nombre in config.DETECTORES_DISPONIBLES:
        if nombre in clase:
            return nombre
    return "sift"


def crear_detector(nombre="sift", contraste=None, nfeatures=None):
    """Crea un extractor de características OpenCV ('sift', 'orb' o 'akaze')."""
    metodo = nombre.strip().lower()
    if metodo == "sift":
        ct = config.SIFT_CONTRAST_THRESH if contraste is None else float(contraste)
        nf = 0 if nfeatures is None else int(nfeatures)
        return cv2.SIFT_create(nfeatures=nf, contrastThreshold=ct)
    if metodo == "orb":
        nf = config.ORB_NFEATURES if nfeatures is None else int(nfeatures)
        fast_th = config.ORB_FAST_THRESH if contraste is None else int(contraste)
        return cv2.ORB_create(
            nfeatures=nf,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=config.ORB_EDGE_THRESHOLD,
            patchSize=config.ORB_PATCH_SIZE,
            fastThreshold=fast_th,
        )
    if metodo == "akaze":
        th = config.AKAZE_THRESHOLD if contraste is None else float(contraste)
        return cv2.AKAZE_create(threshold=th)
    raise ValueError(
        f"Detector no soportado: '{nombre}'. Opciones válidas: {config.DETECTORES_DISPONIBLES}"
    )


@dataclass
class Referencia:
    nombre: str
    img: np.ndarray        # BGR, ancho normalizado
    mascara: np.ndarray    # 255 = logo
    kps: tuple
    desc: object           # ndarray (float32 o uint8) o None si no hay keypoints
    esquinas: np.ndarray   # (4,1,2) float32: caja del logo dentro de la referencia
    metodo: str = "sift"


def extraer(gray, detector, mascara=None):
    """Detecta puntos clave y calcula descriptores sobre una imagen en escala de grises."""
    kps, desc = detector.detectAndCompute(gray, mascara)
    return tuple(kps), desc


def preparar_referencia(archivo, solo_borde, detector, ancho=config.SIFT_LOGO_WIDTH, metodo=None):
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
    nombre_metodo = _inferir_metodo(detector) if metodo is None else metodo.strip().lower()
    return Referencia(archivo, img, mask, kps, desc, esquinas, metodo=nombre_metodo)


def mascara_franja(alto, ancho):
    """Máscara del fotograma que deja fuera la franja superior de gráficos de transmisión."""
    m = np.full((alto, ancho), 255, np.uint8)
    m[: round(alto * config.EXCLUDE_TOP_FRAC)] = 0
    return m


def extraer_frame(frame_bgr, detector):
    """Extrae keypoints y descriptores del fotograma ignorando la franja superior."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return extraer(gray, detector, mascara_franja(*gray.shape))