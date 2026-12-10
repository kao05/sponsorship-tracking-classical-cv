"""Emparejamiento de descriptores con selección automática de métrica (L2 / Hamming) y test de Lowe."""
import cv2
import numpy as np

from sponsortrack import config


def _resolver_norma(desc_ref, metodo=None):
    """Devuelve cv2.NORM_L2 para descriptores flotantes o cv2.NORM_HAMMING para binarios."""
    if metodo is not None:
        m = metodo.strip().lower()
        if m == "sift":
            return cv2.NORM_L2
        if m in ("orb", "akaze"):
            return cv2.NORM_HAMMING
        raise ValueError(f"Método no soportado en emparejamiento: '{metodo}'")
    return cv2.NORM_HAMMING if desc_ref.dtype == np.uint8 else cv2.NORM_L2


def emparejar(desc_ref, desc_frame, ratio=None, metodo=None):
    """Devuelve los emparejamientos buenos (queryIdx = referencia, trainIdx = fotograma)."""
    if desc_ref is None or desc_frame is None or len(desc_ref) < 2 or len(desc_frame) < 2:
        return []
    if desc_ref.dtype != desc_frame.dtype:
        raise TypeError(
            f"Tipos de descriptor incompatibles: ref={desc_ref.dtype} vs frame={desc_frame.dtype}"
        )

    if ratio is None:
        clave = metodo.strip().lower() if metodo is not None else None
        ratio = config.LOWE_RATIOS.get(clave, config.LOWE_RATIO)

    norma = _resolver_norma(desc_ref, metodo=metodo)
    pares = cv2.BFMatcher(norma).knnMatch(desc_ref, desc_frame, k=2)
    return [p[0] for p in pares if len(p) == 2 and p[0].distance < ratio * p[1].distance]