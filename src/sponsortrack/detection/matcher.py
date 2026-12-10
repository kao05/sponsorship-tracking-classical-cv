"""Emparejamiento de descriptores con el test de la razón de Lowe."""
import cv2

from sponsortrack import config


def emparejar(desc_ref, desc_frame, ratio=config.LOWE_RATIO):
    """Devuelve los emparejamientos buenos (queryIdx = referencia, trainIdx = fotograma)."""
    if desc_ref is None or desc_frame is None or len(desc_ref) < 2 or len(desc_frame) < 2:
        return []
    pares = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_ref, desc_frame, k=2)
    return [p[0] for p in pares if len(p) == 2 and p[0].distance < ratio * p[1].distance]