"""RANSAC + homografía, validación del cuadrilátero y proyección del contorno."""
from dataclasses import dataclass

import cv2
import numpy as np

from sponsortrack import config


@dataclass
class Deteccion:
    H: np.ndarray
    cuadrilatero: np.ndarray   # (4,2) float32, esquinas del logo en el fotograma
    bbox: tuple                # (x, y, w, h) enteros
    inliers: int
    n_buenos: int


def _area_con_signo(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def cuadrilatero_valido(quad, esquinas_ref):
    """Convexo, sin reflejar, escala razonable y perspectiva no extrema."""
    q = quad.reshape(4, 2).astype(np.float32)
    r = esquinas_ref.reshape(4, 2).astype(np.float32)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    a_q, a_r = _area_con_signo(q), _area_con_signo(r)
    if a_q * a_r <= 0:                                   # reflexión o degenerado
        return False
    razon_area = abs(a_q) / abs(a_r)
    if not (config.ESCALA_MIN ** 2 <= razon_area <= config.ESCALA_MAX ** 2):
        return False
    lado = lambda i, j: float(np.linalg.norm(q[i] - q[j]))
    for a, b in ((lado(0, 1), lado(3, 2)), (lado(0, 3), lado(1, 2))):   # lados opuestos
        if min(a, b) < 1e-6 or max(a, b) / min(a, b) > config.MAX_RAZON_LADOS:
            return False
    return True


def estimar_homografia(kp_ref, kp_frame, buenos, esquinas_ref,
                       umbral=config.RANSAC_REPROJ_THRESH,
                       min_inliers=config.MIN_INLIERS,
                       min_buenos=config.MIN_GOOD_MATCHES):
    """Devuelve una Deteccion o None si no hay un logo geométricamente válido."""
    if len(buenos) < min_buenos:
        return None
    src = np.float32([kp_ref[m.queryIdx].pt for m in buenos]).reshape(-1, 1, 2)
    dst = np.float32([kp_frame[m.trainIdx].pt for m in buenos]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, umbral)
    if H is None or inl is None:
        return None
    n_inl = int(inl.sum())
    if n_inl < min_inliers:
        return None
    quad = cv2.perspectiveTransform(esquinas_ref, H).reshape(4, 2).astype(np.float32)
    if not cuadrilatero_valido(quad, esquinas_ref):
        return None
    bbox = tuple(int(v) for v in cv2.boundingRect(quad))
    return Deteccion(H, quad, bbox, n_inl, len(buenos))


def dibujar_contorno(frame, det, color=(0, 255, 0), etiqueta=None):
    cv2.polylines(frame, [det.cuadrilatero.astype(np.int32).reshape(-1, 1, 2)], True, color, 3)
    if etiqueta:
        x, y = int(det.cuadrilatero[0][0]), int(det.cuadrilatero[0][1])
        cv2.putText(frame, f"{etiqueta} ({det.inliers})", (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return frame