"""Seguimiento disperso por esquinas de Harris y flujo óptico Lucas-Kanade (Etapa 5)."""
from dataclasses import dataclass

import cv2
import numpy as np

from sponsortrack import config
from sponsortrack.geometry.homography import cuadrilatero_valido


@dataclass
class ResultadoKLT:
    ok: bool
    bbox: tuple | None                    # (x, y, w, h) enteros dentro del fotograma
    cuadrilatero: np.ndarray | None       # (4, 2) float32 actualizado y suavizado
    puntos: np.ndarray | None             # (N, 2) float32 puntos sobrevivientes actuales
    n_puntos: int = 0
    inliers: int = 0
    motivo_perdida: str | None = None


def _a_gris(frame):
    """Convierte a escala de grises si el fotograma viene en BGR."""
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _mascara_cuadrilatero(alto, ancho, cuadrilatero):
    """Genera una máscara binaria rellena dentro del cuadrilátero (4, 2)."""
    mask = np.zeros((alto, ancho), dtype=np.uint8)
    poly = np.round(np.asarray(cuadrilatero, dtype=np.float32).reshape(-1, 1, 2)).astype(np.int32)
    cv2.fillConvexPoly(mask, poly, 255)
    return mask


def _bbox_desde_quad(quad, ancho_frame, alto_frame):
    """Calcula la caja delimitadora entera (x, y, w, h) recortada al fotograma."""
    x, y, w, h = cv2.boundingRect(np.asarray(quad, dtype=np.float32).reshape(-1, 1, 2))
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(int(ancho_frame), int(x + w))
    y1 = min(int(alto_frame), int(y + h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def _validar_geometria_klt(quad, quad_ref, ancho_frame, alto_frame):
    """Verifica convexidad, escala relativa, área mínima y exclusión de franja superior."""
    if not np.all(np.isfinite(quad)):
        return False, "quad_no_finito"
    if not cuadrilatero_valido(quad, quad_ref):
        return False, "geometria_invalida"

    bbox = _bbox_desde_quad(quad, ancho_frame, alto_frame)
    if bbox is None:
        return False, "fuera_de_pantalla"

    _, y, w, h = bbox
    top_excl = round(alto_frame * config.EXCLUDE_TOP_FRAC)
    if y < top_excl:
        return False, "franja_superior"

    area_min = (
        config.MIN_LOGO_AREA_PX
        * (ancho_frame / config.REF_WIDTH) ** 2
        * config.TRACKER_MIN_AREA_FACTOR
    )
    if w * h < area_min:
        return False, "area_insuficiente"

    return True, None


class TrackerKLT:
    """Rastreador de contorno basado en esquinas de Harris + Lucas-Kanade bidireccional."""

    def __init__(
        self,
        max_corners=config.KLT_MAX_CORNERS,
        quality_level=config.KLT_HARRIS_QUALITY,
        min_distance=config.KLT_HARRIS_MIN_DIST,
        block_size=config.KLT_HARRIS_BLOCK_SIZE,
        harris_k=config.KLT_HARRIS_K,
        win_size=config.KLT_WIN_SIZE,
        max_level=config.KLT_MAX_LEVEL,
        fb_max_err_px=config.KLT_FB_MAX_ERR_PX,
        min_puntos=config.KLT_MIN_PUNTOS,
        ransac_thresh=config.KLT_RANSAC_THRESH,
        suavizado_alpha=config.KLT_SUAVIZADO_ALPHA,
    ):
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.block_size = block_size
        self.harris_k = harris_k
        self.win_size = tuple(win_size)
        self.max_level = max_level
        self.fb_max_err_px = fb_max_err_px
        self.min_puntos = min_puntos
        self.ransac_thresh = ransac_thresh
        self.suavizado_alpha = float(np.clip(suavizado_alpha, 0.05, 1.0))

        self._lk_params = dict(
            winSize=self.win_size,
            maxLevel=self.max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        self.reiniciar()

    def reiniciar(self):
        """Limpia el estado interno del rastreador KLT."""
        self.activo = False
        self.gray_prev = None
        self.quad_ref = None
        self.quad_actual = None
        self.bbox_actual = None
        self.puntos_ref = None       # (N, 2) float32 en el cuadro de referencia
        self.puntos_actuales = None  # (N, 2) float32 en el cuadro actual
        self.frames_seguidos = 0

    def inicializar(self, frame, cuadrilatero):
        """Extrae esquinas de Harris dentro del cuadrilátero e inicia el seguimiento."""
        self.reiniciar()
        gray = _a_gris(frame)
        alto, ancho = gray.shape[:2]
        quad = np.asarray(cuadrilatero, dtype=np.float32).reshape(4, 2).copy()

        valida, _ = _validar_geometria_klt(quad, quad, ancho, alto)
        if not valida:
            return False

        mask = _mascara_cuadrilatero(alto, ancho, quad)
        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=mask,
            blockSize=self.block_size,
            useHarrisDetector=True,
            k=self.harris_k,
        )
        if corners is None or len(corners) < self.min_puntos:
            return False

        pts = corners.reshape(-1, 2).astype(np.float32)
        self.activo = True
        self.gray_prev = gray
        self.quad_ref = quad
        self.quad_actual = quad.copy()
        self.bbox_actual = _bbox_desde_quad(quad, ancho, alto)
        self.puntos_ref = pts.copy()
        self.puntos_actuales = pts.copy()
        self.frames_seguidos = 0
        return True

    def _estimar_cuadrilatero(self, src_pts, dst_pts):
        """Estima la transformación desde puntos de referencia y proyecta el cuadrilátero."""
        n = len(src_pts)
        if n >= 8:
            H, inl = cv2.findHomography(
                src_pts.reshape(-1, 1, 2),
                dst_pts.reshape(-1, 1, 2),
                cv2.RANSAC,
                self.ransac_thresh,
            )
            if H is not None and inl is not None:
                mask_inl = inl.ravel().astype(bool)
                if int(mask_inl.sum()) >= self.min_puntos:
                    quad_h = cv2.perspectiveTransform(
                        self.quad_ref.reshape(-1, 1, 2), H
                    ).reshape(4, 2).astype(np.float32)
                    if cuadrilatero_valido(quad_h, self.quad_ref):
                        return quad_h, mask_inl

        M, inl = cv2.estimateAffinePartial2D(
            src_pts,
            dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_thresh,
        )
        if M is None or inl is None:
            return None, None
        mask_inl = inl.ravel().astype(bool)
        if int(mask_inl.sum()) < min(4, self.min_puntos):
            return None, None

        quad_a = cv2.transform(self.quad_ref.reshape(-1, 1, 2), M).reshape(4, 2).astype(np.float32)
        if not cuadrilatero_valido(quad_a, self.quad_ref):
            return None, None
        return quad_a, mask_inl

    def actualizar(self, frame):
        """Propaga los puntos de anclaje por flujo óptico piramidal con chequeo bidireccional."""
        if not self.activo or self.gray_prev is None or self.puntos_actuales is None:
            return ResultadoKLT(False, None, None, None, 0, 0, "klt_inactivo")

        gray = _a_gris(frame)
        alto, ancho = gray.shape[:2]
        prev_pts = self.puntos_actuales.reshape(-1, 1, 2)

        next_pts, st_fw, _ = cv2.calcOpticalFlowPyrLK(
            self.gray_prev, gray, prev_pts, None, **self._lk_params
        )
        if next_pts is None or st_fw is None:
            self.activo = False
            return ResultadoKLT(False, None, None, None, 0, 0, "fallo_flujo_optico")

        back_pts, st_bw, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.gray_prev, next_pts, None, **self._lk_params
        )
        if back_pts is None or st_bw is None:
            self.activo = False
            return ResultadoKLT(False, None, None, None, 0, 0, "fallo_flujo_inverso")

        fb_err = np.linalg.norm(
            prev_pts.reshape(-1, 2) - back_pts.reshape(-1, 2), axis=1
        )
        en_pantalla = (
            (next_pts[:, 0, 0] >= 0.0)
            & (next_pts[:, 0, 0] < float(ancho))
            & (next_pts[:, 0, 1] >= 0.0)
            & (next_pts[:, 0, 1] < float(alto))
        )
        validos = (
            (st_fw.ravel() == 1)
            & (st_bw.ravel() == 1)
            & (fb_err <= self.fb_max_err_px)
            & en_pantalla
        )

        n_sobrev = int(validos.sum())
        if n_sobrev < self.min_puntos:
            self.activo = False
            return ResultadoKLT(
                False, None, None, None, n_sobrev, 0, "pocos_puntos_klt"
            )

        src_v = self.puntos_ref[validos]
        dst_v = next_pts.reshape(-1, 2)[validos]

        quad_est, mask_inl = self._estimar_cuadrilatero(src_v, dst_v)
        if quad_est is None or mask_inl is None:
            self.activo = False
            return ResultadoKLT(
                False, None, None, dst_v, n_sobrev, 0, "transformacion_klt_invalida"
            )

        n_inl = int(mask_inl.sum())
        if n_inl < self.min_puntos:
            self.activo = False
            return ResultadoKLT(
                False, None, None, dst_v[mask_inl], n_sobrev, n_inl, "pocos_inliers_klt"
            )

        # Suavizado exponencial temporal (EMA) para eliminar micro-vibración del contorno
        quad_suave = (
            self.suavizado_alpha * quad_est
            + (1.0 - self.suavizado_alpha) * self.quad_actual
        ).astype(np.float32)

        valida, motivo = _validar_geometria_klt(quad_suave, self.quad_ref, ancho, alto)
        if not valida:
            self.activo = False
            return ResultadoKLT(False, None, None, dst_v[mask_inl], n_sobrev, n_inl, motivo)

        self.gray_prev = gray
        self.puntos_ref = src_v[mask_inl]
        self.puntos_actuales = dst_v[mask_inl]
        self.quad_actual = quad_suave
        self.bbox_actual = _bbox_desde_quad(quad_suave, ancho, alto)
        self.frames_seguidos += 1

        return ResultadoKLT(
            ok=True,
            bbox=self.bbox_actual,
            cuadrilatero=self.quad_actual.copy(),
            puntos=self.puntos_actuales.copy(),
            n_puntos=len(self.puntos_actuales),
            inliers=n_inl,
            motivo_perdida=None,
        )


def dibujar_puntos_klt(frame, res_klt, color=(0, 255, 255)):
    """Dibuja los puntos de anclaje Harris/KLT activos sobre el fotograma."""
    if res_klt is None or not res_klt.ok or res_klt.puntos is None:
        return frame
    for x, y in res_klt.puntos:
        cv2.circle(frame, (int(round(x)), int(round(y))), 3, color, -1)
    return frame