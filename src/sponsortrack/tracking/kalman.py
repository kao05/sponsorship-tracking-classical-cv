"""Filtro de Kalman cinemático para bounding boxes y cuadriláteros de patrocinadores (Etapa 6)."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from sponsortrack import config
from sponsortrack.tracking.trackers import (
    _recortar_bbox_a_frame,
    actualizar_cuadrilatero_bbox,
    bbox_a_cuadrilatero,
)


@dataclass
class ResultadoKalman:
    ok: bool
    bbox: tuple | None                    # (x, y, w, h) enteros dentro del fotograma
    cuadrilatero: np.ndarray | None       # (4, 2) float32 suavizado o proyectado
    estado: str                           # "medido", "seguido" o "predicho"
    frames_sin_medicion: int = 0
    velocidad: tuple | None = None        # (vx, vy, vw, vh) en px/frame
    motivo_perdida: str | None = None


def bbox_a_medicion(bbox):
    """Convierte (x, y, w, h) al vector de medición [cx, cy, w, h]^T float32."""
    x, y, w, h = [float(v) for v in bbox]
    w_safe = max(2.0, w)
    h_safe = max(2.0, h)
    cx = x + w_safe / 2.0
    cy = y + h_safe / 2.0
    return np.array([[cx], [cy], [w_safe], [h_safe]], dtype=np.float32)


def estado_a_bbox(vector_estado, ancho_frame=None, alto_frame=None):
    """Convierte el vector de estado [cx, cy, w, h, ...] a (x, y, w, h) enteros."""
    arr = np.asarray(vector_estado, dtype=np.float32).ravel()
    if arr.size < 4 or not np.all(np.isfinite(arr[:4])):
        return None
    cx, cy, w, h = [float(v) for v in arr[:4]]
    w_safe = max(2.0, w)
    h_safe = max(2.0, h)
    x = cx - w_safe / 2.0
    y = cy - h_safe / 2.0

    if ancho_frame is not None and alto_frame is not None:
        return _recortar_bbox_a_frame((x, y, w_safe, h_safe), ancho_frame, alto_frame)
    return (int(round(x)), int(round(y)), int(round(w_safe)), int(round(h_safe)))


class KalmanBBox:
    """Estimador bayesiano lineal (8 estados, 4 mediciones) para suavizado y coasting."""

    def __init__(
        self,
        track_id="track_0",
        marca="",
        q_pos=config.KALMAN_Q_POS,
        q_vel=config.KALMAN_Q_VEL,
        r_pos=config.KALMAN_R_POS,
        max_frames_sin_medicion=config.KALMAN_MAX_FRAMES_SIN_MEDICION,
        min_hits_confirmacion=config.KALMAN_MIN_HITS_CONFIRMACION,
        vel_damping_oclusion=config.KALMAN_VEL_DAMPING_OCLUSION,
    ):
        self.track_id = str(track_id)
        self.marca = str(marca)
        self.q_pos = float(q_pos)
        self.q_vel = float(q_vel)
        self.r_pos = float(r_pos)
        self.max_frames_sin_medicion = int(max_frames_sin_medicion)
        self.min_hits_confirmacion = max(1, int(min_hits_confirmacion))
        self.vel_damping_oclusion = float(np.clip(vel_damping_oclusion, 0.0, 1.0))

        self._kf = None
        self._r_base = np.eye(4, dtype=np.float32) * self.r_pos
        self.activo = False
        self.confirmado = False
        self.edad_frames = 0
        self.hits = 0
        self.hits_consecutivos = 0
        self.frames_sin_medicion = 0
        self.bbox_actual = None
        self.cuadrilatero_actual = None
        self.ultimo_estado_medicion = "predicho"
        self.origen_actual = ""
        self.inliers_actual = 0

    def _construir_filtro(self, z0):
        """Inicializa matrices F, H, Q, R y covarianza a posteriori P0 en float32."""
        kf = cv2.KalmanFilter(8, 4, 0, cv2.CV_32F)

        # Modelo de velocidad constante en centro y escala: x_{t+1} = F x_t
        F = np.eye(8, dtype=np.float32)
        for i in range(4):
            F[i, i + 4] = 1.0
        kf.transitionMatrix = F

        # Observación directa de [cx, cy, w, h]
        H = np.zeros((4, 8), dtype=np.float32)
        for i in range(4):
            H[i, i] = 1.0
        kf.measurementMatrix = H

        # Ruido de proceso Q
        Q = np.zeros((8, 8), dtype=np.float32)
        for i in range(4):
            Q[i, i] = self.q_pos
            Q[i + 4, i + 4] = self.q_vel
        kf.processNoiseCov = Q

        # Ruido de medición base R
        self._r_base = np.eye(4, dtype=np.float32) * self.r_pos
        kf.measurementNoiseCov = self._r_base.copy()

        # Incertidumbre inicial P0 (alta en velocidades no observadas inicialmente)
        P0 = np.eye(8, dtype=np.float32)
        for i in range(4):
            P0[i, i] = max(4.0, self.r_pos)
            P0[i + 4, i + 4] = 25.0
        kf.errorCovPost = P0

        # Estado inicial con velocidad nula
        x0 = np.zeros((8, 1), dtype=np.float32)
        x0[:4, 0] = z0[:4, 0]
        kf.statePost = x0
        kf.statePre = x0.copy()
        return kf

    def inicializar(
        self,
        bbox,
        cuadrilatero=None,
        ancho_frame=None,
        alto_frame=None,
        estado_inicial="medido",
        origen="",
        inliers=0,
        confirmar_inmediato=False,
    ):
        """Arranca el filtro con la primera caja observada de la instancia."""
        if bbox is None or len(bbox) != 4:
            return False
        if any(not math.isfinite(float(v)) for v in bbox):
            return False

        if ancho_frame is not None and alto_frame is not None:
            bbox_init = _recortar_bbox_a_frame(bbox, ancho_frame, alto_frame)
        else:
            x, y, w, h = [float(v) for v in bbox]
            if w < 2.0 or h < 2.0:
                return False
            bbox_init = (int(round(x)), int(round(y)), int(round(w)), int(round(h)))

        if bbox_init is None:
            return False

        z0 = bbox_a_medicion(bbox_init)
        self._kf = self._construir_filtro(z0)
        self.activo = True
        self.edad_frames = 1
        self.hits = 1
        self.hits_consecutivos = 1
        self.frames_sin_medicion = 0
        self.confirmado = bool(confirmar_inmediato or (self.hits >= self.min_hits_confirmacion))
        self.bbox_actual = bbox_init

        if cuadrilatero is not None:
            self.cuadrilatero_actual = (
                np.asarray(cuadrilatero, dtype=np.float32).reshape(4, 2).copy()
            )
        else:
            self.cuadrilatero_actual = bbox_a_cuadrilatero(bbox_init)

        self.ultimo_estado_medicion = estado_inicial
        self.origen_actual = str(origen)
        self.inliers_actual = int(inliers)
        return True

    def velocidad_actual(self):
        """Devuelve (vx, vy, vw, vh) estimadas actualmente."""
        if self._kf is None:
            return (0.0, 0.0, 0.0, 0.0)
        st = self._kf.statePost.ravel()
        return (float(st[4]), float(st[5]), float(st[6]), float(st[7]))

    def predecir(self, ancho_frame=None, alto_frame=None):
        """Avanza un fotograma por cinemática y evalúa el límite sin mediciones."""
        if not self.activo or self._kf is None:
            return ResultadoKalman(
                ok=False,
                bbox=None,
                cuadrilatero=None,
                estado="predicho",
                frames_sin_medicion=self.frames_sin_medicion,
                motivo_perdida="kalman_inactivo",
            )

        # Amortigua suavemente las velocidades si lleva varios cuadros en oclusión
        if self.frames_sin_medicion > 0 and self.vel_damping_oclusion < 1.0:
            self._kf.statePost[4:8, 0] *= self.vel_damping_oclusion

        bbox_prev = self.bbox_actual
        estado_pred = self._kf.predict()
        self.edad_frames += 1
        self.frames_sin_medicion += 1

        if self.frames_sin_medicion > self.max_frames_sin_medicion:
            self.activo = False
            self.hits_consecutivos = 0
            return ResultadoKalman(
                ok=False,
                bbox=None,
                cuadrilatero=None,
                estado="predicho",
                frames_sin_medicion=self.frames_sin_medicion,
                velocidad=self.velocidad_actual(),
                motivo_perdida="max_frames_sin_medicion",
            )

        bbox_pred = estado_a_bbox(estado_pred, ancho_frame=ancho_frame, alto_frame=alto_frame)
        if bbox_pred is None:
            self.activo = False
            return ResultadoKalman(
                ok=False,
                bbox=None,
                cuadrilatero=None,
                estado="predicho",
                frames_sin_medicion=self.frames_sin_medicion,
                velocidad=self.velocidad_actual(),
                motivo_perdida="fuera_de_pantalla",
            )

        if alto_frame is not None:
            top_excl = round(alto_frame * config.EXCLUDE_TOP_FRAC)
            if bbox_pred[1] < top_excl:
                self.activo = False
                return ResultadoKalman(
                    ok=False,
                    bbox=None,
                    cuadrilatero=None,
                    estado="predicho",
                    frames_sin_medicion=self.frames_sin_medicion,
                    velocidad=self.velocidad_actual(),
                    motivo_perdida="franja_superior",
                )

        if self.cuadrilatero_actual is not None and bbox_prev is not None:
            self.cuadrilatero_actual = actualizar_cuadrilatero_bbox(
                self.cuadrilatero_actual, bbox_prev, bbox_pred
            )
        else:
            self.cuadrilatero_actual = bbox_a_cuadrilatero(bbox_pred)

        self.bbox_actual = bbox_pred
        self.ultimo_estado_medicion = "predicho"
        return ResultadoKalman(
            ok=True,
            bbox=self.bbox_actual,
            cuadrilatero=self.cuadrilatero_actual.copy(),
            estado="predicho",
            frames_sin_medicion=self.frames_sin_medicion,
            velocidad=self.velocidad_actual(),
            motivo_perdida=None,
        )

    def actualizar(
        self,
        bbox_medida,
        cuadrilatero=None,
        ancho_frame=None,
        alto_frame=None,
        tipo_medicion="medido",
        factor_ruido=1.0,
        origen="",
        inliers=0,
    ):
        """Corrige la estimación a priori con una nueva caja observada."""
        if not self.activo or self._kf is None:
            return ResultadoKalman(
                ok=False,
                bbox=None,
                cuadrilatero=None,
                estado=tipo_medicion,
                frames_sin_medicion=self.frames_sin_medicion,
                motivo_perdida="kalman_inactivo",
            )

        if bbox_medida is None or len(bbox_medida) != 4:
            return ResultadoKalman(
                ok=False,
                bbox=self.bbox_actual,
                cuadrilatero=self.cuadrilatero_actual,
                estado=self.ultimo_estado_medicion,
                frames_sin_medicion=self.frames_sin_medicion,
                motivo_perdida="medicion_invalida",
            )

        escala_r = max(0.05, float(factor_ruido))
        self._kf.measurementNoiseCov = self._r_base * escala_r

        z = bbox_a_medicion(bbox_medida)
        estado_post = self._kf.correct(z)

        bbox_corr = estado_a_bbox(estado_post, ancho_frame=ancho_frame, alto_frame=alto_frame)
        if bbox_corr is None:
            self.activo = False
            return ResultadoKalman(
                ok=False,
                bbox=None,
                cuadrilatero=None,
                estado=tipo_medicion,
                frames_sin_medicion=self.frames_sin_medicion,
                motivo_perdida="fuera_de_pantalla",
            )

        if cuadrilatero is not None:
            self.cuadrilatero_actual = actualizar_cuadrilatero_bbox(
                cuadrilatero, bbox_medida, bbox_corr
            )
        elif self.cuadrilatero_actual is not None and self.bbox_actual is not None:
            self.cuadrilatero_actual = actualizar_cuadrilatero_bbox(
                self.cuadrilatero_actual, self.bbox_actual, bbox_corr
            )
        else:
            self.cuadrilatero_actual = bbox_a_cuadrilatero(bbox_corr)

        self.bbox_actual = bbox_corr
        self.frames_sin_medicion = 0
        self.hits += 1
        self.hits_consecutivos += 1
        if self.hits >= self.min_hits_confirmacion:
            self.confirmado = True
        self.ultimo_estado_medicion = str(tipo_medicion)
        if origen:
            self.origen_actual = str(origen)
        self.inliers_actual = int(inliers)

        return ResultadoKalman(
            ok=True,
            bbox=self.bbox_actual,
            cuadrilatero=self.cuadrilatero_actual.copy(),
            estado=self.ultimo_estado_medicion,
            frames_sin_medicion=0,
            velocidad=self.velocidad_actual(),
            motivo_perdida=None,
        )