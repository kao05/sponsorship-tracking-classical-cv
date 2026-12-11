"""Encapsulamiento unificado de trackers clásicos OpenCV: CSRT, KCF y MOSSE (Etapa 5)."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from sponsortrack import config


@dataclass
class ResultadoTracker:
    ok: bool
    bbox: tuple | None                    # (x, y, w, h) enteros dentro del fotograma
    cuadrilatero: np.ndarray | None       # (4, 2) float32 propagado por escala/traslación
    motivo_perdida: str | None = None


def crear_tracker_opencv(tipo=config.TRACKER_TIPO_DEFAULT):
    """Instancia el tracker clásico solicitado manejando cv2 y cv2.legacy en OpenCV 4.x."""
    nombre = tipo.strip().lower()
    if nombre not in config.TRACKERS_DISPONIBLES:
        raise ValueError(
            f"Tracker no soportado: '{tipo}'. Opciones válidas: {config.TRACKERS_DISPONIBLES}"
        )

    legacy = getattr(cv2, "legacy", None)
    candidatos = {
        "csrt": [
            getattr(cv2, "TrackerCSRT_create", None),
            getattr(legacy, "TrackerCSRT_create", None) if legacy else None,
        ],
        "kcf": [
            getattr(cv2, "TrackerKCF_create", None),
            getattr(legacy, "TrackerKCF_create", None) if legacy else None,
        ],
        "mosse": [
            getattr(legacy, "TrackerMOSSE_create", None) if legacy else None,
            getattr(cv2, "TrackerMOSSE_create", None),
        ],
    }

    for fabrica in candidatos[nombre]:
        if callable(fabrica):
            return fabrica()

    raise RuntimeError(
        f"OpenCV ({cv2.__version__}) no expone el tracker '{nombre}'. "
        "Verifica que esté instalado opencv-contrib-python."
    )


def bbox_a_cuadrilatero(bbox):
    """Convierte una caja (x, y, w, h) en sus 4 esquinas ordenadas (4, 2) float32."""
    x, y, w, h = [float(v) for v in bbox]
    return np.array(
        [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
        dtype=np.float32,
    )


def actualizar_cuadrilatero_bbox(quad_inicial, bbox_inicial, bbox_actual):
    """Proyecta las 4 esquinas iniciales de forma afín según el cambio de (x, y, w, h)."""
    x0, y0, w0, h0 = [float(v) for v in bbox_inicial]
    x1, y1, w1, h1 = [float(v) for v in bbox_actual]
    sx = w1 / max(1.0, w0)
    sy = h1 / max(1.0, h0)
    q = np.asarray(quad_inicial, dtype=np.float32).reshape(4, 2).copy()
    q[:, 0] = x1 + (q[:, 0] - x0) * sx
    q[:, 1] = y1 + (q[:, 1] - y0) * sy
    return q


def _recortar_bbox_a_frame(bbox, ancho_frame, alto_frame):
    """Clampa (x, y, w, h) a los límites enteros del fotograma."""
    if bbox is None or len(bbox) != 4:
        return None
    if any(not math.isfinite(float(v)) for v in bbox):
        return None

    x, y, w, h = [float(v) for v in bbox]
    x0 = max(0, int(round(x)))
    y0 = max(0, int(round(y)))
    x1 = min(int(ancho_frame), int(round(x + w)))
    y1 = min(int(alto_frame), int(round(y + h)))
    w_clamped = x1 - x0
    h_clamped = y1 - y0
    if w_clamped < 2 or h_clamped < 2:
        return None
    return (x0, y0, w_clamped, h_clamped)


def validar_bbox_tracker(bbox, ancho_frame, alto_frame, bbox_inicial=None, bbox_previa=None):
    """Verifica área mínima, exclusión de franja superior y estabilidad geométrica."""
    if bbox is None or len(bbox) != 4:
        return False, "bbox_invalida"
    if any(not math.isfinite(float(v)) for v in bbox):
        return False, "bbox_no_finita"

    x, y, w, h = [float(v) for v in bbox]
    if w < 2.0 or h < 2.0:
        return False, "tamano_colapsado"

    cx = x + w / 2.0
    cy = y + h / 2.0
    if not (0.0 <= cx < float(ancho_frame) and 0.0 <= cy < float(alto_frame)):
        return False, "fuera_de_pantalla"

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

    if bbox_inicial is not None:
        _, _, w0, h0 = [float(v) for v in bbox_inicial]
        if w0 > 0.0 and h0 > 0.0:
            esc_w = w / w0
            esc_h = h / h0
            if (
                esc_w < config.TRACKER_MIN_ESCALA_REL
                or esc_h < config.TRACKER_MIN_ESCALA_REL
                or esc_w > config.TRACKER_MAX_ESCALA_REL
                or esc_h > config.TRACKER_MAX_ESCALA_REL
            ):
                return False, "escala_fuera_de_rango"

    if bbox_previa is not None:
        px, py, pw, ph = [float(v) for v in bbox_previa]
        pcx = px + pw / 2.0
        pcy = py + ph / 2.0
        salto = math.hypot(cx - pcx, cy - pcy)
        limite_salto = config.TRACKER_MAX_SALTO_REL * max(pw, ph, 1.0)
        if salto > limite_salto:
            return False, "salto_abrupto"

    return True, None


class TrackerClasico:
    """Interfaz común para propagar una detección cuadro a cuadro en CPU."""

    def __init__(self, tipo=config.TRACKER_TIPO_DEFAULT):
        self.tipo = tipo.strip().lower()
        if self.tipo not in config.TRACKERS_DISPONIBLES:
            raise ValueError(
                f"Tracker no soportado: '{tipo}'. Opciones válidas: {config.TRACKERS_DISPONIBLES}"
            )
        self._tracker = None
        self.activo = False
        self.bbox_inicial = None
        self.bbox_actual = None
        self.cuadrilatero_inicial = None
        self.cuadrilatero_actual = None
        self.frames_seguidos = 0

    def reiniciar(self):
        """Libera el estado interno del tracker."""
        self._tracker = None
        self.activo = False
        self.bbox_inicial = None
        self.bbox_actual = None
        self.cuadrilatero_inicial = None
        self.cuadrilatero_actual = None
        self.frames_seguidos = 0

    def inicializar(self, frame, bbox, cuadrilatero=None):
        """Inicializa el filtro de correlación sobre el fotograma y caja dados."""
        self.reiniciar()
        alto, ancho = frame.shape[:2]
        bbox_clamped = _recortar_bbox_a_frame(bbox, ancho, alto)
        valida, _ = validar_bbox_tracker(bbox_clamped, ancho, alto)
        if not valida:
            return False

        tracker = crear_tracker_opencv(self.tipo)
        ret = tracker.init(frame, bbox_clamped)
        if ret is False:
            return False

        self._tracker = tracker
        self.activo = True
        self.bbox_inicial = bbox_clamped
        self.bbox_actual = bbox_clamped
        if cuadrilatero is not None:
            self.cuadrilatero_inicial = np.asarray(cuadrilatero, dtype=np.float32).reshape(4, 2).copy()
        else:
            self.cuadrilatero_inicial = bbox_a_cuadrilatero(bbox_clamped)
        self.cuadrilatero_actual = self.cuadrilatero_inicial.copy()
        self.frames_seguidos = 0
        return True

    def actualizar(self, frame):
        """Actualiza la posición del logotipo en el siguiente fotograma."""
        if not self.activo or self._tracker is None:
            return ResultadoTracker(False, None, None, "tracker_inactivo")

        ok, raw_box = self._tracker.update(frame)
        if not ok:
            self.activo = False
            return ResultadoTracker(False, None, None, "fallo_actualizacion_opencv")

        alto, ancho = frame.shape[:2]
        bbox_clamped = _recortar_bbox_a_frame(raw_box, ancho, alto)
        valida, motivo = validar_bbox_tracker(
            bbox_clamped,
            ancho,
            alto,
            bbox_inicial=self.bbox_inicial,
            bbox_previa=self.bbox_actual,
        )
        if not valida:
            self.activo = False
            return ResultadoTracker(False, None, None, motivo)

        self.bbox_actual = bbox_clamped
        self.cuadrilatero_actual = actualizar_cuadrilatero_bbox(
            self.cuadrilatero_inicial, self.bbox_inicial, bbox_clamped
        )
        self.frames_seguidos += 1
        return ResultadoTracker(True, self.bbox_actual, self.cuadrilatero_actual.copy(), None)