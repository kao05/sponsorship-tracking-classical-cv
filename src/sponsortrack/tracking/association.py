"""Asignación húngara con IoU, compuerta espacial y ciclo de vida de tracks (Etapa 6)."""
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from sponsortrack import config
from sponsortrack.evaluation.metrics import iou_xywh
from sponsortrack.tracking.kalman import KalmanBBox
from sponsortrack.tracking.klt import TrackerKLT
from sponsortrack.tracking.trackers import TrackerClasico, bbox_a_cuadrilatero

COSTO_INVALIDO = 1e6


@dataclass
class MedicionObservada:
    marca: str
    bbox: tuple                           # (x, y, w, h) enteros
    cuadrilatero: np.ndarray | None = None
    tipo: str = "medido"                  # "medido" (detector) o "seguido" (tracker/KLT)
    origen: str = ""
    inliers: int = 0
    track_id_sugerido: str | None = None


@dataclass
class TrackInstancia:
    track_id: str
    marca: str
    kalman: KalmanBBox
    tracker: TrackerClasico | None = None
    klt: TrackerKLT | None = None
    origen_det: str = ""
    inliers_det: int = 0
    frames_en_seguir: int = 0
    estado_vida: str = "tentativo"        # "tentativo", "confirmado" o "perdido"
    ultimo_motivo_perdida: str | None = None
    historial_estados: list = field(default_factory=list)

    @property
    def activo(self):
        return bool(self.kalman.activo)

    @property
    def confirmado(self):
        return bool(self.kalman.confirmado)

    @property
    def bbox(self):
        return self.kalman.bbox_actual

    @property
    def cuadrilatero(self):
        return self.kalman.cuadrilatero_actual

    @property
    def estado_cinematico(self):
        return self.kalman.ultimo_estado_medicion

    def inicializar_visual(self, frame, bbox, cuadrilatero=None):
        """Inicializa o re-ancla tracker clásico y KLT propios de esta instancia."""
        if frame is None:
            return False
        quad = (
            np.asarray(cuadrilatero, dtype=np.float32).reshape(4, 2).copy()
            if cuadrilatero is not None
            else bbox_a_cuadrilatero(bbox)
        )
        ok_vis = False
        if self.tracker is not None:
            ok_vis = self.tracker.inicializar(frame, bbox, quad)
            if not ok_vis:
                self.tracker.reiniciar()
        if self.klt is not None:
            if ok_vis or self.tracker is None:
                ok_klt = self.klt.inicializar(frame, quad)
                if not ok_klt:
                    self.klt.reiniciar()
            else:
                self.klt.reiniciar()
        self.frames_en_seguir = 0
        return ok_vis

    def liberar_visual(self):
        """Detiene y limpia los trackers visuales asociados a la instancia."""
        self.frames_en_seguir = 0
        if self.tracker is not None:
            self.tracker.reiniciar()
        if self.klt is not None:
            self.klt.reiniciar()


def _distancia_relativa_centros(bbox_a, bbox_b):
    """Distancia euclidiana entre centros normalizada por el lado mayor de ambas cajas."""
    ax, ay, aw, ah = [float(v) for v in bbox_a]
    bx, by, bw, bh = [float(v) for v in bbox_b]
    cax, cay = ax + aw / 2.0, ay + ah / 2.0
    cbx, cby = bx + bw / 2.0, by + bh / 2.0
    escala = max(aw, ah, bw, bh, 1.0)
    return math.hypot(cax - cbx, cay - cby) / escala


def construir_matriz_costos(
    tracks,
    observaciones,
    iou_min=config.ASSOC_IOU_MIN,
    max_dist_rel=config.ASSOC_MAX_DIST_REL,
):
    """Construye la matriz de costos (N_tracks x M_obs) usando 1 - IoU y compuerta espacial."""
    n_tracks = len(tracks)
    n_obs = len(observaciones)
    costos = np.full((n_tracks, n_obs), COSTO_INVALIDO, dtype=np.float64)

    for i, trk in enumerate(tracks):
        bbox_t = trk.bbox
        if bbox_t is None:
            continue
        en_coasting = trk.kalman.frames_sin_medicion > 0
        umbral_iou = iou_min * 0.45 if en_coasting else iou_min

        for j, obs in enumerate(observaciones):
            if obs.bbox is None:
                continue
            iou = iou_xywh(bbox_t, obs.bbox)
            dist_rel = _distancia_relativa_centros(bbox_t, obs.bbox)

            if iou >= umbral_iou and dist_rel <= max_dist_rel:
                costo = (1.0 - iou) + 0.15 * dist_rel
                if obs.track_id_sugerido and obs.track_id_sugerido == trk.track_id:
                    costo = max(0.0, costo - 0.10)
                costos[i, j] = costo

    return costos


def resolver_asignacion_hungara(
    tracks,
    observaciones,
    iou_min=config.ASSOC_IOU_MIN,
    max_dist_rel=config.ASSOC_MAX_DIST_REL,
):
    """Resuelve el emparejamiento óptimo bipartito y devuelve (pares, tracks_no_asoc, obs_no_asoc)."""
    n_tracks = len(tracks)
    n_obs = len(observaciones)

    if n_tracks == 0 or n_obs == 0:
        return [], list(range(n_tracks)), list(range(n_obs))

    costos = construir_matriz_costos(
        tracks, observaciones, iou_min=iou_min, max_dist_rel=max_dist_rel
    )
    filas, cols = linear_sum_assignment(costos)

    emparejados = []
    tracks_asoc = set()
    obs_asoc = set()

    for r, c in zip(filas.tolist(), cols.tolist()):
        if costos[r, c] < COSTO_INVALIDO * 0.5:
            emparejados.append((r, c))
            tracks_asoc.add(r)
            obs_asoc.add(c)

    tracks_libres = [i for i in range(n_tracks) if i not in tracks_asoc]
    obs_libres = [j for j in range(n_obs) if j not in obs_asoc]
    return emparejados, tracks_libres, obs_libres


class GestorAsociacion:
    """Administra múltiples instancias activas por marca con Kalman y asignación húngara."""

    def __init__(
        self,
        marcas=config.MARCAS_EVALUADAS,
        iou_min=config.ASSOC_IOU_MIN,
        max_dist_rel=config.ASSOC_MAX_DIST_REL,
        max_frames_sin_medicion=config.KALMAN_MAX_FRAMES_SIN_MEDICION,
        min_hits_confirmacion=config.KALMAN_MIN_HITS_CONFIRMACION,
        tipo_tracker=None,
        usar_klt=config.TRACKING_USAR_KLT,
    ):
        self.marcas = tuple(marcas)
        self.iou_min = float(iou_min)
        self.max_dist_rel = float(max_dist_rel)
        self.max_frames_sin_medicion = int(max_frames_sin_medicion)
        self.min_hits_confirmacion = max(1, int(min_hits_confirmacion))
        self.tipo_tracker = (
            str(tipo_tracker).strip().lower()
            if tipo_tracker not in (None, "", "ninguno", "none")
            else None
        )
        self.usar_klt = bool(usar_klt)

        self._contadores_id = {m: 0 for m in self.marcas}
        self._tracks_activos = {m: [] for m in self.marcas}
        self._tracks_cerrados = []

    def _nuevo_track_id(self, marca):
        self._contadores_id[marca] = self._contadores_id.get(marca, 0) + 1
        return f"{marca}_{self._contadores_id[marca]}"

    def _crear_instancia(self, marca, obs: MedicionObservada, frame=None, ancho_frame=None, alto_frame=None):
        """Crea un nuevo track tentativo (o confirmado si min_hits=1) para una observación libre."""
        track_id = self._nuevo_track_id(marca)
        kf = KalmanBBox(
            track_id=track_id,
            marca=marca,
            max_frames_sin_medicion=self.max_frames_sin_medicion,
            min_hits_confirmacion=self.min_hits_confirmacion,
        )
        ok = kf.inicializar(
            obs.bbox,
            cuadrilatero=obs.cuadrilatero,
            ancho_frame=ancho_frame,
            alto_frame=alto_frame,
            estado_inicial=obs.tipo,
            origen=obs.origen,
            inliers=obs.inliers,
            confirmar_inmediato=(self.min_hits_confirmacion <= 1),
        )
        if not ok:
            return None

        trk_vis = TrackerClasico(self.tipo_tracker) if self.tipo_tracker else None
        klt_vis = TrackerKLT() if (self.tipo_tracker and self.usar_klt) else None
        inst = TrackInstancia(
            track_id=track_id,
            marca=marca,
            kalman=kf,
            tracker=trk_vis,
            klt=klt_vis,
            origen_det=obs.origen,
            inliers_det=obs.inliers,
            estado_vida="confirmado" if kf.confirmado else "tentativo",
        )
        inst.historial_estados.append(obs.tipo)
        if frame is not None and self.tipo_tracker:
            inst.inicializar_visual(frame, kf.bbox_actual, kf.cuadrilatero_actual)
        return inst

    def predecir_marca(self, marca, ancho_frame=None, alto_frame=None):
        """Ejecuta el paso de predicción de Kalman y purga tracks que excedieron el límite."""
        sobrevivientes = []
        for trk in self._tracks_activos.get(marca, []):
            res_pred = trk.kalman.predecir(ancho_frame=ancho_frame, alto_frame=alto_frame)
            if not res_pred.ok:
                trk.estado_vida = "perdido"
                trk.ultimo_motivo_perdida = res_pred.motivo_perdida
                trk.liberar_visual()
                self._tracks_cerrados.append(trk)
            else:
                sobrevivientes.append(trk)
        self._tracks_activos[marca] = sobrevivientes
        return list(sobrevivientes)

    def predecir_todos(self, ancho_frame=None, alto_frame=None):
        """Avanza cinemáticamente todos los tracks activos de todas las marcas."""
        resultado = {}
        for marca in self.marcas:
            resultado[marca] = self.predecir_marca(
                marca, ancho_frame=ancho_frame, alto_frame=alto_frame
            )
        return resultado

    def asociar_y_actualizar_marca(
        self,
        marca,
        observaciones,
        frame=None,
        ancho_frame=None,
        alto_frame=None,
        ya_predicho=True,
    ):
        """Asocia mediciones con tracks de la marca mediante algoritmo húngaro y actualiza Kalman."""
        if not ya_predicho:
            self.predecir_marca(marca, ancho_frame=ancho_frame, alto_frame=alto_frame)

        tracks = self._tracks_activos.get(marca, [])
        obs_lista = list(observaciones) if observaciones else []

        pares, tracks_libres, obs_libres = resolver_asignacion_hungara(
            tracks,
            obs_lista,
            iou_min=self.iou_min,
            max_dist_rel=self.max_dist_rel,
        )

        # 1. Actualizar tracks emparejados
        for idx_t, idx_o in pares:
            trk = tracks[idx_t]
            obs = obs_lista[idx_o]
            factor_r = (
                config.KALMAN_R_FACTOR_TRACKER if obs.tipo == "seguido" else 1.0
            )
            res_upd = trk.kalman.actualizar(
                obs.bbox,
                cuadrilatero=obs.cuadrilatero,
                ancho_frame=ancho_frame,
                alto_frame=alto_frame,
                tipo_medicion=obs.tipo,
                factor_ruido=factor_r,
                origen=obs.origen,
                inliers=obs.inliers,
            )
            if res_upd.ok:
                if trk.kalman.confirmado:
                    trk.estado_vida = "confirmado"
                if obs.origen:
                    trk.origen_det = obs.origen
                if obs.inliers > 0:
                    trk.inliers_det = obs.inliers
                trk.historial_estados.append(obs.tipo)

                if obs.tipo == "medido" and frame is not None and self.tipo_tracker:
                    trk.inicializar_visual(
                        frame, trk.kalman.bbox_actual, trk.kalman.cuadrilatero_actual
                    )

        # 2. Tracks no emparejados: permanecen en estado "predicho" (coasting)
        for idx_t in tracks_libres:
            trk = tracks[idx_t]
            trk.kalman.hits_consecutivos = 0
            trk.historial_estados.append("predicho")

        # 3. Observaciones no emparejadas: inician nuevos tracks tentativos
        nuevos = []
        for idx_o in obs_libres:
            obs = obs_lista[idx_o]
            nuevo_trk = self._crear_instancia(
                marca, obs, frame=frame, ancho_frame=ancho_frame, alto_frame=alto_frame
            )
            if nuevo_trk is not None:
                nuevos.append(nuevo_trk)

        # Conservar solo los tracks que siguen activos tras actualización
        activos_finales = [t for t in tracks if t.activo] + nuevos
        self._tracks_activos[marca] = activos_finales
        return list(activos_finales)

    def obtener_tracks_activos(self, marca=None, solo_confirmados=False):
        """Devuelve la lista de TrackInstancia activos (por marca o global)."""
        if marca is not None:
            lista = self._tracks_activos.get(marca, [])
        else:
            lista = [t for m in self.marcas for t in self._tracks_activos.get(m, [])]

        if solo_confirmados:
            return [t for t in lista if t.confirmado]
        return list(lista)

    def tracks_cerrados(self):
        """Devuelve el historial de tracks que finalizaron su ciclo de vida."""
        return list(self._tracks_cerrados)