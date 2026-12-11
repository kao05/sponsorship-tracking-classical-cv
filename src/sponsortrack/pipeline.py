"""Pipeline principal con Kalman, asociación húngara y telemetría completa (Etapas 3-6)."""
from dataclasses import dataclass
import subprocess
import time

import cv2
import numpy as np

from sponsortrack import config
from sponsortrack.ingestion.video_io import abrir_video, info_video, leer_fotograma, ffmpeg_exe
from sponsortrack.detection.features import crear_detector, preparar_referencia, extraer_frame
from sponsortrack.detection.matcher import emparejar
from sponsortrack.detection.color_prefilter import construir_modelo_color
from sponsortrack.detection.template_matching import (
    preparar_plantilla_canny,
    preprocesar_bordes_frame,
    detectar_mejor_template_marca,
)
from sponsortrack.geometry.homography import Deteccion, estimar_homografia, dibujar_contorno
from sponsortrack.tracking.trackers import TrackerClasico
from sponsortrack.tracking.klt import TrackerKLT, dibujar_puntos_klt
from sponsortrack.tracking.association import (
    GestorAsociacion,
    MedicionObservada,
    TrackInstancia,
)
from sponsortrack.evaluation.metrics import iou_xywh
from sponsortrack.analytics.telemetry import clasificar_superficie, construir_telemetria

COLORES_MARCA = {
    "fcb": (0, 220, 0),
    "spotify": (0, 200, 255),
    "nike": (255, 180, 0),
}


@dataclass
class RecursosDeteccion:
    metodo: str
    detector_base: str
    detector: object
    refs_features: dict           # clave -> (marca, Referencia)
    plantillas_canny: dict        # marca -> list[PlantillaCanny]
    modelos_color: dict           # archivo -> ModeloColor


@dataclass
class EstadoSeguimientoMarca:
    marca: str
    modo: str = "BUSCAR"          # "BUSCAR" o "SEGUIR"
    tracker: TrackerClasico | None = None
    klt: TrackerKLT | None = None
    origen_det: str = ""
    inliers_det: int = 0
    frames_en_seguir: int = 0
    ultimo_motivo_perdida: str | None = None
    inmediato_buscar: bool = False


def cargar_referencias(detector, anchos=(config.SIFT_LOGO_WIDTH,), metodo=None):
    """Precalcula descriptores offline para todas las variantes y escalas."""
    refs = {}
    for marca in config.MARCAS_EVALUADAS:
        cfg = config.BRANDS[marca]
        for archivo in cfg["variantes"]:
            for ancho in anchos:
                clave = f"{archivo[:-4]}@{ancho}"
                refs[clave] = (
                    marca,
                    preparar_referencia(
                        archivo, cfg["fondo_solo_borde"], detector, ancho=ancho, metodo=metodo
                    ),
                )
    return refs


def preparar_recursos_deteccion(
    metodo="hibrido",
    detector_base=config.HIBRIDO_DETECTOR_BASE,
    anchos=(config.SIFT_LOGO_WIDTH,),
    contraste=None,
):
    """Inicializa offline los extractores, plantillas Canny y modelos de color según el método."""
    m = metodo.strip().lower()
    if m not in config.METODOS_DETECCION:
        raise ValueError(
            f"Método no soportado: '{metodo}'. Opciones válidas: {config.METODOS_DETECCION}"
        )

    usa_features = m in config.DETECTORES_DISPONIBLES or m == "hibrido"
    usa_template = m in ("template", "hibrido")

    nombre_feat = m if m in config.DETECTORES_DISPONIBLES else detector_base.strip().lower()
    detector = None
    refs_features = {}
    if usa_features:
        detector = crear_detector(nombre_feat, contraste=contraste)
        refs_features = cargar_referencias(detector, anchos=anchos, metodo=nombre_feat)

    plantillas_canny = {marca: [] for marca in config.MARCAS_EVALUADAS}
    modelos_color = {}
    if usa_template:
        for marca in config.MARCAS_EVALUADAS:
            cfg = config.BRANDS[marca]
            for archivo in cfg["variantes"]:
                plantillas_canny[marca].append(
                    preparar_plantilla_canny(archivo, cfg["fondo_solo_borde"])
                )
                modelos_color[archivo] = construir_modelo_color(
                    archivo, cfg["fondo_solo_borde"], espacio=config.COLOR_ESPACIO
                )

    return RecursosDeteccion(
        metodo=m,
        detector_base=nombre_feat,
        detector=detector,
        refs_features=refs_features,
        plantillas_canny=plantillas_canny,
        modelos_color=modelos_color,
    )


def _bbox_valida(bbox, alto_frame, ancho_frame):
    """Verifica área mínima escalada y exclusión de franja superior de transmisión."""
    _, y, w, h = bbox
    area_min = config.MIN_LOGO_AREA_PX * (ancho_frame / config.REF_WIDTH) ** 2
    top_excl = round(alto_frame * config.EXCLUDE_TOP_FRAC)
    return (w * h >= area_min) and (y >= top_excl)


def _filtrar_keypoints_fuera_de_cajas(kps, desc, cajas_excluidas):
    """Excluye puntos clave que caen dentro de cajas ya detectadas para buscar otra instancia."""
    if not cajas_excluidas or desc is None or len(kps) == 0:
        return kps, desc

    kps_filtrados = []
    indices_validos = []
    for idx, kp in enumerate(kps):
        px, py = kp.pt
        dentro = False
        for bx, by, bw, bh in cajas_excluidas:
            if (bx - 4) <= px <= (bx + bw + 4) and (by - 4) <= py <= (by + bh + 4):
                dentro = True
                break
        if not dentro:
            kps_filtrados.append(kp)
            indices_validos.append(idx)

    if not indices_validos:
        return [], None
    return kps_filtrados, desc[indices_validos]


def _nms_detecciones_marca(candidatos, max_por_marca=3, iou_thresh=config.TM_NMS_IOU):
    """Aplica supresión de no máximos por IoU conservando instancias distintas de la misma marca."""
    if not candidatos:
        return []
    ordenados = sorted(candidatos, key=lambda item: item[1].inliers, reverse=True)
    seleccionados = []
    for clave, det, metodo in ordenados:
        if any(iou_xywh(det.bbox, sel[1].bbox) >= iou_thresh for sel in seleccionados):
            continue
        seleccionados.append((clave, det, metodo))
        if len(seleccionados) >= max_por_marca:
            break
    return seleccionados


def _detectar_por_features_multiples(
    frame,
    recursos: RecursosDeteccion,
    solo_con_keypoints=False,
    marcas_set=None,
    max_por_marca=3,
):
    """Ejecuta detección por puntos clave locales + Lowe + RANSAC permitiendo múltiples instancias."""
    alto, ancho = frame.shape[:2]
    kps, desc = extraer_frame(frame, recursos.detector)
    candidatos_por_marca = {}

    for clave, (marca, ref) in recursos.refs_features.items():
        if marcas_set is not None and marca not in marcas_set:
            continue
        if solo_con_keypoints and len(ref.kps) < config.FALLBACK_MIN_KEYPOINTS_REF:
            continue

        cajas_encontradas = [
            item[1].bbox for item in candidatos_por_marca.get(marca, [])
        ]
        for _ in range(max_por_marca):
            kps_disp, desc_disp = _filtrar_keypoints_fuera_de_cajas(kps, desc, cajas_encontradas)
            if desc_disp is None or len(kps_disp) < config.MIN_GOOD_MATCHES:
                break
            buenos = emparejar(ref.desc, desc_disp, metodo=ref.metodo)
            det = estimar_homografia(
                ref.kps, kps_disp, buenos, ref.esquinas, min_inliers=config.FALLBACK_MIN_INLIERS
            )
            if det is None or not _bbox_valida(det.bbox, alto, ancho):
                break
            candidatos_por_marca.setdefault(marca, []).append((clave, det, ref.metodo))
            cajas_encontradas.append(det.bbox)

    mejores = {}
    for marca, lista in candidatos_por_marca.items():
        filtrados = _nms_detecciones_marca(lista, max_por_marca=max_por_marca)
        if filtrados:
            mejores[marca] = filtrados
    return mejores


def detectar_multiples_en_fotograma(
    frame, refs_o_recursos, detector=None, marcas_objetivo=None, max_por_marca=3
):
    """Devuelve múltiples detecciones válidas por marca: {marca: list[(clave, Deteccion)]}."""
    alto, ancho = frame.shape[:2]
    marcas = tuple(marcas_objetivo) if marcas_objetivo is not None else config.MARCAS_EVALUADAS
    if not marcas:
        return {}
    marcas_set = set(marcas)

    if not isinstance(refs_o_recursos, RecursosDeteccion):
        recursos_tmp = RecursosDeteccion(
            metodo="sift",
            detector_base="sift",
            detector=detector,
            refs_features=refs_o_recursos,
            plantillas_canny={},
            modelos_color={},
        )
        res = _detectar_por_features_multiples(
            frame,
            recursos_tmp,
            solo_con_keypoints=False,
            marcas_set=marcas_set,
            max_por_marca=max_por_marca,
        )
        return {m: [(clave, det) for clave, det, _ in lista] for m, lista in res.items()}

    recursos = refs_o_recursos
    if recursos.metodo in config.DETECTORES_DISPONIBLES:
        res = _detectar_por_features_multiples(
            frame,
            recursos,
            solo_con_keypoints=False,
            marcas_set=marcas_set,
            max_por_marca=max_por_marca,
        )
        return {m: [(clave, det) for clave, det, _ in lista] for m, lista in res.items()}

    if recursos.metodo == "template":
        cache = preprocesar_bordes_frame(frame)
        mejores = {}
        for marca in marcas:
            umbral = config.TM_UMBRALES_MARCA.get(marca, config.TM_UMBRAL_SCORE)
            cand = detectar_mejor_template_marca(
                frame,
                recursos.plantillas_canny[marca],
                edges_frame_cache=cache,
                umbral_score=umbral,
                modelos_color_por_variante=recursos.modelos_color,
            )
            if cand is not None and _bbox_valida(cand.bbox, alto, ancho):
                mejores[marca] = [(f"{cand.variante[:-4]}@canny", cand.deteccion)]
        return mejores

    # Modo híbrido: 1) puntos clave multi-instancia; 2) respaldo Canny si falla
    res_feat = _detectar_por_features_multiples(
        frame,
        recursos,
        solo_con_keypoints=True,
        marcas_set=marcas_set,
        max_por_marca=max_por_marca,
    )
    mejores = {m: [(clave, det) for clave, det, _ in lista] for m, lista in res_feat.items()}

    marcas_sin_det = [m for m in marcas if m not in mejores]
    if marcas_sin_det:
        cache = preprocesar_bordes_frame(frame)
        for marca in marcas_sin_det:
            umbral = config.TM_UMBRALES_MARCA.get(marca, config.TM_UMBRAL_SCORE)
            cand = detectar_mejor_template_marca(
                frame,
                recursos.plantillas_canny[marca],
                edges_frame_cache=cache,
                umbral_score=umbral,
                modelos_color_por_variante=recursos.modelos_color,
            )
            if cand is not None and _bbox_valida(cand.bbox, alto, ancho):
                mejores[marca] = [(f"{cand.variante[:-4]}@canny", cand.deteccion)]

    return mejores


def detectar_en_fotograma(frame, refs_o_recursos, detector=None, marcas_objetivo=None):
    """Devuelve la mejor detección válida por marca: {marca: (clave, Deteccion)}."""
    multi = detectar_multiples_en_fotograma(
        frame,
        refs_o_recursos,
        detector=detector,
        marcas_objetivo=marcas_objetivo,
        max_por_marca=1,
    )
    return {marca: lista[0] for marca, lista in multi.items() if lista}


def _iniciar_seguimiento_marca(estado: EstadoSeguimientoMarca, frame, clave, det: Deteccion):
    """Transiciona la marca de BUSCAR a SEGUIR inicializando tracker clásico y KLT."""
    if estado.tracker is None:
        return False
    ok_trk = estado.tracker.inicializar(frame, det.bbox, det.cuadrilatero)
    if not ok_trk:
        estado.modo = "BUSCAR"
        return False

    if estado.klt is not None:
        estado.klt.inicializar(frame, det.cuadrilatero)

    estado.modo = "SEGUIR"
    estado.origen_det = clave
    estado.inliers_det = det.inliers
    estado.frames_en_seguir = 0
    estado.ultimo_motivo_perdida = None
    estado.inmediato_buscar = False
    return True


def _resetear_a_buscar(estado: EstadoSeguimientoMarca, motivo, inmediato=True):
    """Pasa la marca de SEGUIR a BUSCAR liberando tracker y puntos KLT."""
    estado.modo = "BUSCAR"
    estado.frames_en_seguir = 0
    estado.ultimo_motivo_perdida = motivo
    estado.inmediato_buscar = inmediato
    if estado.tracker is not None:
        estado.tracker.reiniciar()
    if estado.klt is not None:
        estado.klt.reiniciar()


def _paso_seguir_marca(estado: EstadoSeguimientoMarca, frame):
    """Propaga un fotograma en modo SEGUIR evaluando criterios explícitos de pérdida."""
    if estado.tracker is None or not estado.tracker.activo:
        _resetear_a_buscar(estado, "tracker_inactivo", inmediato=True)
        return None, None, None

    res_trk = estado.tracker.actualizar(frame)
    if not res_trk.ok or res_trk.bbox is None:
        _resetear_a_buscar(estado, res_trk.motivo_perdida or "fallo_tracker", inmediato=True)
        return None, None, None

    res_klt = None
    if estado.klt is not None and estado.klt.activo:
        res_klt = estado.klt.actualizar(frame)
        if not res_klt.ok or res_klt.cuadrilatero is None or res_klt.bbox is None:
            _resetear_a_buscar(estado, res_klt.motivo_perdida or "fallo_klt", inmediato=True)
            return None, None, None

        solape = iou_xywh(res_trk.bbox, res_klt.bbox)
        if solape < config.TRACKING_MIN_IOU_CONSISTENCIA:
            _resetear_a_buscar(estado, "desacuerdo_tracker_klt", inmediato=True)
            return None, None, None

        quad_final = res_klt.cuadrilatero
        bbox_final = res_klt.bbox
        inliers_final = res_klt.inliers
        origen = f"{estado.origen_det}+trk:{estado.tracker.tipo}+klt"
    else:
        quad_final = res_trk.cuadrilatero
        bbox_final = res_trk.bbox
        inliers_final = 0
        origen = f"{estado.origen_det}+trk:{estado.tracker.tipo}"

    estado.frames_en_seguir += 1
    det_seg = Deteccion(
        H=np.eye(3, dtype=np.float32),
        cuadrilatero=quad_final,
        bbox=bbox_final,
        inliers=inliers_final,
        n_buenos=0,
    )
    return det_seg, origen, res_klt


def _propagar_instancia_visual(inst: TrackInstancia, frame, tracker_norm):
    """Propaga un fotograma del tracker clásico y KLT pertenecientes a una instancia."""
    if inst.tracker is None or not inst.tracker.activo:
        inst.liberar_visual()
        return None, None

    res_trk = inst.tracker.actualizar(frame)
    if not res_trk.ok or res_trk.bbox is None:
        inst.liberar_visual()
        return None, None

    res_klt = None
    if inst.klt is not None and inst.klt.activo:
        res_klt = inst.klt.actualizar(frame)
        if not res_klt.ok or res_klt.cuadrilatero is None or res_klt.bbox is None:
            inst.liberar_visual()
            return None, None

        solape = iou_xywh(res_trk.bbox, res_klt.bbox)
        if solape < config.TRACKING_MIN_IOU_CONSISTENCIA:
            inst.liberar_visual()
            return None, None

        bbox_final = res_klt.bbox
        quad_final = res_klt.cuadrilatero
        inliers_final = res_klt.inliers
        origen = f"{inst.origen_det}+trk:{tracker_norm}+klt"
    else:
        bbox_final = res_trk.bbox
        quad_final = res_trk.cuadrilatero
        inliers_final = 0
        origen = f"{inst.origen_det}+trk:{tracker_norm}"

    inst.frames_en_seguir += 1
    obs = MedicionObservada(
        marca=inst.marca,
        bbox=bbox_final,
        cuadrilatero=quad_final,
        tipo="seguido",
        origen=origen,
        inliers=inliers_final,
        track_id_sugerido=inst.track_id,
    )
    return obs, res_klt


def _crear_registro_telemetria(
    frame_id, fps, track_id, marca, bbox, ancho_frame, alto_frame, inliers, estado, origen
):
    """Construye el diccionario estándar de telemetría para un fotograma."""
    x, y, w, h = [int(v) for v in bbox]
    area_px = max(0, w) * max(0, h)
    area_pantalla = max(1.0, float(ancho_frame) * float(alto_frame))
    return {
        "frame_id": int(frame_id),
        "timestamp": round(float(frame_id) / float(fps), 3),
        "track_id": str(track_id),
        "sponsor": str(marca),
        "superficie": clasificar_superficie((x, y, w, h), ancho_frame=ancho_frame, alto_frame=alto_frame),
        "bbox": f"{x},{y},{w},{h}",
        "area_px": int(area_px),
        "area_pct": round(100.0 * float(area_px) / area_pantalla, 4),
        "inliers": int(inliers),
        "estado": str(estado),
        "origen": str(origen),
    }


def _dibujar_contorno_predicho(frame, det: Deteccion, color, etiqueta):
    """Dibuja un contorno discontinuo atenuado para tracks en estado 'predicho' (coasting)."""
    quad = det.cuadrilatero.astype(np.int32).reshape(4, 2)
    color_pred = tuple(max(40, int(c * 0.72)) for c in color)
    for i in range(4):
        p0 = quad[i].astype(np.float32)
        p1 = quad[(i + 1) % 4].astype(np.float32)
        dist = float(np.linalg.norm(p1 - p0))
        pasos = max(1, int(dist // 10))
        for s in range(0, pasos, 2):
            a = tuple(np.round(p0 + (p1 - p0) * (s / pasos)).astype(int))
            b = tuple(np.round(p0 + (p1 - p0) * (min(pasos, s + 1) / pasos)).astype(int))
            cv2.line(frame, a, b, color_pred, 2)
    x, y = int(quad[0][0]), int(quad[0][1])
    cv2.putText(
        frame, etiqueta, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color_pred, 2
    )


def _dibujar_hud(
    frame, frame_idx, n_frames, fps, contadores_s, gt_activo_frames, det_activo_frames, estado_texto=None
):
    """Dibuja contador de exposición en pantalla, estado del pipeline y línea de tiempo."""
    h, w = frame.shape[:2]
    y0 = config.EXCLUDE_TOP_PX + 15
    alto_panel = 28 + 26 * len(contadores_s) + (26 if estado_texto else 0)
    cv2.rectangle(frame, (15, y0), (390, y0 + alto_panel), (20, 20, 20), -1)
    cv2.putText(frame, f"t = {frame_idx / fps:6.1f} s", (25, y0 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
    for i, (marca, segs) in enumerate(contadores_s.items(), 1):
        color = COLORES_MARCA.get(marca, (0, 255, 0))
        cv2.putText(frame, f"{marca.upper():8s}: {segs:5.1f} s", (25, y0 + 22 + 26 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    if estado_texto:
        y_est = y0 + 22 + 26 * (len(contadores_s) + 1)
        cv2.putText(frame, estado_texto, (25, y_est),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 220, 255), 1)

    bar_x0, bar_x1 = 40, w - 40
    bar_w = bar_x1 - bar_x0
    cv2.rectangle(frame, (bar_x0, h - 34), (bar_x1, h - 14), (40, 40, 40), -1)
    if n_frames > 0:
        for f in gt_activo_frames:
            px = bar_x0 + int(bar_w * f / n_frames)
            cv2.line(frame, (px, h - 33), (px, h - 25), (255, 200, 0), 1)
        for f in det_activo_frames:
            px = bar_x0 + int(bar_w * f / n_frames)
            cv2.line(frame, (px, h - 23), (px, h - 15), (0, 255, 0), 1)
        cur_x = bar_x0 + int(bar_w * frame_idx / n_frames)
        cv2.line(frame, (cur_x, h - 36), (cur_x, h - 12), (255, 255, 255), 2)


def ejecutar_pipeline_base(
    ruta_video,
    gt=None,
    cada=5,
    anchos=(config.SIFT_LOGO_WIDTH,),
    contraste=None,
    ruta_video_salida=None,
    max_frames=None,
    metodo="hibrido",
    detector_base=config.HIBRIDO_DETECTOR_BASE,
    tipo_tracker=config.TRACKER_TIPO_DEFAULT,
    redetect_cada=config.TRACKING_REDETECT_INTERVAL,
    usar_kalman=True,
    max_frames_sin_medicion=config.KALMAN_MAX_FRAMES_SIN_MEDICION,
    min_hits_confirmacion=config.KALMAN_MIN_HITS_CONFIRMACION,
    iou_asoc=config.ASSOC_IOU_MIN,
):
    """Ejecuta detección + seguimiento + Kalman/asociación húngara y devuelve (df, stats)."""
    info = info_video(ruta_video)
    fps = info.get("fps", config.TARGET_FPS)
    ancho = int(info.get("ancho", config.REF_WIDTH))
    alto = int(info.get("alto", config.REF_HEIGHT))
    n_total = min(info["n_frames"], max_frames) if max_frames else info["n_frames"]

    tracker_norm = None
    if tipo_tracker is not None and str(tipo_tracker).strip().lower() not in ("", "ninguno", "none"):
        tracker_norm = str(tipo_tracker).strip().lower()
        if tracker_norm not in config.TRACKERS_DISPONIBLES:
            raise ValueError(
                f"Tracker no soportado: '{tipo_tracker}'. Opciones: {config.TRACKERS_DISPONIBLES} o 'ninguno'"
            )

    recursos = preparar_recursos_deteccion(
        metodo=metodo,
        detector_base=detector_base,
        anchos=anchos,
        contraste=contraste,
    )
    cap = abrir_video(ruta_video)

    writer = None
    ruta_tmp = None
    if ruta_video_salida is not None:
        ruta_video_salida.parent.mkdir(parents=True, exist_ok=True)
        ruta_tmp = ruta_video_salida.with_name(f"{ruta_video_salida.stem}_raw.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(ruta_tmp), fourcc, fps, (ancho, alto))

    gt_activo = set()
    if gt is not None:
        for _, r in gt.validos.iterrows():
            gt_activo.update(range(int(r.inicio_f), min(n_total, int(r.fin_f))))

    # Estructuras para Etapa 5 (sin Kalman) o Etapa 6 (Kalman + asociación húngara)
    estados_etapa5 = {}
    gestor_etapa6 = None
    buffer_tentativos = {}

    if usar_kalman:
        # Si no hay tracker visual y se muestrea cada N cuadros, confirmar al primer hit para no descartar
        hits_req = min_hits_confirmacion if tracker_norm is not None else 1
        gestor_etapa6 = GestorAsociacion(
            marcas=config.MARCAS_EVALUADAS,
            iou_min=iou_asoc,
            max_dist_rel=config.ASSOC_MAX_DIST_REL,
            max_frames_sin_medicion=max_frames_sin_medicion,
            min_hits_confirmacion=hits_req,
            tipo_tracker=tracker_norm,
            usar_klt=config.TRACKING_USAR_KLT,
        )
    elif tracker_norm is not None:
        for marca in config.MARCAS_EVALUADAS:
            estados_etapa5[marca] = EstadoSeguimientoMarca(
                marca=marca,
                modo="BUSCAR",
                tracker=TrackerClasico(tracker_norm),
                klt=TrackerKLT() if config.TRACKING_USAR_KLT else None,
            )

    registros = []
    ultimas_dets = {}
    contadores_frames = {m: 0 for m in config.MARCAS_EVALUADAS}
    det_activo = set()
    frames_medidos = 0
    frames_seguidos = 0
    frames_predichos = 0
    frames_reales = 0
    t0 = time.perf_counter()

    try:
        for idx in range(n_total):
            frame = leer_fotograma(cap, idx)
            if frame is None:
                break
            frames_reales += 1

            if usar_kalman and gestor_etapa6 is not None:
                # 1. Predicción cinemática de Kalman en todos los tracks activos
                gestor_etapa6.predecir_todos(ancho_frame=ancho, alto_frame=alto)

                obs_por_marca = {m: [] for m in config.MARCAS_EVALUADAS}
                klt_vis_por_track = {}
                marcas_a_buscar = set()

                # 2. Propagación visual por instancia activa o solicitud de redetección
                for marca in config.MARCAS_EVALUADAS:
                    activos_m = gestor_etapa6.obtener_tracks_activos(marca, solo_confirmados=False)
                    if not activos_m:
                        if idx % cada == 0:
                            marcas_a_buscar.add(marca)
                        continue

                    necesita_redet = False
                    for trk in activos_m:
                        if tracker_norm is None:
                            if idx % cada == 0:
                                necesita_redet = True
                            continue

                        if redetect_cada and trk.frames_en_seguir >= redetect_cada:
                            necesita_redet = True

                        obs_vis, res_klt = _propagar_instancia_visual(trk, frame, tracker_norm)
                        if obs_vis is not None:
                            obs_por_marca[marca].append(obs_vis)
                            if res_klt is not None:
                                klt_vis_por_track[trk.track_id] = res_klt
                        else:
                            # Fallo del tracker visual (p. ej. oclusión): intentar redetectar
                            necesita_redet = True

                    if necesita_redet:
                        marcas_a_buscar.add(marca)

                # 3. Detección bajo demanda / periódica (soporta múltiples instancias por marca)
                if marcas_a_buscar:
                    dets_nuevas = detectar_multiples_en_fotograma(
                        frame, recursos, marcas_objetivo=sorted(marcas_a_buscar)
                    )
                    for marca, lista_dets in dets_nuevas.items():
                        obs_det_list = [
                            MedicionObservada(
                                marca=marca,
                                bbox=det.bbox,
                                cuadrilatero=det.cuadrilatero,
                                tipo="medido",
                                origen=clave,
                                inliers=det.inliers,
                            )
                            for clave, det in lista_dets
                        ]
                        # Si el detector midió un objeto, reemplaza la observación "seguido" solapada
                        filtradas = [
                            o
                            for o in obs_por_marca[marca]
                            if all(iou_xywh(o.bbox, od.bbox) < iou_asoc for od in obs_det_list)
                        ]
                        filtradas.extend(obs_det_list)
                        obs_por_marca[marca] = filtradas

                # 4. Asociación húngara + actualización de Kalman por marca
                dets_vis_etapa6 = []
                marcas_activas_frame = set()
                for marca in config.MARCAS_EVALUADAS:
                    tracks_actualizados = gestor_etapa6.asociar_y_actualizar_marca(
                        marca,
                        obs_por_marca[marca],
                        frame=frame,
                        ancho_frame=ancho,
                        alto_frame=alto,
                        ya_predicho=True,
                    )
                    for trk in tracks_actualizados:
                        if trk.bbox is None:
                            continue
                        reg_actual = _crear_registro_telemetria(
                            frame_id=idx,
                            fps=fps,
                            track_id=trk.track_id,
                            marca=marca,
                            bbox=trk.bbox,
                            ancho_frame=ancho,
                            alto_frame=alto,
                            inliers=trk.inliers_det,
                            estado=trk.estado_cinematico,
                            origen=trk.origen_det,
                        )
                        if not trk.confirmado:
                            buffer_tentativos.setdefault(trk.track_id, []).append(reg_actual)
                            continue

                        # Si acaba de confirmarse, volcar sus cuadros tentativos previos sin perder inicio
                        if trk.track_id in buffer_tentativos:
                            for reg_prev in buffer_tentativos.pop(trk.track_id):
                                registros.append(reg_prev)
                                det_activo.add(reg_prev["frame_id"])
                                est_p = reg_prev["estado"]
                                if est_p == "medido":
                                    frames_medidos += 1
                                elif est_p == "seguido":
                                    frames_seguidos += 1
                                else:
                                    frames_predichos += 1

                        registros.append(reg_actual)
                        marcas_activas_frame.add(marca)
                        det_activo.add(idx)

                        est_c = trk.estado_cinematico
                        if est_c == "medido":
                            frames_medidos += 1
                        elif est_c == "seguido":
                            frames_seguidos += 1
                        else:
                            frames_predichos += 1

                        det_draw = Deteccion(
                            H=np.eye(3, dtype=np.float32),
                            cuadrilatero=trk.cuadrilatero,
                            bbox=trk.bbox,
                            inliers=trk.inliers_det,
                            n_buenos=0,
                        )
                        dets_vis_etapa6.append(
                            (
                                marca,
                                trk.track_id,
                                est_c,
                                det_draw,
                                klt_vis_por_track.get(trk.track_id) if est_c != "predicho" else None,
                            )
                        )

                for m_act in marcas_activas_frame:
                    contadores_frames[m_act] += 1

                # Limpiar buffers de tracks tentativos que expiraron sin confirmarse
                ids_activos_set = {
                    t.track_id for t in gestor_etapa6.obtener_tracks_activos(solo_confirmados=False)
                }
                for tid_obsoleto in [tid for tid in buffer_tentativos if tid not in ids_activos_set]:
                    buffer_tentativos.pop(tid_obsoleto, None)

                n_conf = len(dets_vis_etapa6)
                n_pred_act = sum(1 for _, _, est_v, _, _ in dets_vis_etapa6 if est_v == "predicho")
                trk_label = tracker_norm.upper() if tracker_norm else "DET"
                estado_hud = (
                    f"Kalman+Hungaro ({trk_label}): {n_conf} trk ({n_pred_act} pred)"
                    if n_conf > 0
                    else f"Kalman+BUSCAR ({recursos.metodo})"
                )

                if writer is not None:
                    vis = frame.copy()
                    for marca, tid, est_c, det_draw, res_klt in dets_vis_etapa6:
                        color = COLORES_MARCA.get(marca, (0, 255, 0))
                        tag_est = {"medido": "M", "seguido": "S", "predicho": "P"}.get(est_c, "M")
                        if est_c == "predicho":
                            _dibujar_contorno_predicho(vis, det_draw, color, f"{tid} [{tag_est}]")
                        else:
                            dibujar_contorno(vis, det_draw, color=color, etiqueta=f"{tid} [{tag_est}]")
                            if res_klt is not None:
                                dibujar_puntos_klt(vis, res_klt)
                    contadores_s = {m: c / fps for m, c in contadores_frames.items()}
                    _dibujar_hud(
                        vis, idx, n_total, fps, contadores_s, gt_activo, det_activo, estado_texto=estado_hud
                    )
                    writer.write(vis)

            elif tracker_norm is None:
                # Modo Etapa 4 sin seguimiento ni Kalman: ejecuta detector cada N cuadros
                if idx % cada == 0:
                    ultimas_dets = detectar_en_fotograma(frame, recursos)
                    for marca, (clave, det) in ultimas_dets.items():
                        registros.append(
                            _crear_registro_telemetria(
                                frame_id=idx,
                                fps=fps,
                                track_id=f"{marca}_1",
                                marca=marca,
                                bbox=det.bbox,
                                ancho_frame=ancho,
                                alto_frame=alto,
                                inliers=det.inliers,
                                estado="medido",
                                origen=clave,
                            )
                        )
                        contadores_frames[marca] += cada
                        det_activo.add(idx)
                        frames_medidos += 1
                dets_vis = {m: (det, None) for m, (_, det) in ultimas_dets.items()}
                estado_hud = f"Modo: BUSCAR solo ({recursos.metodo})"

                if writer is not None:
                    vis = frame.copy()
                    for marca, (det, _) in dets_vis.items():
                        dibujar_contorno(
                            vis, det, color=COLORES_MARCA.get(marca, (0, 255, 0)), etiqueta=marca.upper()
                        )
                    contadores_s = {m: c / fps for m, c in contadores_frames.items()}
                    _dibujar_hud(
                        vis, idx, n_total, fps, contadores_s, gt_activo, det_activo, estado_texto=estado_hud
                    )
                    writer.write(vis)
            else:
                # Modo Etapa 5 sin Kalman: máquina de estados buscar <-> seguir por marca
                dets_vis = {}
                marcas_a_buscar = []

                for marca in config.MARCAS_EVALUADAS:
                    est = estados_etapa5[marca]
                    if est.modo == "SEGUIR":
                        if redetect_cada and est.frames_en_seguir >= redetect_cada:
                            marcas_a_buscar.append(marca)
                        else:
                            det_seg, origen_seg, res_klt = _paso_seguir_marca(est, frame)
                            if det_seg is not None:
                                registros.append(
                                    _crear_registro_telemetria(
                                        frame_id=idx,
                                        fps=fps,
                                        track_id=f"{marca}_1",
                                        marca=marca,
                                        bbox=det_seg.bbox,
                                        ancho_frame=ancho,
                                        alto_frame=alto,
                                        inliers=det_seg.inliers,
                                        estado="seguido",
                                        origen=origen_seg,
                                    )
                                )
                                contadores_frames[marca] += 1
                                det_activo.add(idx)
                                frames_seguidos += 1
                                dets_vis[marca] = (det_seg, res_klt)
                            else:
                                marcas_a_buscar.append(marca)
                    else:
                        if idx % cada == 0 or est.inmediato_buscar:
                            est.inmediato_buscar = False
                            marcas_a_buscar.append(marca)

                if marcas_a_buscar:
                    dets_nuevas = detectar_en_fotograma(
                        frame, recursos, marcas_objetivo=marcas_a_buscar
                    )
                    for marca in marcas_a_buscar:
                        est = estados_etapa5[marca]
                        if marca in dets_nuevas:
                            clave, det = dets_nuevas[marca]
                            registros.append(
                                _crear_registro_telemetria(
                                    frame_id=idx,
                                    fps=fps,
                                    track_id=f"{marca}_1",
                                    marca=marca,
                                    bbox=det.bbox,
                                    ancho_frame=ancho,
                                    alto_frame=alto,
                                    inliers=det.inliers,
                                    estado="medido",
                                    origen=clave,
                                )
                            )
                            contadores_frames[marca] += 1
                            det_activo.add(idx)
                            frames_medidos += 1
                            _iniciar_seguimiento_marca(est, frame, clave, det)
                            dets_vis[marca] = (det, None)
                        else:
                            _resetear_a_buscar(est, "sin_deteccion", inmediato=False)

                n_siguiendo = sum(1 for e in estados_etapa5.values() if e.modo == "SEGUIR")
                estado_hud = (
                    f"Seguir ({tracker_norm.upper()}+KLT): {n_siguiendo}/{len(estados_etapa5)}"
                    if n_siguiendo > 0
                    else f"Modo: BUSCAR ({recursos.metodo})"
                )

                if writer is not None:
                    vis = frame.copy()
                    for marca, (det, res_klt) in dets_vis.items():
                        dibujar_contorno(
                            vis, det, color=COLORES_MARCA.get(marca, (0, 255, 0)), etiqueta=marca.upper()
                        )
                        if res_klt is not None:
                            dibujar_puntos_klt(vis, res_klt)
                    contadores_s = {m: c / fps for m, c in contadores_frames.items()}
                    _dibujar_hud(
                        vis, idx, n_total, fps, contadores_s, gt_activo, det_activo, estado_texto=estado_hud
                    )
                    writer.write(vis)

            if (idx + 1) % 500 == 0 or idx + 1 == n_total:
                dt = time.perf_counter() - t0
                print(f"  Procesados {idx + 1}/{n_total} fotogramas ({(idx + 1) / dt:.1f} fps efectivos)")
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if ruta_video_salida is not None and ruta_tmp is not None and ruta_tmp.exists():
        subprocess.run(
            [
                ffmpeg_exe(), "-y", "-i", str(ruta_tmp),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(ruta_video_salida),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ruta_tmp.unlink(missing_ok=True)

    dt_total = max(1e-6, time.perf_counter() - t0)
    df = construir_telemetria(registros, ancho_frame=ancho, alto_frame=alto)
    stats = {
        "metodo": recursos.metodo,
        "tracker": tracker_norm or "ninguno",
        "kalman": bool(usar_kalman),
        "frames_procesados": frames_reales,
        "frames_medidos": frames_medidos,
        "frames_seguidos": frames_seguidos,
        "frames_predichos": frames_predichos,
        "tiempo_total_s": round(dt_total, 2),
        "fps_efectivos": round(frames_reales / dt_total, 2),
    }
    return df, stats