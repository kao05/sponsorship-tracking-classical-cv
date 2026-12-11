"""Pipeline principal con máquina de estados buscar <-> seguir (Etapas 3, 4 y 5)."""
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


def _detectar_por_features(
    frame, recursos: RecursosDeteccion, solo_con_keypoints=False, marcas_set=None
):
    """Ejecuta detección por puntos clave locales + Lowe + RANSAC."""
    alto, ancho = frame.shape[:2]
    kps, desc = extraer_frame(frame, recursos.detector)
    mejores = {}
    for clave, (marca, ref) in recursos.refs_features.items():
        if marcas_set is not None and marca not in marcas_set:
            continue
        if solo_con_keypoints and len(ref.kps) < config.FALLBACK_MIN_KEYPOINTS_REF:
            continue
        buenos = emparejar(ref.desc, desc, metodo=ref.metodo)
        det = estimar_homografia(
            ref.kps, kps, buenos, ref.esquinas, min_inliers=config.FALLBACK_MIN_INLIERS
        )
        if det is None or not _bbox_valida(det.bbox, alto, ancho):
            continue
        if marca not in mejores or det.inliers > mejores[marca][1].inliers:
            mejores[marca] = (clave, det, ref.metodo)
    return mejores


def detectar_en_fotograma(frame, refs_o_recursos, detector=None, marcas_objetivo=None):
    """Devuelve la mejor detección válida por marca: {marca: (clave, Deteccion)}."""
    alto, ancho = frame.shape[:2]
    marcas = tuple(marcas_objetivo) if marcas_objetivo is not None else config.MARCAS_EVALUADAS
    if not marcas:
        return {}
    marcas_set = set(marcas)

    # Compatibilidad con la firma de Etapa 3: detectar_en_fotograma(frame, refs_dict, detector)
    if not isinstance(refs_o_recursos, RecursosDeteccion):
        recursos_tmp = RecursosDeteccion(
            metodo="sift",
            detector_base="sift",
            detector=detector,
            refs_features=refs_o_recursos,
            plantillas_canny={},
            modelos_color={},
        )
        res = _detectar_por_features(
            frame, recursos_tmp, solo_con_keypoints=False, marcas_set=marcas_set
        )
        return {m: (clave, det) for m, (clave, det, _) in res.items()}

    recursos = refs_o_recursos
    if recursos.metodo in config.DETECTORES_DISPONIBLES:
        res = _detectar_por_features(
            frame, recursos, solo_con_keypoints=False, marcas_set=marcas_set
        )
        return {m: (clave, det) for m, (clave, det, _) in res.items()}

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
                mejores[marca] = (f"{cand.variante[:-4]}@canny", cand.deteccion)
        return mejores

    # Modo híbrido: 1) puntos clave en variantes con textura; 2) respaldo Canny si falla
    res_feat = _detectar_por_features(
        frame, recursos, solo_con_keypoints=True, marcas_set=marcas_set
    )
    mejores = {m: (clave, det) for m, (clave, det, _) in res_feat.items()}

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
                mejores[marca] = (f"{cand.variante[:-4]}@canny", cand.deteccion)

    return mejores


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


def _dibujar_hud(
    frame, frame_idx, n_frames, fps, contadores_s, gt_activo_frames, det_activo_frames, estado_texto=None
):
    """Dibuja contador de exposición en pantalla, estado buscar/seguir y línea de tiempo."""
    h, w = frame.shape[:2]
    y0 = config.EXCLUDE_TOP_PX + 15
    alto_panel = 28 + 26 * len(contadores_s) + (26 if estado_texto else 0)
    cv2.rectangle(frame, (15, y0), (345, y0 + alto_panel), (20, 20, 20), -1)
    cv2.putText(frame, f"t = {frame_idx / fps:6.1f} s", (25, y0 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
    for i, (marca, segs) in enumerate(contadores_s.items(), 1):
        color = COLORES_MARCA.get(marca, (0, 255, 0))
        cv2.putText(frame, f"{marca.upper():8s}: {segs:5.1f} s", (25, y0 + 22 + 26 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    if estado_texto:
        y_est = y0 + 22 + 26 * (len(contadores_s) + 1)
        cv2.putText(frame, estado_texto, (25, y_est),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 1)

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
):
    """Ejecuta detección + propagación temporal (buscar <-> seguir) y devuelve (df, stats)."""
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

    estados = {}
    if tracker_norm is not None:
        for marca in config.MARCAS_EVALUADAS:
            estados[marca] = EstadoSeguimientoMarca(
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
    frames_reales = 0
    t0 = time.perf_counter()

    for idx in range(n_total):
        frame = leer_fotograma(cap, idx)
        if frame is None:
            break
        frames_reales += 1

        if tracker_norm is None:
            # Modo Etapa 4 sin seguimiento: ejecuta detector cada N cuadros
            if idx % cada == 0:
                ultimas_dets = detectar_en_fotograma(frame, recursos)
                for marca, (clave, det) in ultimas_dets.items():
                    sup = clasificar_superficie(det.bbox)
                    x, y, w, h = det.bbox
                    registros.append({
                        "frame_id": idx,
                        "timestamp": round(idx / fps, 3),
                        "track_id": f"{marca}_0",
                        "sponsor": marca,
                        "superficie": sup,
                        "bbox": f"{x},{y},{w},{h}",
                        "area_px": w * h,
                        "inliers": det.inliers,
                        "estado": "medido",
                        "origen": clave,
                    })
                    contadores_frames[marca] += cada
                    det_activo.add(idx)
                    frames_medidos += 1
            dets_vis = {m: (det, None) for m, (_, det) in ultimas_dets.items()}
            estado_hud = f"Modo: BUSCAR solo ({recursos.metodo})"
        else:
            # Modo Etapa 5: máquina de estados buscar <-> seguir por marca
            dets_vis = {}
            marcas_a_buscar = []

            for marca in config.MARCAS_EVALUADAS:
                est = estados[marca]
                if est.modo == "SEGUIR":
                    if redetect_cada and est.frames_en_seguir >= redetect_cada:
                        marcas_a_buscar.append(marca)
                    else:
                        det_seg, origen_seg, res_klt = _paso_seguir_marca(est, frame)
                        if det_seg is not None:
                            sup = clasificar_superficie(det_seg.bbox)
                            x, y, w, h = det_seg.bbox
                            registros.append({
                                "frame_id": idx,
                                "timestamp": round(idx / fps, 3),
                                "track_id": f"{marca}_0",
                                "sponsor": marca,
                                "superficie": sup,
                                "bbox": f"{x},{y},{w},{h}",
                                "area_px": w * h,
                                "inliers": det_seg.inliers,
                                "estado": "seguido",
                                "origen": origen_seg,
                            })
                            contadores_frames[marca] += 1
                            det_activo.add(idx)
                            frames_seguidos += 1
                            dets_vis[marca] = (det_seg, res_klt)
                        else:
                            # Pérdida en SEGUIR -> redetección inmediata en este fotograma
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
                    est = estados[marca]
                    if marca in dets_nuevas:
                        clave, det = dets_nuevas[marca]
                        sup = clasificar_superficie(det.bbox)
                        x, y, w, h = det.bbox
                        registros.append({
                            "frame_id": idx,
                            "timestamp": round(idx / fps, 3),
                            "track_id": f"{marca}_0",
                            "sponsor": marca,
                            "superficie": sup,
                            "bbox": f"{x},{y},{w},{h}",
                            "area_px": w * h,
                            "inliers": det.inliers,
                            "estado": "medido",
                            "origen": clave,
                        })
                        contadores_frames[marca] += 1
                        det_activo.add(idx)
                        frames_medidos += 1
                        _iniciar_seguimiento_marca(est, frame, clave, det)
                        dets_vis[marca] = (det, None)
                    else:
                        _resetear_a_buscar(est, "sin_deteccion", inmediato=False)

            n_siguiendo = sum(1 for e in estados.values() if e.modo == "SEGUIR")
            estado_hud = (
                f"Seguir ({tracker_norm.upper()}+KLT): {n_siguiendo}/{len(estados)}"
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

    if writer is not None:
        writer.release()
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
    df = construir_telemetria(registros)
    stats = {
        "metodo": recursos.metodo,
        "tracker": tracker_norm or "ninguno",
        "frames_procesados": frames_reales,
        "frames_medidos": frames_medidos,
        "frames_seguidos": frames_seguidos,
        "tiempo_total_s": round(dt_total, 2),
        "fps_efectivos": round(frames_reales / dt_total, 2),
    }
    return df, stats