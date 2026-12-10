"""Pipeline principal de detección (Etapas 3 y 4: SIFT, ORB, AKAZE, Template Canny e Híbrido)."""
from dataclasses import dataclass
import subprocess
import time
import cv2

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
from sponsortrack.geometry.homography import estimar_homografia, dibujar_contorno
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


def _detectar_por_features(frame, recursos: RecursosDeteccion, solo_con_keypoints=False):
    """Ejecuta detección por puntos clave locales + Lowe + RANSAC."""
    alto, ancho = frame.shape[:2]
    kps, desc = extraer_frame(frame, recursos.detector)
    mejores = {}
    for clave, (marca, ref) in recursos.refs_features.items():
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


def detectar_en_fotograma(frame, refs_o_recursos, detector=None):
    """Devuelve la mejor detección válida por marca: {marca: (clave, Deteccion)}."""
    alto, ancho = frame.shape[:2]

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
        res = _detectar_por_features(frame, recursos_tmp, solo_con_keypoints=False)
        return {m: (clave, det) for m, (clave, det, _) in res.items()}

    recursos = refs_o_recursos
    if recursos.metodo in config.DETECTORES_DISPONIBLES:
        res = _detectar_por_features(frame, recursos, solo_con_keypoints=False)
        return {m: (clave, det) for m, (clave, det, _) in res.items()}

    if recursos.metodo == "template":
        cache = preprocesar_bordes_frame(frame)
        mejores = {}
        for marca in config.MARCAS_EVALUADAS:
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
    res_feat = _detectar_por_features(frame, recursos, solo_con_keypoints=True)
    mejores = {m: (clave, det) for m, (clave, det, _) in res_feat.items()}

    marcas_sin_det = [m for m in config.MARCAS_EVALUADAS if m not in mejores]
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


def _dibujar_hud(frame, frame_idx, n_frames, fps, contadores_s, gt_activo_frames, det_activo_frames):
    """Dibuja contador de exposición en pantalla y barra de línea de tiempo inferior."""
    h, w = frame.shape[:2]
    y0 = config.EXCLUDE_TOP_PX + 15
    cv2.rectangle(frame, (15, y0), (310, y0 + 28 + 26 * len(contadores_s)), (20, 20, 20), -1)
    cv2.putText(frame, f"t = {frame_idx / fps:6.1f} s", (25, y0 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
    for i, (marca, segs) in enumerate(contadores_s.items(), 1):
        color = COLORES_MARCA.get(marca, (0, 255, 0))
        cv2.putText(frame, f"{marca.upper():8s}: {segs:5.1f} s", (25, y0 + 22 + 26 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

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
):
    """Ejecuta el detector elegido sobre el video y devuelve (df_telemetria, stats)."""
    info = info_video(ruta_video)
    fps = info.get("fps", config.TARGET_FPS)
    ancho = int(info.get("ancho", config.REF_WIDTH))
    alto = int(info.get("alto", config.REF_HEIGHT))
    n_total = min(info["n_frames"], max_frames) if max_frames else info["n_frames"]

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

    registros = []
    ultimas_dets = {}
    contadores_frames = {m: 0 for m in config.MARCAS_EVALUADAS}
    det_activo = set()
    t0 = time.perf_counter()

    for idx in range(n_total):
        frame = leer_fotograma(cap, idx)
        if frame is None:
            break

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

        if writer is not None:
            vis = frame.copy()
            for marca, (clave, det) in ultimas_dets.items():
                dibujar_contorno(
                    vis, det, color=COLORES_MARCA.get(marca, (0, 255, 0)), etiqueta=marca.upper()
                )
            contadores_s = {m: c / fps for m, c in contadores_frames.items()}
            _dibujar_hud(vis, idx, n_total, fps, contadores_s, gt_activo, det_activo)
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

    df = construir_telemetria(registros)
    stats = {
        "metodo": recursos.metodo,
        "frames_procesados": n_total,
        "tiempo_total_s": round(time.perf_counter() - t0, 2),
    }
    return df, stats