"""Pipeline principal de detección (Etapa 3: SIFT + RANSAC sin seguimiento)."""
import inspect
import time
import cv2
import numpy as np

from sponsortrack import config
from sponsortrack.ingestion.video_io import abrir_video, info_video, leer_fotograma
from sponsortrack.detection.features import crear_detector, preparar_referencia, extraer_frame
from sponsortrack.detection.matcher import emparejar
from sponsortrack.geometry.homography import estimar_homografia, dibujar_contorno
from sponsortrack.analytics.telemetry import clasificar_superficie, construir_telemetria

COLORES_MARCA = {
    "fcb": (0, 220, 0),
    "spotify": (0, 200, 255),
    "nike": (255, 180, 0),
}


def cargar_referencias(detector, anchos=(config.SIFT_LOGO_WIDTH,)):
    """Precalcula descriptores offline para todas las variantes y escalas."""
    refs = {}
    for marca in config.MARCAS_EVALUADAS:
        cfg = config.BRANDS[marca]
        for archivo in cfg["variantes"]:
            for ancho in anchos:
                clave = f"{archivo[:-4]}@{ancho}"
                refs[clave] = (marca, preparar_referencia(archivo, cfg["fondo_solo_borde"], detector, ancho))
    return refs


def detectar_en_fotograma(frame, refs, detector):
    """Devuelve la mejor detección válida por marca en el fotograma actual."""
    kps, desc = extraer_frame(frame, detector)
    mejores = {}
    for clave, (marca, ref) in refs.items():
        buenos = emparejar(ref.desc, desc, config.LOWE_RATIO)
        det = estimar_homografia(ref.kps, kps, buenos, ref.esquinas)
        if det is None:
            continue
        x, y, w, h = det.bbox
        if w * h < config.MIN_LOGO_AREA_PX or y < config.EXCLUDE_TOP_PX:
            continue
        if marca not in mejores or det.inliers > mejores[marca][1].inliers:
            mejores[marca] = (clave, det)
    return mejores


def _dibujar_hud(frame, frame_idx, n_frames, fps, contadores_s, gt_activo_frames, det_activo_frames):
    """Dibuja contador de exposición en pantalla y barra de línea de tiempo inferior."""
    h, w = frame.shape[:2]
    # Panel superior izquierdo debajo de la franja excluida
    y0 = config.EXCLUDE_TOP_PX + 15
    cv2.rectangle(frame, (15, y0), (310, y0 + 28 + 26 * len(contadores_s)), (20, 20, 20), -1)
    cv2.putText(frame, f"t = {frame_idx / fps:6.1f} s", (25, y0 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
    for i, (marca, segs) in enumerate(contadores_s.items(), 1):
        color = COLORES_MARCA.get(marca, (0, 255, 0))
        cv2.putText(frame, f"{marca.upper():8s}: {segs:5.1f} s", (25, y0 + 22 + 26 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    # Barra de línea de tiempo inferior (GT arriba, Detección abajo)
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
):
    """Ejecuta el detector SIFT sobre el video y devuelve (df_telemetria, stats)."""
    info = info_video(ruta_video)
    fps = info.get("fps", config.TARGET_FPS)
    n_total = min(info["n_frames"], max_frames) if max_frames else info["n_frames"]

    sig = inspect.signature(crear_detector)
    if contraste is not None and len(sig.parameters) >= 2:
        detector = crear_detector("sift", contraste)
    else:
        detector = crear_detector("sift")

    refs = cargar_referencias(detector, anchos=anchos)
    cap = abrir_video(ruta_video)

    writer = None
    if ruta_video_salida is not None:
        ruta_video_salida.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(ruta_video_salida), fourcc, fps, (config.REF_WIDTH, config.REF_HEIGHT))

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
            ultimas_dets = detectar_en_fotograma(frame, refs, detector)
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
                })
                contadores_frames[marca] += cada
                det_activo.add(idx)

        if writer is not None:
            vis = frame.copy()
            for marca, (clave, det) in ultimas_dets.items():
                dibujar_contorno(vis, det, color=COLORES_MARCA.get(marca, (0, 255, 0)), etiqueta=marca.upper())
            contadores_s = {m: c / fps for m, c in contadores_frames.items()}
            _dibujar_hud(vis, idx, n_total, fps, contadores_s, gt_activo, det_activo)
            writer.write(vis)

        if (idx + 1) % 500 == 0 or idx + 1 == n_total:
            dt = time.perf_counter() - t0
            print(f"  Procesados {idx + 1}/{n_total} fotogramas ({(idx + 1) / dt:.1f} fps efectivos)")

    if writer is not None:
        writer.release()

    df = construir_telemetria(registros)
    stats = {"frames_procesados": n_total, "tiempo_total_s": round(time.perf_counter() - t0, 2)}
    return df, stats