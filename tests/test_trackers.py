"""Prueba pequeña del Paso 1 de la Etapa 5: CSRT, KCF y MOSSE en CPU."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

cv2.setNumThreads(2)

from sponsortrack import config
from sponsortrack.ingestion.logo_loader import load_logo
from sponsortrack.ingestion.video_io import abrir_video, leer_fotograma
from sponsortrack.evaluation.ground_truth import cargar_ground_truth
from sponsortrack.evaluation.metrics import iou_xywh
from sponsortrack.tracking.trackers import TrackerClasico


def prueba_sintetica():
    print("== 1. Prueba sintética (traslación + escala + rechazo en franja superior) ==")
    logo, mask = load_logo(config.LOGOS_DIR / "fcb_clasico.png", solo_borde=True)
    rng = np.random.default_rng(42)
    fondo_base = rng.integers(35, 110, size=(720, 1280, 3), dtype=np.uint8)
    fondo_base = cv2.GaussianBlur(fondo_base, (7, 7), 0)

    def render_frame(cx, cy, ancho_logo):
        frame = fondo_base.copy()
        h0, w0 = logo.shape[:2]
        alto_logo = max(2, round(h0 * ancho_logo / w0))
        l_res = cv2.resize(logo, (ancho_logo, alto_logo), interpolation=cv2.INTER_AREA)
        m_res = cv2.resize(mask, (ancho_logo, alto_logo), interpolation=cv2.INTER_NEAREST)
        x0 = max(0, cx - ancho_logo // 2)
        y0 = max(0, cy - alto_logo // 2)
        x1 = min(frame.shape[1], x0 + ancho_logo)
        y1 = min(frame.shape[0], y0 + alto_logo)
        rec_l = l_res[: y1 - y0, : x1 - x0]
        rec_m = m_res[: y1 - y0, : x1 - x0] > 0
        roi = frame[y0:y1, x0:x1]
        roi[rec_m] = rec_l[rec_m]
        return frame, (x0, y0, x1 - x0, y1 - y0)

    # Secuencia válida de 20 cuadros moviéndose y escalando de 80 px a 108 px
    trayectoria = [
        render_frame(320 + 14 * i, 380 - 4 * i, 80 + int(round(1.4 * i)))
        for i in range(20)
    ]

    print(f"{'tracker':8s} {'frames_ok':>9s} {'IoU_med':>8s} {'t_ms/f':>8s} {'rechazo_franja':>15s}")
    for tipo in config.TRACKERS_DISPONIBLES:
        trk = TrackerClasico(tipo)
        f0, b0 = trayectoria[0]
        assert trk.inicializar(f0, b0), f"Fallo al inicializar {tipo}"

        ious = []
        t0 = time.perf_counter()
        for frame, gt_box in trayectoria[1:]:
            res = trk.actualizar(frame)
            if not res.ok:
                break
            ious.append(iou_xywh(res.bbox, gt_box))
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(ious))

        # Verificar que rechaza cuando el logo sube a la franja superior prohibida (<170 px en 1080p)
        trk_top = TrackerClasico(tipo)
        f_top0, b_top0 = render_frame(500, 180, 90)
        trk_top.inicializar(f_top0, b_top0)
        f_top1, _ = render_frame(500, 85, 90)
        res_top = trk_top.actualizar(f_top1)
        rechazo_ok = (not res_top.ok) and (res_top.motivo_perdida == "franja_superior")

        iou_med = float(np.mean(ious)) if ious else 0.0
        print(f"{tipo:8s} {len(ious):9d} {iou_med:8.3f} {dt_ms:8.2f} {str(rechazo_ok):>15s}")


def prueba_video_real():
    print("\n== 2. Prueba en segmentos reales de VideoTarget.mp4 ==")
    ruta_video = config.PROCESSED_DIR / "VideoTarget.mp4"
    if not ruta_video.exists():
        print("VideoTarget.mp4 no encontrado; omitiendo prueba real.")
        return

    gt = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=30000)
    cap = abrir_video(ruta_video)

    # Caso A: rótulo fijo en frame 3600 (30 cuadros)
    # Caso B: camiseta en escena abierta en frame 1362 (25 cuadros)
    escenarios = [
        ("rotulo_3600", 3600, (1527, 881, 125, 126), 30),
        ("escena_1362", 1362, (1181, 606, 80, 84), 25),
    ]

    print(f"{'escenario':13s} {'tracker':8s} {'seguidos':>8s} {'t_ms/f':>8s} {'bbox_final':>22s} {'motivo_fin':>22s}")
    for nombre, f_ini, bbox_ini, n_pasos in escenarios:
        frames = [leer_fotograma(cap, f_ini + k) for k in range(n_pasos)]
        frames = [f for f in frames if f is not None]
        if len(frames) < 2:
            continue

        for tipo in config.TRACKERS_DISPONIBLES:
            trk = TrackerClasico(tipo)
            trk.inicializar(frames[0], bbox_ini)
            t0 = time.perf_counter()
            ultima_box = bbox_ini
            motivo = "activo_al_final"
            for fr in frames[1:]:
                res = trk.actualizar(fr)
                if not res.ok:
                    motivo = res.motivo_perdida or "perdido"
                    break
                ultima_box = res.bbox
            dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, trk.frames_seguidos)
            print(
                f"{nombre:13s} {tipo:8s} {trk.frames_seguidos:8d} {dt_ms:8.2f} "
                f"{str(ultima_box):>22s} {motivo:>22s}"
            )


if __name__ == "__main__":
    prueba_sintetica()
    prueba_video_real()