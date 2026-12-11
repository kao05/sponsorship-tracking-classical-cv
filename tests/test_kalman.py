"""Prueba pequeña del Filtro de Kalman de bounding box (Etapa 6 - Paso 1).

Uso:
    python tests/test_kalman.py
"""
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

cv2.setNumThreads(2)

from sponsortrack import config
from sponsortrack.evaluation.metrics import iou_xywh
from sponsortrack.ingestion.video_io import abrir_video, leer_fotograma
from sponsortrack.tracking.kalman import KalmanBBox
from sponsortrack.tracking.klt import TrackerKLT
from sponsortrack.tracking.trackers import TrackerClasico, bbox_a_cuadrilatero


def prueba_sintetica_suavizado_y_salto():
    """Evalúa suavizado ante ruido y amortiguación de salto de redetección (~32 px)."""
    rng = np.random.default_rng(42)
    kf = KalmanBBox(track_id="fcb_test", marca="fcb", max_frames_sin_medicion=6)

    # Trayectoria real: movimiento uniforme dx=+4 px/f, dy=+1.5 px/f
    n_frames = 25
    gt_boxes = [
        (int(round(600 + 4.0 * t)), int(round(400 + 1.5 * t)), 96, 96)
        for t in range(n_frames)
    ]

    kf.inicializar(gt_boxes[0], ancho_frame=1920, alto_frame=1080)
    ious = []
    salto_crudo_t12 = 0.0
    salto_filtrado_t12 = 0.0
    prev_filtered = gt_boxes[0]

    for t in range(1, n_frames):
        kf.predecir(ancho_frame=1920, alto_frame=1080)
        gx, gy, gw, gh = gt_boxes[t]

        # Ruido de medición normal + salto abrupto de redetección en t=12
        nx = gx + float(rng.normal(0.0, 2.0))
        ny = gy + float(rng.normal(0.0, 2.0))
        if t == 12:
            nx += 32.0
            salto_crudo_t12 = math.hypot(nx - prev_filtered[0], ny - prev_filtered[1])

        res = kf.actualizar(
            (nx, ny, gw, gh),
            ancho_frame=1920,
            alto_frame=1080,
            tipo_medicion="medido" if t == 12 else "seguido",
        )
        assert res.ok and res.bbox is not None
        if t == 12:
            salto_filtrado_t12 = math.hypot(
                res.bbox[0] - prev_filtered[0], res.bbox[1] - prev_filtered[1]
            )
        ious.append(iou_xywh(res.bbox, gt_boxes[t]))
        prev_filtered = res.bbox

    reduccion_salto_pct = 100.0 * (1.0 - salto_filtrado_t12 / max(1e-6, salto_crudo_t12))
    assert reduccion_salto_pct > 45.0, f"Atenuación insuficiente: {reduccion_salto_pct:.1f}%"
    print("== 1. Prueba sintética: suavizado y salto de redetección (32 px) ==")
    print(
        f"IoU_med={np.mean(ious):.3f} | salto_crudo_t12={salto_crudo_t12:.1f} px | "
        f"salto_kalman_t12={salto_filtrado_t12:.1f} px (reducción {reduccion_salto_pct:.1f}%)"
    )


def prueba_oclusion_breve_y_expiracion():
    """Verifica continuidad durante oclusión <= max_frames y baja al superar el límite."""
    kf = KalmanBBox(track_id="spotify_test", marca="spotify", max_frames_sin_medicion=6)
    kf.inicializar((800, 500, 120, 120), ancho_frame=1920, alto_frame=1080)

    # 4 cuadros visibles desplazándose a +5 px/f para estabilizar velocidad
    for t in range(1, 5):
        kf.predecir(ancho_frame=1920, alto_frame=1080)
        kf.actualizar((800 + 5 * t, 500, 120, 120), ancho_frame=1920, alto_frame=1080)

    # Oclusión breve de 5 fotogramas (<= 6): debe mantenerse activo en estado "predicho"
    estados_oclusion = []
    for _ in range(5):
        res_pred = kf.predecir(ancho_frame=1920, alto_frame=1080)
        assert res_pred.ok, "El track expiró antes del límite de oclusión"
        assert res_pred.estado == "predicho"
        estados_oclusion.append((res_pred.frames_sin_medicion, res_pred.bbox))

    # Reaparición en t=10: recupera estado "medido" y reinicia contador
    res_rec = kf.actualizar((850, 500, 120, 120), ancho_frame=1920, alto_frame=1080)
    assert res_rec.ok and res_rec.estado == "medido" and res_rec.frames_sin_medicion == 0

    # Oclusión prolongada de 7 fotogramas (> 6): debe expirar en el frame 7 sin medición
    motivo_final = None
    frames_sobrevividos = 0
    for _ in range(8):
        res_larga = kf.predecir(ancho_frame=1920, alto_frame=1080)
        if res_larga.ok:
            frames_sobrevividos += 1
        else:
            motivo_final = res_larga.motivo_perdida
            break

    assert frames_sobrevividos == 6 and motivo_final == "max_frames_sin_medicion"
    print("\n== 2. Prueba de oclusión breve (5 f) y expiración (>6 f) ==")
    print(
        f"oclusion_5f: activo=True, bbox_f5={estados_oclusion[-1][1]} | "
        f"recuperacion_ok={res_rec.ok} | oclusion_larga: sobrevivio={frames_sobrevividos}f, motivo='{motivo_final}'"
    )


def prueba_segmento_real_video():
    """Evalúa Kalman acoplado a TrackerClasico + KLT en escena real de VideoTarget.mp4."""
    ruta_video = config.PROCESSED_DIR / "VideoTarget.mp4"
    if not ruta_video.exists():
        print("\n== 3. Segmento real omitido (no se encontró VideoTarget.mp4) ==")
        return

    cap = abrir_video(ruta_video)
    f0 = leer_fotograma(cap, 1362)
    assert f0 is not None
    alto, ancho = f0.shape[:2]

    # Caja GT conocida en frame 1362 (FCB en camiseta)
    bbox_init = (1181, 606, 80, 84)
    quad_init = bbox_a_cuadrilatero(bbox_init)

    trk = TrackerClasico("csrt")
    klt = TrackerKLT()
    kf = KalmanBBox(track_id="fcb_1", marca="fcb")

    assert trk.inicializar(f0, bbox_init, quad_init)
    assert klt.inicializar(f0, quad_init)
    assert kf.inicializar(bbox_init, cuadrilatero=quad_init, ancho_frame=ancho, alto_frame=alto)

    tiempos_kf_ms = []
    frames_ok = 0
    for idx in range(1363, 1387):
        frame = leer_fotograma(cap, idx)
        if frame is None:
            break

        t0 = time.perf_counter()
        res_pred = kf.predecir(ancho_frame=ancho, alto_frame=alto)
        tiempos_kf_ms.append((time.perf_counter() - t0) * 1000.0)
        if not res_pred.ok:
            break

        res_trk = trk.actualizar(frame)
        res_klt = klt.actualizar(frame) if klt.activo else None

        if res_klt is not None and res_klt.ok:
            # Simula perturbación de redetección en frame 1375
            bbox_obs = res_klt.bbox
            tipo_obs = "seguido"
            if idx == 1375:
                bbox_obs = (bbox_obs[0] + 28, bbox_obs[1] - 12, bbox_obs[2], bbox_obs[3])
                tipo_obs = "medido"
            t1 = time.perf_counter()
            res_upd = kf.actualizar(
                bbox_obs,
                cuadrilatero=res_klt.cuadrilatero,
                ancho_frame=ancho,
                alto_frame=alto,
                tipo_medicion=tipo_obs,
                factor_ruido=1.0 if tipo_obs == "medido" else config.KALMAN_R_FACTOR_TRACKER,
            )
            tiempos_kf_ms[-1] += (time.perf_counter() - t1) * 1000.0
            assert res_upd.ok
            frames_ok += 1
        elif res_trk.ok:
            t1 = time.perf_counter()
            res_upd = kf.actualizar(
                res_trk.bbox,
                cuadrilatero=res_trk.cuadrilatero,
                ancho_frame=ancho,
                alto_frame=alto,
                tipo_medicion="seguido",
                factor_ruido=config.KALMAN_R_FACTOR_TRACKER,
            )
            tiempos_kf_ms[-1] += (time.perf_counter() - t1) * 1000.0
            assert res_upd.ok
            frames_ok += 1

    cap.release()
    print("\n== 3. Prueba en segmento real VideoTarget.mp4 (escena_1362..1386) ==")
    print(
        f"frames_ok={frames_ok}/24 | t_kalman_med={np.mean(tiempos_kf_ms):.3f} ms/f | "
        f"bbox_final={kf.bbox_actual} | vel_final=({kf.velocidad_actual()[0]:.2f}, {kf.velocidad_actual()[1]:.2f}) px/f"
    )


if __name__ == "__main__":
    prueba_sintetica_suavizado_y_salto()
    prueba_oclusion_breve_y_expiracion()
    prueba_segmento_real_video()