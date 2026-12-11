"""Prueba pequeña del Paso 2 de la Etapa 5: esquinas de Harris + flujo óptico KLT."""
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
from sponsortrack.evaluation.metrics import iou_xywh
from sponsortrack.tracking.trackers import bbox_a_cuadrilatero
from sponsortrack.tracking.klt import TrackerKLT


def prueba_sintetica_rotacion_escala():
    print("== 1. Prueba sintética KLT (traslación + escala + rotación 18°) ==")
    logo, mask = load_logo(config.LOGOS_DIR / "fcb_clasico.png", solo_borde=True)
    h0, w0 = logo.shape[:2]
    esquinas_base = np.float32([[0, 0], [w0, 0], [w0, h0], [0, h0]]).reshape(-1, 1, 2)

    rng = np.random.default_rng(7)
    fondo = rng.integers(30, 105, size=(720, 1280, 3), dtype=np.uint8)
    fondo = cv2.GaussianBlur(fondo, (7, 7), 0)

    def render_transformado(cx, cy, escala, angulo_deg):
        M = cv2.getRotationMatrix2D((w0 / 2.0, h0 / 2.0), angulo_deg, escala)
        M[:, 2] += (cx - w0 / 2.0, cy - h0 / 2.0)
        M3 = np.vstack([M, [0.0, 0.0, 1.0]])
        quad_gt = cv2.perspectiveTransform(esquinas_base, M3).reshape(4, 2)
        img_w = cv2.warpPerspective(logo, M3, (1280, 720), flags=cv2.INTER_LINEAR)
        mask_w = cv2.warpPerspective(mask, M3, (1280, 720), flags=cv2.INTER_NEAREST)
        frame = fondo.copy()
        frame[mask_w > 0] = img_w[mask_w > 0]
        bbox_gt = tuple(int(v) for v in cv2.boundingRect(quad_gt))
        return frame, quad_gt, bbox_gt

    # 20 cuadros moviéndose, escalando (0.45 -> 0.62) y rotando (0° -> 18°)
    secuencia = [
        render_transformado(350 + 12 * i, 420 - 3 * i, 0.45 + 0.009 * i, 0.95 * i)
        for i in range(20)
    ]

    klt = TrackerKLT(suavizado_alpha=0.85)
    f0, q0, _ = secuencia[0]
    ok_ini = klt.inicializar(f0, q0)
    assert ok_ini, "No se pudieron extraer suficientes esquinas de Harris en el logo inicial"
    n_pts_ini = len(klt.puntos_actuales)

    errores_px = []
    ious = []
    t0 = time.perf_counter()
    for frame, q_gt, b_gt in secuencia[1:]:
        res = klt.actualizar(frame)
        if not res.ok:
            print(f"  [!] Perdido prematuramente en paso {klt.frames_seguidos}: {res.motivo_perdida}")
            break
        err = float(np.linalg.norm(res.cuadrilatero - q_gt, axis=1).mean())
        errores_px.append(err)
        ious.append(iou_xywh(res.bbox, b_gt))

    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, klt.frames_seguidos)
    n_pts_fin = len(klt.puntos_actuales) if klt.puntos_actuales is not None else 0
    print(
        f"  pts_harris_ini={n_pts_ini} | pts_fin={n_pts_fin} | seguidos={klt.frames_seguidos}/19 | "
        f"err_esq_med={np.mean(errores_px):.2f} px | IoU_med={np.mean(ious):.3f} | t_ms/f={dt_ms:.2f}"
    )

    # Verificar detección de oclusión total (desaparece el logo)
    res_ocl = klt.actualizar(fondo)
    print(
        f"  prueba_oclusion -> ok={res_ocl.ok}, motivo='{res_ocl.motivo_perdida}', "
        f"pts_sobrevivientes={res_ocl.n_puntos}"
    )
    assert not res_ocl.ok, "KLT debería detectar pérdida cuando el logo desaparece"


def prueba_video_real():
    print("\n== 2. Prueba KLT en segmentos reales de VideoTarget.mp4 ==")
    ruta_video = config.PROCESSED_DIR / "VideoTarget.mp4"
    if not ruta_video.exists():
        print("VideoTarget.mp4 no encontrado; omitiendo prueba real.")
        return

    cap = abrir_video(ruta_video)
    escenarios = [
        ("rotulo_3600", 3600, (1527, 881, 125, 126), 30),
        ("escena_1362", 1362, (1181, 606, 80, 84), 25),
    ]

    print(
        f"{'escenario':13s} {'pts_ini':>7s} {'pts_fin':>7s} {'seguidos':>8s} "
        f"{'t_ms/f':>8s} {'bbox_final':>22s} {'motivo_fin':>24s}"
    )
    for nombre, f_ini, bbox_ini, n_pasos in escenarios:
        frames = [leer_fotograma(cap, f_ini + k) for k in range(n_pasos)]
        frames = [f for f in frames if f is not None]
        if len(frames) < 2:
            continue

        klt = TrackerKLT()
        quad_ini = bbox_a_cuadrilatero(bbox_ini)
        ok_ini = klt.inicializar(frames[0], quad_ini)
        if not ok_ini:
            print(f"{nombre:13s} {'0':>7s} {'0':>7s} {'0':>8s} {'0.00':>8s} {'None':>22s} {'sin_esquinas_harris':>24s}")
            continue

        pts_ini = len(klt.puntos_actuales)
        ultima_box = bbox_ini
        motivo = "activo_al_final"
        t0 = time.perf_counter()
        for fr in frames[1:]:
            res = klt.actualizar(fr)
            if not res.ok:
                motivo = res.motivo_perdida or "perdido"
                break
            ultima_box = res.bbox

        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, klt.frames_seguidos)
        pts_fin = len(klt.puntos_actuales) if klt.activo and klt.puntos_actuales is not None else 0
        print(
            f"{nombre:13s} {pts_ini:7d} {pts_fin:7d} {klt.frames_seguidos:8d} "
            f"{dt_ms:8.2f} {str(ultima_box):>22s} {motivo:>24s}"
        )


if __name__ == "__main__":
    prueba_sintetica_rotacion_escala()
    prueba_video_real()