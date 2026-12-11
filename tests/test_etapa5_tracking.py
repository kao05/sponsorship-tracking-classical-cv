"""Prueba pequeña del cierre de Etapa 5: máquina de estados buscar <-> seguir en VideoTarget.mp4."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

cv2.setNumThreads(2)

from sponsortrack import config
from sponsortrack.evaluation.ground_truth import cargar_ground_truth
from sponsortrack.ingestion.video_io import info_video
from sponsortrack.pipeline import ejecutar_pipeline_base


def _salto_medio_bbox_px(df_tel, marca="fcb"):
    """Calcula el desplazamiento medio entre cuadros consecutivos para medir suavidad."""
    sub = df_tel[df_tel["sponsor"] == marca].sort_values("frame_id")
    if len(sub) < 2:
        return 0.0
    saltos = []
    prev_f, prev_cx, prev_cy = None, None, None
    for row in sub.itertuples():
        x, y, w, h = [float(v) for v in row.bbox.split(",")]
        cx, cy = x + w / 2.0, y + h / 2.0
        if prev_f is not None and row.frame_id == prev_f + 1:
            saltos.append(float(np.hypot(cx - prev_cx, cy - prev_cy)))
        prev_f, prev_cx, prev_cy = row.frame_id, cx, cy
    return float(np.mean(saltos)) if saltos else 0.0


def main():
    ruta_video = config.PROCESSED_DIR / "VideoTarget.mp4"
    if not ruta_video.exists():
        print("VideoTarget.mp4 no encontrado.")
        return

    info = info_video(ruta_video)
    gt = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=info["n_frames"])

    # Evaluamos sobre los primeros 1410 frames (incluye la escena abierta del frame 1362)
    max_f = 1410
    configuraciones = [
        ("detector_solo", "ninguno", 5, 15),
        ("buscar_seguir_csrt", "csrt", 5, 15),
        ("buscar_seguir_kcf", "kcf", 5, 15),
    ]

    print(f"== Comparativa Etapa 5 (0..{max_f} frames, 2 hilos CPU) ==")
    print(
        f"{'config':20s} {'tiempo_s':>8s} {'FPS':>7s} {'medidos':>8s} "
        f"{'seguidos':>9s} {'salto_px':>9s}"
    )

    t_base = None
    for nombre, tracker, cada, redetect in configuraciones:
        df, stats = ejecutar_pipeline_base(
            ruta_video=ruta_video,
            gt=gt,
            cada=cada,
            ruta_video_salida=None,
            max_frames=max_f,
            metodo="hibrido",
            tipo_tracker=tracker,
            redetect_cada=redetect,
        )
        if t_base is None:
            t_base = stats["tiempo_total_s"]
        salto = _salto_medio_bbox_px(df, marca="fcb")
        print(
            f"{nombre:20s} {stats['tiempo_total_s']:8.2f} {stats['fps_efectivos']:7.2f} "
            f"{stats['frames_medidos']:8d} {stats['frames_seguidos']:9d} {salto:9.2f}"
        )


if __name__ == "__main__":
    main()