"""Prueba pequeña del módulo de benchmark de eficiencia en CPU (Etapa 7 - Paso 2).

Uso:
    python tests/test_benchmark_etapa7.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2

cv2.setNumThreads(6)

from sponsortrack import config
from sponsortrack.evaluation.benchmark import (
    ejecutar_suite_benchmark,
    perfilar_deteccion_pura,
)
from sponsortrack.evaluation.ground_truth import cargar_ground_truth
from sponsortrack.ingestion.video_io import info_video

VIDEO = config.PROCESSED_DIR / "VideoTarget.mp4"


def main():
    info = info_video(VIDEO)
    gt = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=info["n_frames"])

    print("== 1. Micro-benchmark de detección pura por fotograma (6 hilos CPU) ==")
    df_det = perfilar_deteccion_pura(
        VIDEO,
        metodos=("sift", "orb", "akaze", "template", "hibrido"),
        max_frames=50,
        paso=10,
        hilos=6,
    )
    print(df_det.to_string(index=False))
    assert len(df_det) == 5
    assert (df_det["latencia_media_ms"] > 0).all()

    print("\n== 2. Benchmark de pipeline completo acotado (150 fotogramas, 6 hilos CPU) ==")
    configs_prueba = [
        "sift_solo",
        "orb_solo",
        "hibrido_solo",
        "hibrido_kcf_kalman",
        "hibrido_csrt_kalman",
    ]
    df_bench = ejecutar_suite_benchmark(
        ruta_video=VIDEO,
        gt=gt,
        nombres_filtro=configs_prueba,
        max_frames=150,
        cada_override=5,
        hilos=6,
    )
    cols_ver = [
        "configuracion",
        "fps_efectivos",
        "latencia_ms_frame",
        "speedup_vs_sift",
        "cpu_pct_proceso",
        "cpu_pct_sistema",
        "ram_pico_mb",
        "registros_totales",
        "f1_temporal",
    ]
    print(df_bench[cols_ver].to_string(index=False))
    assert len(df_bench) == len(configs_prueba)
    assert (df_bench["fps_efectivos"] > 0).all()
    assert (df_bench["ram_pico_mb"] > 0).all()
    print("\nOK Paso 2 (benchmark.py validado correctamente).")


if __name__ == "__main__":
    main()