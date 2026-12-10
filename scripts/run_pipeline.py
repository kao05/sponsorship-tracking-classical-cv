"""Ejecuta el pipeline de Sponsor Tracking (Etapa 3: detector base SIFT).

Uso:
  Prueba rápida (primeros 500 fotogramas):
    python scripts/run_pipeline.py --max-frames 500 --cada 5
  Video completo:
    python scripts/run_pipeline.py --cada 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2

from sponsortrack import config
from sponsortrack.ingestion.video_io import info_video
from sponsortrack.evaluation.ground_truth import cargar_ground_truth
from sponsortrack.analytics.telemetry import consolidar_intervalos, comparar_con_ground_truth
from sponsortrack.pipeline import ejecutar_pipeline_base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=config.PROCESSED_DIR / "VideoTarget.mp4")
    ap.add_argument("--cada", type=int, default=5, help="Analizar 1 de cada N fotogramas")
    ap.add_argument("--anchos", type=int, nargs="+", default=[config.SIFT_LOGO_WIDTH])
    ap.add_argument("--contraste", type=float, default=None)
    ap.add_argument("--hilos", type=int, default=2, help="Hilos máximos de OpenCV para cuidar CPU")
    ap.add_argument("--max-frames", type=int, default=None, help="Limitar fotogramas para prueba rápida")
    ap.add_argument("--sin-video", action="store_true", help="No renderizar el video MP4 de salida")
    args = ap.parse_args()

    cv2.setNumThreads(args.hilos)

    info = info_video(args.video)
    gt = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=info["n_frames"])

    ruta_video_out = None if args.sin_video else config.OUT_VIDEOS / "demo_etapa3_sift.mp4"
    print(f"Iniciando Etapa 3 (cada={args.cada}, hilos={args.hilos}, anchos={args.anchos})...")

    df_tel, stats = ejecutar_pipeline_base(
        ruta_video=args.video,
        gt=gt,
        cada=args.cada,
        anchos=args.anchos,
        contraste=args.contraste,
        ruta_video_salida=ruta_video_out,
        max_frames=args.max_frames,
    )

    config.OUT_TELEMETRY.mkdir(parents=True, exist_ok=True)
    ruta_csv = config.OUT_TELEMETRY / "telemetria_etapa3.csv"
    df_tel.to_csv(ruta_csv, index=False)

    intervalos = consolidar_intervalos(df_tel, fps=config.TARGET_FPS, cada=args.cada)
    comparacion = comparar_con_ground_truth(intervalos, gt)

    print(f"\n=== Resumen Etapa 3 ({stats['tiempo_total_s']} s de ejecución) ===")
    print(f"Detecciones registradas: {len(df_tel)} | Intervalos consolidados: {len(intervalos)}")
    print("\n--- Tiempo medido vs Tiempo real (Ground Truth) ---")
    if comparacion.empty:
        print("Sin detecciones consolidadas.")
    else:
        print(comparacion.to_string(index=False))

    print(f"\nTelemetría guardada en: {ruta_csv}")
    if ruta_video_out:
        print(f"Video demo guardado en: {ruta_video_out}")


if __name__ == "__main__":
    main()