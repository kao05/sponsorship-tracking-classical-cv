"""Ejecuta el pipeline de Sponsor Tracking (Etapas 3, 4 y 5: buscar <-> seguir).

Uso:
  Con seguimiento temporal (CSRT + KLT):
    python scripts/run_pipeline.py --metodo hibrido --tracker csrt --max-frames 3800
  Comparativa rápida con KCF + KLT:
    python scripts/run_pipeline.py --metodo hibrido --tracker kcf --max-frames 3800
  Solo detector (sin seguimiento):
    python scripts/run_pipeline.py --metodo hibrido --tracker ninguno --cada 5 --max-frames 3800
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
    ap.add_argument(
        "--metodo",
        type=str,
        default="hibrido",
        choices=config.METODOS_DETECCION,
        help="Paradigma de detección: sift, orb, akaze, template o hibrido",
    )
    ap.add_argument(
        "--detector-base",
        type=str,
        default=config.HIBRIDO_DETECTOR_BASE,
        choices=config.DETECTORES_DISPONIBLES,
        help="Detector de puntos clave primario cuando --metodo=hibrido",
    )
    ap.add_argument(
        "--tracker",
        type=str,
        default=config.TRACKER_TIPO_DEFAULT,
        choices=(*config.TRACKERS_DISPONIBLES, "ninguno"),
        help="Tracker clásico para propagación temporal: csrt, kcf, mosse o ninguno",
    )
    ap.add_argument("--cada", type=int, default=5, help="En modo BUSCAR, analizar 1 de cada N fotogramas")
    ap.add_argument(
        "--redetect-cada",
        type=int,
        default=config.TRACKING_REDETECT_INTERVAL,
        help="En modo SEGUIR, redetectar cada N fotogramas para corregir deriva",
    )
    ap.add_argument("--anchos", type=int, nargs="+", default=[config.SIFT_LOGO_WIDTH])
    ap.add_argument("--contraste", type=float, default=None)
    ap.add_argument("--hilos", type=int, default=2, help="Hilos máximos de OpenCV para cuidar CPU")
    ap.add_argument("--max-frames", type=int, default=None, help="Limitar fotogramas para prueba rápida")
    ap.add_argument("--sin-video", action="store_true", help="No renderizar el video MP4 de salida")
    args = ap.parse_args()

    cv2.setNumThreads(args.hilos)

    info = info_video(args.video)
    gt = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=info["n_frames"])

    etiqueta_run = f"{args.metodo}_{args.tracker}"
    ruta_video_out = None if args.sin_video else config.OUT_VIDEOS / f"demo_etapa5_{etiqueta_run}.mp4"
    print(
        f"Iniciando pipeline (metodo={args.metodo}, base={args.detector_base}, "
        f"tracker={args.tracker}, cada={args.cada}, redetect_cada={args.redetect_cada}, hilos={args.hilos})..."
    )

    df_tel, stats = ejecutar_pipeline_base(
        ruta_video=args.video,
        gt=gt,
        cada=args.cada,
        anchos=args.anchos,
        contraste=args.contraste,
        ruta_video_salida=ruta_video_out,
        max_frames=args.max_frames,
        metodo=args.metodo,
        detector_base=args.detector_base,
        tipo_tracker=args.tracker,
        redetect_cada=args.redetect_cada,
    )

    config.OUT_TELEMETRY.mkdir(parents=True, exist_ok=True)
    ruta_csv = config.OUT_TELEMETRY / f"telemetria_etapa5_{etiqueta_run}.csv"
    df_tel.to_csv(ruta_csv, index=False)

    cada_consolidacion = 1 if args.tracker != "ninguno" else args.cada
    intervalos = consolidar_intervalos(df_tel, fps=config.TARGET_FPS, cada=cada_consolidacion)
    comparacion = comparar_con_ground_truth(intervalos, gt)

    print(
        f"\n=== Resumen Etapa 5 [{etiqueta_run}] "
        f"({stats['tiempo_total_s']} s | {stats['fps_efectivos']} fps efectivos) ==="
    )
    print(
        f"Registros totales: {len(df_tel)} (medidos={stats['frames_medidos']}, "
        f"seguidos={stats['frames_seguidos']}) | Intervalos consolidados: {len(intervalos)}"
    )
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