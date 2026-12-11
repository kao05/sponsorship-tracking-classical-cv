"""Ejecuta el pipeline completo de Sponsor Tracking (Etapas 3-6: Kalman + Húngaro + Telemetría).

Uso:
  Pipeline completo Etapa 6 (Híbrido + CSRT + KLT + Kalman + Húngaro):
    python scripts/run_pipeline.py --metodo hibrido --tracker csrt --max-frames 3800
  Comparativa rápida con KCF + KLT + Kalman:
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
from sponsortrack.analytics.telemetry import (
    comparar_con_ground_truth,
    consolidar_intervalos,
    resumir_exposicion_y_area,
)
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
    ap.add_argument(
        "--sin-kalman",
        action="store_true",
        help="Desactiva el Filtro de Kalman y la asociación húngara (modo Etapa 5)",
    )
    ap.add_argument(
        "--max-frames-sin-medicion",
        type=int,
        default=config.KALMAN_MAX_FRAMES_SIN_MEDICION,
        help="Límite máximo de fotogramas predichos en oclusión sin mediciones",
    )
    ap.add_argument(
        "--min-hits-confirmacion",
        type=int,
        default=config.KALMAN_MIN_HITS_CONFIRMACION,
        help="Mediciones mínimas requeridas para confirmar un track nuevo",
    )
    ap.add_argument(
        "--iou-asoc",
        type=float,
        default=config.ASSOC_IOU_MIN,
        help="IoU mínimo de compuerta espacial en la asignación húngara",
    )
    ap.add_argument("--anchos", type=int, nargs="+", default=[config.SIFT_LOGO_WIDTH])
    ap.add_argument("--contraste", type=float, default=None)
    ap.add_argument("--hilos", type=int, default=2, help="Hilos máximos de OpenCV para cuidar CPU")
    ap.add_argument("--max-frames", type=int, default=None, help="Limitar fotogramas para prueba rápida")
    ap.add_argument("--sin-video", action="store_true", help="No renderizar el video MP4 de salida")
    args = ap.parse_args()

    cv2.setNumThreads(args.hilos)

    info = info_video(args.video)
    fps = info.get("fps", config.TARGET_FPS)
    ancho = int(info.get("ancho", config.REF_WIDTH))
    alto = int(info.get("alto", config.REF_HEIGHT))
    n_eval = min(info["n_frames"], args.max_frames) if args.max_frames else info["n_frames"]
    gt = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=info["n_frames"])

    usar_kalman = not args.sin_kalman
    sufijo_kf = "_kalman" if usar_kalman else ""
    etiqueta_run = f"{args.metodo}_{args.tracker}{sufijo_kf}"
    ruta_video_out = None if args.sin_video else config.OUT_VIDEOS / f"demo_etapa6_{etiqueta_run}.mp4"
    print(
        f"Iniciando pipeline (metodo={args.metodo}, base={args.detector_base}, "
        f"tracker={args.tracker}, kalman={usar_kalman}, cada={args.cada}, "
        f"redetect_cada={args.redetect_cada}, max_sin_med={args.max_frames_sin_medicion}, hilos={args.hilos})..."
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
        usar_kalman=usar_kalman,
        max_frames_sin_medicion=args.max_frames_sin_medicion,
        min_hits_confirmacion=args.min_hits_confirmacion,
        iou_asoc=args.iou_asoc,
    )

    config.OUT_TELEMETRY.mkdir(parents=True, exist_ok=True)
    ruta_csv = config.OUT_TELEMETRY / f"telemetria_etapa6_{etiqueta_run}.csv"
    df_tel.to_csv(ruta_csv, index=False)

    cada_consolidacion = 1 if (args.tracker != "ninguno" or usar_kalman) else args.cada
    intervalos = consolidar_intervalos(df_tel, fps=fps, cada=cada_consolidacion)
    ruta_int_csv = config.OUT_TELEMETRY / f"intervalos_etapa6_{etiqueta_run}.csv"
    intervalos.to_csv(ruta_int_csv, index=False)

    resumen_exp = resumir_exposicion_y_area(
        df_tel,
        total_frames_video=n_eval,
        fps=fps,
        cada=cada_consolidacion,
        ancho_frame=ancho,
        alto_frame=alto,
    )
    ruta_res_csv = config.OUT_TELEMETRY / f"resumen_exposicion_etapa6_{etiqueta_run}.csv"
    resumen_exp.to_csv(ruta_res_csv, index=False)

    comparacion = comparar_con_ground_truth(intervalos, gt)

    print(
        f"\n=== Resumen Etapa 6 [{etiqueta_run}] "
        f"({stats['tiempo_total_s']} s | {stats['fps_efectivos']} fps efectivos) ==="
    )
    print(
        f"Registros totales: {len(df_tel)} (medidos={stats['frames_medidos']}, "
        f"seguidos={stats['frames_seguidos']}, predichos={stats['frames_predichos']}) | "
        f"Intervalos consolidados: {len(intervalos)}"
    )

    print("\n--- Tabla de exposición y porcentaje de área en pantalla por marca ---")
    print(resumen_exp.to_string(index=False))

    print("\n--- Tiempo medido vs Tiempo real (Ground Truth) ---")
    if comparacion.empty:
        print("Sin detecciones consolidadas.")
    else:
        print(comparacion.to_string(index=False))

    print(f"\nTelemetría guardada en: {ruta_csv}")
    print(f"Intervalos guardados en: {ruta_int_csv}")
    print(f"Resumen exposición/área guardado en: {ruta_res_csv}")
    if ruta_video_out:
        print(f"Video demo guardado en: {ruta_video_out}")


if __name__ == "__main__":
    main()