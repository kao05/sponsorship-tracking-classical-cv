"""Ejecuta en paralelo por segmentos el pipeline completo de Sponsor Tracking (Etapa 6).

Divide el video en bloques independientes con FFmpeg (-c copy), los procesa en paralelo
liberando la memoria RAM al terminar cada bloque (max_tasks_per_child=1) y exporta
telemetría, intervalos, resumen de exposición y video H.264 completos.

Uso recomendado para máxima velocidad con CSRT en PC dedicada:
  python scripts/run_pipeline_paralelo.py --metodo hibrido --tracker csrt --cada 10 --workers 4 --chunks 16 --hilos-worker 2
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import pandas as pd

from sponsortrack import config
from sponsortrack.ingestion.video_io import info_video, ffmpeg_exe
from sponsortrack.evaluation.ground_truth import cargar_ground_truth
from sponsortrack.analytics.telemetry import (
    comparar_con_ground_truth,
    consolidar_intervalos,
    construir_telemetria,
    resumir_exposicion_y_area,
)
from sponsortrack.pipeline import ejecutar_pipeline_base


def _dividir_video_segmentos(
    ruta_video: Path, dir_chunks: Path, n_chunks: int, fps: float, n_frames: int
) -> list[dict]:
    """Divide el video en segmentos MP4 sin recodificar (-c copy) y calcula offsets exactos."""
    dir_chunks.mkdir(parents=True, exist_ok=True)
    patron = dir_chunks / "src_seg_%03d.mp4"
    manifest_path = dir_chunks / "manifest.json"
    existentes = sorted(dir_chunks.glob("src_seg_*.mp4"))

    recrear = True
    if existentes and manifest_path.exists():
        try:
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            if int(meta.get("n_chunks_solicitados", -1)) == int(n_chunks):
                recrear = False
        except Exception:
            recrear = True

    if recrear:
        for viejo in existentes:
            viejo.unlink(missing_ok=True)
        duracion_total = n_frames / float(fps)
        puntos_corte = [
            f"{(duracion_total * i / n_chunks):.3f}"
            for i in range(1, n_chunks)
        ]
        cmd = [
            ffmpeg_exe(),
            "-y",
            "-i",
            str(ruta_video),
            "-c",
            "copy",
            "-map",
            "0:v:0",
            "-f",
            "segment",
            "-segment_times",
            ",".join(puntos_corte),
            "-reset_timestamps",
            "1",
            str(patron),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        existentes = sorted(dir_chunks.glob("src_seg_*.mp4"))
        manifest_path.write_text(
            json.dumps({"n_chunks_solicitados": int(n_chunks), "n_segmentos_reales": len(existentes)}),
            encoding="utf-8",
        )

    segmentos = []
    offset_f = 0
    for idx_seg, ruta_seg in enumerate(existentes):
        inf_s = info_video(ruta_seg)
        nf_seg = int(inf_s["n_frames"])
        segmentos.append(
            {
                "bloque_id": idx_seg,
                "ruta_seg": str(ruta_seg),
                "offset_f": offset_f,
                "n_frames": nf_seg,
            }
        )
        offset_f += nf_seg
    return segmentos


def _desplazar_gt(gt, offset_f: int, n_frames_seg: int):
    """Ajusta los intervalos del Ground Truth al rango local [0, n_frames_seg) del bloque."""
    if gt is None:
        return None
    df_i = gt.intervalos.copy()
    fin_global = offset_f + n_frames_seg
    df_i = df_i[(df_i["fin_f"] > offset_f) & (df_i["inicio_f"] < fin_global)].copy()
    df_i["inicio_f"] = (df_i["inicio_f"] - offset_f).clip(lower=0, upper=n_frames_seg)
    df_i["fin_f"] = (df_i["fin_f"] - offset_f).clip(lower=0, upper=n_frames_seg)
    if dataclasses.is_dataclass(gt):
        return dataclasses.replace(gt, intervalos=df_i)
    gt_copia = copy.copy(gt)
    gt_copia.intervalos = df_i
    return gt_copia


def _procesar_chunk_worker(tarea: dict) -> dict:
    """Procesa un segmento independiente con ejecutar_pipeline_base y guarda checkpoint."""
    cv2.setNumThreads(int(tarea["hilos_worker"]))

    max_escala = tarea.get("max_escala_csrt")
    if max_escala is not None and hasattr(config, "TRACKER_MAX_ESCALA_REL"):
        config.TRACKER_MAX_ESCALA_REL = float(max_escala)

    bloque_id = int(tarea["bloque_id"])
    n_bloques = int(tarea["n_bloques"])
    offset_f = int(tarea["offset_f"])
    n_frames_seg = int(tarea["n_frames"])
    fps = float(tarea["fps"])
    ruta_seg = Path(tarea["ruta_seg"])
    ruta_csv_out = Path(tarea["ruta_csv_out"])
    ruta_mp4_out = Path(tarea["ruta_mp4_out"]) if tarea["ruta_mp4_out"] else None

    if tarea["reanudar"] and ruta_csv_out.exists():
        video_ok = (ruta_mp4_out is None) or (
            ruta_mp4_out.exists() and ruta_mp4_out.stat().st_size > 1024
        )
        if video_ok:
            print(
                f"  [Bloque {bloque_id + 1}/{n_bloques}] Checkpoint reutilizado "
                f"(frames {offset_f}..{offset_f + n_frames_seg}).",
                flush=True,
            )
            return {
                "bloque_id": bloque_id,
                "ruta_csv": str(ruta_csv_out),
                "ruta_mp4": str(ruta_mp4_out) if ruta_mp4_out else None,
                "stats": {"frames_medidos": 0, "frames_seguidos": 0, "frames_predichos": 0},
                "tiempo_s": 0.0,
                "desde_cache": True,
            }

    gt_full = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=int(tarea["total_video"]))
    gt_local = _desplazar_gt(gt_full, offset_f=offset_f, n_frames_seg=n_frames_seg)

    print(
        f"  [Bloque {bloque_id + 1}/{n_bloques}] Iniciando "
        f"({n_frames_seg} cuadros, offset={offset_f})...",
        flush=True,
    )
    t0 = time.perf_counter()

    df_seg, stats_seg = ejecutar_pipeline_base(
        ruta_video=ruta_seg,
        gt=gt_local,
        cada=int(tarea["cada"]),
        anchos=tarea["anchos"],
        contraste=tarea["contraste"],
        ruta_video_salida=ruta_mp4_out,
        max_frames=None,
        metodo=tarea["metodo"],
        detector_base=tarea["detector_base"],
        tipo_tracker=tarea["tracker"],
        redetect_cada=int(tarea["redetect_cada"]),
        usar_kalman=bool(tarea["usar_kalman"]),
        max_frames_sin_medicion=int(tarea["max_sin_med"]),
        min_hits_confirmacion=int(tarea["min_hits"]),
        iou_asoc=float(tarea["iou_asoc"]),
    )

    if not df_seg.empty:
        df_seg["frame_id"] = df_seg["frame_id"].astype(int) + offset_f
        df_seg["timestamp"] = (df_seg["frame_id"] / fps).round(3)
        df_seg["track_id"] = df_seg["track_id"].apply(lambda tid: f"b{bloque_id}_{tid}")

    ruta_csv_out.parent.mkdir(parents=True, exist_ok=True)
    df_seg.to_csv(ruta_csv_out, index=False)
    dt = round(time.perf_counter() - t0, 2)

    return {
        "bloque_id": bloque_id,
        "ruta_csv": str(ruta_csv_out),
        "ruta_mp4": str(ruta_mp4_out) if ruta_mp4_out else None,
        "stats": stats_seg,
        "tiempo_s": dt,
        "desde_cache": False,
    }


def _concatenar_mp4_sin_recodificar(rutas_mp4: list[Path], ruta_salida: Path) -> None:
    """Une los segmentos H.264 ya renderizados en un único archivo MP4 final."""
    validos = [p for p in rutas_mp4 if p.exists() and p.stat().st_size > 1024]
    if not validos:
        return
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    lista_txt = ruta_salida.with_name(f"{ruta_salida.stem}_concat.txt")
    with open(lista_txt, "w", encoding="utf-8") as f:
        for p in validos:
            f.write(f"file '{p.resolve().as_posix()}'\n")
    try:
        subprocess.run(
            [
                ffmpeg_exe(),
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(lista_txt),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(ruta_salida),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        lista_txt.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=config.PROCESSED_DIR / "VideoTarget.mp4")
    ap.add_argument("--metodo", type=str, default="hibrido", choices=config.METODOS_DETECCION)
    ap.add_argument("--detector-base", type=str, default=config.HIBRIDO_DETECTOR_BASE, choices=config.DETECTORES_DISPONIBLES)
    ap.add_argument("--tracker", type=str, default="csrt", choices=(*config.TRACKERS_DISPONIBLES, "ninguno"))
    ap.add_argument("--cada", type=int, default=10, help="Intervalo de búsqueda en modo BUSCAR (default: 10)")
    ap.add_argument("--redetect-cada", type=int, default=config.TRACKING_REDETECT_INTERVAL)
    ap.add_argument("--sin-kalman", action="store_true")
    ap.add_argument("--max-frames-sin-medicion", type=int, default=config.KALMAN_MAX_FRAMES_SIN_MEDICION)
    ap.add_argument("--min-hits-confirmacion", type=int, default=config.KALMAN_MIN_HITS_CONFIRMACION)
    ap.add_argument("--iou-asoc", type=float, default=config.ASSOC_IOU_MIN)
    ap.add_argument("--max-escala-csrt", type=float, default=1.65, help="Tope de escala relativa para frenar deriva de CSRT (default: 1.65)")
    ap.add_argument("--anchos", type=int, nargs="+", default=[config.SIFT_LOGO_WIDTH])
    ap.add_argument("--contraste", type=float, default=None)
    ap.add_argument("--workers", type=int, default=4, help="Procesos simultáneos en CPU (default: 4)")
    ap.add_argument("--chunks", type=int, default=16, help="Bloques independientes del video (default: 16)")
    ap.add_argument("--hilos-worker", type=int, default=2, help="Hilos OpenCV por proceso (default: 2)")
    ap.add_argument("--sin-video", action="store_true", help="No renderizar el video MP4 de salida")
    ap.add_argument("--sin-reanudar", action="store_true", help="Ignorar checkpoints previos y recalcular todo")
    args = ap.parse_args()

    info = info_video(args.video)
    fps = float(info.get("fps", config.TARGET_FPS))
    ancho = int(info.get("ancho", config.REF_WIDTH))
    alto = int(info.get("alto", config.REF_HEIGHT))
    n_total = int(info["n_frames"])
    gt = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=n_total)

    usar_kalman = not args.sin_kalman
    sufijo_kf = "_kalman" if usar_kalman else ""
    etiqueta_run = f"{args.metodo}_{args.tracker}{sufijo_kf}"

    dir_base_chunks = config.OUT_TELEMETRY / f"chunks_{etiqueta_run}"
    dir_src_segs = config.OUT_TELEMETRY / f"src_segmentos_{args.chunks}"

    print(f"Preparando {args.chunks} segmentos de video con FFmpeg (-c copy)...", flush=True)
    segmentos = _dividir_video_segmentos(
        ruta_video=args.video,
        dir_chunks=dir_src_segs,
        n_chunks=args.chunks,
        fps=fps,
        n_frames=n_total,
    )
    n_bloques = len(segmentos)

    tareas = []
    for seg in segmentos:
        b = seg["bloque_id"]
        tareas.append(
            {
                "bloque_id": b,
                "n_bloques": n_bloques,
                "offset_f": seg["offset_f"],
                "n_frames": seg["n_frames"],
                "total_video": n_total,
                "fps": fps,
                "ruta_seg": seg["ruta_seg"],
                "ruta_csv_out": str(dir_base_chunks / f"bloque_{b:02d}.csv"),
                "ruta_mp4_out": None if args.sin_video else str(dir_base_chunks / f"bloque_{b:02d}.mp4"),
                "metodo": args.metodo,
                "detector_base": args.detector_base,
                "tracker": args.tracker,
                "usar_kalman": usar_kalman,
                "cada": args.cada,
                "redetect_cada": args.redetect_cada,
                "max_sin_med": args.max_frames_sin_medicion,
                "min_hits": args.min_hits_confirmacion,
                "iou_asoc": args.iou_asoc,
                "max_escala_csrt": args.max_escala_csrt,
                "anchos": args.anchos,
                "contraste": args.contraste,
                "hilos_worker": args.hilos_worker,
                "reanudar": not args.sin_reanudar,
            }
        )

    print(
        f"Iniciando pipeline paralelo [{etiqueta_run}] sobre {n_total} cuadros en {n_bloques} bloques "
        f"(workers={args.workers}, hilos/worker={args.hilos_worker}, cada={args.cada}, max_escala={args.max_escala_csrt})...",
        flush=True,
    )
    t_inicio = time.perf_counter()

    resultados = []
    completados = 0
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        futuros = {pool.submit(_procesar_chunk_worker, t): t["bloque_id"] for t in tareas}
        for fut in as_completed(futuros):
            res = fut.result()
            resultados.append(res)
            completados += 1
            msg_t = "checkpoint" if res["desde_cache"] else f"{res['tiempo_s']} s"
            print(
                f"-> [{completados}/{n_bloques}] Bloque {res['bloque_id'] + 1} completado ({msg_t}).",
                flush=True,
            )

    resultados.sort(key=lambda r: r["bloque_id"])

    dfs = []
    for r in resultados:
        p_csv = Path(r["ruta_csv"])
        if p_csv.exists() and p_csv.stat().st_size > 0:
            df_b = pd.read_csv(p_csv)
            if not df_b.empty:
                dfs.append(df_b)

    if dfs:
        df_tel = pd.concat(dfs, ignore_index=True)
        df_tel = df_tel.sort_values(["frame_id", "sponsor", "track_id"]).reset_index(drop=True)
    else:
        df_tel = construir_telemetria([], ancho_frame=ancho, alto_frame=alto)

    config.OUT_TELEMETRY.mkdir(parents=True, exist_ok=True)
    ruta_csv = config.OUT_TELEMETRY / f"telemetria_etapa6_{etiqueta_run}.csv"
    df_tel.to_csv(ruta_csv, index=False)

    cada_consolidacion = 1 if (args.tracker != "ninguno" or usar_kalman) else args.cada
    intervalos = consolidar_intervalos(df_tel, fps=fps, cada=cada_consolidacion)
    ruta_int_csv = config.OUT_TELEMETRY / f"intervalos_etapa6_{etiqueta_run}.csv"
    intervalos.to_csv(ruta_int_csv, index=False)

    resumen_exp = resumir_exposicion_y_area(
        df_tel,
        total_frames_video=n_total,
        fps=fps,
        cada=cada_consolidacion,
        ancho_frame=ancho,
        alto_frame=alto,
    )
    ruta_res_csv = config.OUT_TELEMETRY / f"resumen_exposicion_etapa6_{etiqueta_run}.csv"
    resumen_exp.to_csv(ruta_res_csv, index=False)

    ruta_video_out = None
    if not args.sin_video:
        ruta_video_out = config.OUT_VIDEOS / f"demo_etapa6_{etiqueta_run}.mp4"
        print("Uniendo segmentos de video en el archivo H.264 final...", flush=True)
        rutas_mp4 = [Path(r["ruta_mp4"]) for r in resultados if r["ruta_mp4"]]
        _concatenar_mp4_sin_recodificar(rutas_mp4, ruta_video_out)

    dt_wall = max(1e-6, time.perf_counter() - t_inicio)
    comparacion = comparar_con_ground_truth(intervalos, gt)

    print(
        f"\n=== Resumen Paralelo Etapa 6 [{etiqueta_run}] "
        f"({dt_wall:.2f} s reloj | {n_total / dt_wall:.2f} fps globales) ==="
    )
    print(f"Registros totales: {len(df_tel)} | Intervalos consolidados: {len(intervalos)}")
    print("\n--- Tabla de exposición y porcentaje de área en pantalla por marca ---")
    print(resumen_exp.to_string(index=False))

    print("\n--- Tiempo medido vs Tiempo real (Ground Truth) ---")
    if comparacion.empty:
        print("Sin detecciones consolidadas.")
    else:
        print(comparacion.to_string(index=False))

    print(f"\nTelemetría completa guardada en: {ruta_csv}")
    print(f"Intervalos guardados en: {ruta_int_csv}")
    print(f"Resumen exposición/área guardado en: {ruta_res_csv}")
    if ruta_video_out:
        print(f"Video completo guardado en: {ruta_video_out}")


if __name__ == "__main__":
    main()