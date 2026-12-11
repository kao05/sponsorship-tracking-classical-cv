"""Consolida los bloques procesados en paralelo (tolerando bloques faltantes),
unifica el CSV global y el video MP4, y genera la línea de tiempo comparativa
Ground Truth vs. Sistema.

Uso:
  python scripts/consolidar_y_graficar.py
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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


def _unir_videos_disponibles(rutas_mp4: list[Path], ruta_salida: Path) -> bool:
    """Concatena los bloques MP4 disponibles sin recodificar (-c copy)."""
    validos = [p for p in rutas_mp4 if p.exists() and p.stat().st_size > 1024]
    if not validos:
        return False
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
        return True
    finally:
        lista_txt.unlink(missing_ok=True)


def graficar_linea_tiempo(
    intervalos_sys: pd.DataFrame,
    gt_validos: pd.DataFrame,
    duracion_s: float,
    ruta_salida: Path,
    etiqueta_modelo: str = "etapa6_hibrido_csrt_kalman",
    x_max_s: float | None = None,
) -> None:
    """Genera la línea de tiempo horizontal Ground Truth vs. Sistema por marca y superficie."""
    filas_y = [
        ("fcb", "escena", "FCB\n(Escena)"),
        ("fcb", "rotulo", "FCB\n(Rótulo)"),
        ("spotify", "escena", "Spotify\n(Escena)"),
        ("spotify", "rotulo", "Spotify\n(Rótulo)"),
        ("nike", "escena", "Nike\n(Escena)"),
        ("nike", "rotulo", "Nike\n(Rótulo)"),
    ]

    colores_marca = {
        "fcb": "#3182bd",
        "spotify": "#4daf4a",
        "nike": "#ff8c24",
    }
    color_gt = "#3f4551"

    fig, ax = plt.subplots(figsize=(15.5, 7.2), dpi=200)

    n_filas = len(filas_y)
    for idx, (marca, sup, _) in enumerate(filas_y):
        y_pos = n_filas - 1 - idx

        # Barras de Ground Truth (mitad superior de la fila)
        gt_sub = gt_validos[
            (gt_validos["marca"] == marca) & (gt_validos["superficie"] == sup)
        ]
        rangos_gt = [
            (float(r.inicio_s), max(0.04, float(r.fin_s) - float(r.inicio_s)))
            for _, r in gt_sub.iterrows()
        ]
        if rangos_gt:
            ax.broken_barh(
                rangos_gt,
                (y_pos + 0.03, 0.30),
                facecolors=color_gt,
                edgecolors="none",
            )

        # Barras del Sistema (mitad inferior de la fila)
        sys_sub = intervalos_sys[
            (intervalos_sys["marca"] == marca) & (intervalos_sys["superficie"] == sup)
        ]
        rangos_sys = [
            (float(r.inicio_s), max(0.04, float(r.fin_s) - float(r.inicio_s)))
            for _, r in sys_sub.iterrows()
        ]
        if rangos_sys:
            ax.broken_barh(
                rangos_sys,
                (y_pos - 0.33, 0.30),
                facecolors=colores_marca[marca],
                edgecolors="none",
            )

    ax.set_yticks([n_filas - 1 - i for i in range(n_filas)])
    ax.set_yticklabels([lbl for _, _, lbl in filas_y], fontweight="bold", fontsize=10)
    ax.set_ylim(-0.65, n_filas - 0.35)

    limite_x = float(x_max_s) if x_max_s is not None else float(duracion_s)
    ax.set_xlim(0.0, limite_x)
    ax.set_xlabel("Tiempo en el video (segundos)", fontsize=11)
    ax.set_title(
        f"Línea de tiempo de exposición: Ground Truth vs. Sistema ({etiqueta_modelo})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    ax.grid(axis="x", linestyle="--", color="#cccccc", alpha=0.7)
    ax.grid(axis="y", linestyle="-", color="#dddddd", alpha=0.8)
    ax.set_axisbelow(True)

    leyenda = [
        Patch(facecolor=color_gt, label="Ground Truth (Anotación manual)"),
        Patch(facecolor=colores_marca["fcb"], label="Sistema — FC Barcelona"),
        Patch(facecolor=colores_marca["spotify"], label="Sistema — Spotify"),
        Patch(facecolor=colores_marca["nike"], label="Sistema — Nike"),
    ]
    ax.legend(handles=leyenda, loc="upper right", framealpha=0.92, fontsize=9.5)

    plt.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dir-chunks",
        type=Path,
        default=config.OUT_TELEMETRY / "chunks_hibrido_csrt_kalman",
    )
    ap.add_argument(
        "--video",
        type=Path,
        default=config.PROCESSED_DIR / "VideoTarget.mp4",
    )
    ap.add_argument("--total-bloques", type=int, default=16)
    ap.add_argument("--etiqueta", type=str, default="etapa6_hibrido_csrt_kalman")
    args = ap.parse_args()

    info = info_video(args.video)
    fps = float(info.get("fps", config.TARGET_FPS))
    ancho = int(info.get("ancho", config.REF_WIDTH))
    alto = int(info.get("alto", config.REF_HEIGHT))
    n_total = int(info["n_frames"])
    duracion_s = n_total / fps

    gt = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=n_total)

    csvs = sorted(args.dir_chunks.glob("bloque_*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No se encontraron archivos bloque_*.csv en {args.dir_chunks}")

    indices_presentes = set()
    dfs = []
    for p_csv in csvs:
        m = re.search(r"bloque_(\d+)\.csv$", p_csv.name)
        if m:
            indices_presentes.add(int(m.group(1)))
        if p_csv.stat().st_size > 0:
            df_b = pd.read_csv(p_csv)
            if not df_b.empty:
                dfs.append(df_b)

    faltantes = sorted(set(range(args.total_bloques)) - indices_presentes)
    print(f"Bloques consolidados: {len(indices_presentes)}/{args.total_bloques}")
    if faltantes:
        print(f"Bloques ausentes (omitidos): {faltantes}")

    if dfs:
        df_tel = pd.concat(dfs, ignore_index=True)
        df_tel = df_tel.sort_values(["frame_id", "sponsor", "track_id"]).reset_index(drop=True)
    else:
        df_tel = construir_telemetria([], ancho_frame=ancho, alto_frame=alto)

    config.OUT_TELEMETRY.mkdir(parents=True, exist_ok=True)
    ruta_csv = config.OUT_TELEMETRY / f"telemetria_{args.etiqueta}.csv"
    df_tel.to_csv(ruta_csv, index=False)

    intervalos = consolidar_intervalos(df_tel, fps=fps, cada=1)
    ruta_int = config.OUT_TELEMETRY / f"intervalos_{args.etiqueta}.csv"
    intervalos.to_csv(ruta_int, index=False)

    resumen = resumir_exposicion_y_area(
        df_tel,
        total_frames_video=n_total,
        fps=fps,
        cada=1,
        ancho_frame=ancho,
        alto_frame=alto,
    )
    ruta_res = config.OUT_TELEMETRY / f"resumen_exposicion_{args.etiqueta}.csv"
    resumen.to_csv(ruta_res, index=False)

    comparacion = comparar_con_ground_truth(intervalos, gt)

    print(f"\nRegistros totales unificados: {len(df_tel)} | Intervalos válidos: {len(intervalos)}")
    print("\n--- Resumen de exposición y porcentaje de área en pantalla ---")
    print(resumen.to_string(index=False))

    print("\n--- Tiempo medido vs Tiempo real (Ground Truth) ---")
    if comparacion.empty:
        print("Sin detecciones consolidadas.")
    else:
        print(comparacion.to_string(index=False))

    # Unir los videos MP4 disponibles (15 de 16 bloques)
    mp4s = sorted(args.dir_chunks.glob("bloque_*.mp4"))
    ruta_video_out = config.OUT_VIDEOS / f"demo_{args.etiqueta}.mp4"
    if _unir_videos_disponibles(mp4s, ruta_video_out):
        print(f"\nVideo consolidado guardado en: {ruta_video_out}")

    # Gráfica completa (todo el partido) y gráfica de detalle (0..152 s)
    ruta_fig_full = config.OUT_FIGURES / f"timeline_exposicion_{args.etiqueta}_completo.png"
    graficar_linea_tiempo(
        intervalos_sys=intervalos,
        gt_validos=gt.validos,
        duracion_s=duracion_s,
        ruta_salida=ruta_fig_full,
        etiqueta_modelo=args.etiqueta,
    )

    ruta_fig_zoom = config.OUT_FIGURES / f"timeline_exposicion_{args.etiqueta}_0_152s.png"
    graficar_linea_tiempo(
        intervalos_sys=intervalos,
        gt_validos=gt.validos,
        duracion_s=duracion_s,
        ruta_salida=ruta_fig_zoom,
        etiqueta_modelo=args.etiqueta,
        x_max_s=152.0,
    )

    print(f"Gráfica completa guardada en: {ruta_fig_full}")
    print(f"Gráfica 0-152s guardada en: {ruta_fig_zoom}")


if __name__ == "__main__":
    main()