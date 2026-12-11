"""Evaluación cuantitativa, benchmark comparativo y generación de gráficas finales (Etapa 7).

Uso:
    python scripts/evaluate.py --max-frames 3800
    python scripts/evaluate.py --max-frames 3800 --run-benchmark --bench-frames 300
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from sponsortrack import config
from sponsortrack.analytics.telemetry import (
    consolidar_intervalos,
    resumir_exposicion_y_area,
)
from sponsortrack.evaluation.benchmark import (
    CONFIGURACIONES_BENCHMARK_DEFAULT,
    ejecutar_suite_benchmark,
    perfilar_deteccion_pura,
)
from sponsortrack.evaluation.ground_truth import cargar_ground_truth
from sponsortrack.evaluation.metrics import (
    acotar_ground_truth,
    evaluar_telemetria_completa,
)
from sponsortrack.ingestion.video_io import info_video

COLORES_MARCA_HEX = {
    "fcb": "#1f77b4",
    "spotify": "#2ca02c",
    "nike": "#ff7f0e",
}

NOMBRES_MARCA = {
    "fcb": "FC Barcelona",
    "spotify": "Spotify",
    "nike": "Nike",
}


def _inferir_paso_cada(df_tel: pd.DataFrame, cada_arg: int | None) -> int:
    """Infiere el paso de muestreo 'cada' si no fue especificado explícitamente."""
    if cada_arg is not None and cada_arg > 0:
        return int(cada_arg)
    if df_tel is None or df_tel.empty:
        return 1
    if "estado" in df_tel.columns:
        estados = set(df_tel["estado"].astype(str).str.lower().unique())
        if "seguido" in estados or "predicho" in estados:
            return 1
    frames = sorted(int(f) for f in pd.to_numeric(df_tel["frame_id"], errors="coerce").dropna().unique())
    if len(frames) >= 2:
        diffs = np.diff(frames)
        diffs_pos = diffs[diffs > 0]
        if len(diffs_pos) > 0:
            paso_min = int(np.min(diffs_pos))
            if paso_min > 1:
                return paso_min
    return 1


def _descubrir_archivos_telemetria(telemetry_dir: Path, archivos_cli: list[str] | None) -> list[Path]:
    """Localiza los CSV de telemetría a evaluar ordenando primero la ejecución principal."""
    if archivos_cli:
        rutas = []
        for item in archivos_cli:
            p = Path(item)
            if not p.exists():
                p = telemetry_dir / item
            if not p.exists():
                raise FileNotFoundError(f"No se encontró el archivo de telemetría: {item}")
            rutas.append(p)
        return rutas

    if not telemetry_dir.exists():
        return []

    encontrados = sorted(telemetry_dir.glob("telemetria_*.csv"))
    # Priorizar telemetria_etapa6_hibrido_csrt_kalman.csv si está presente
    encontrados.sort(
        key=lambda p: (
            0 if "etapa6_hibrido_csrt_kalman" in p.name else 1,
            p.name,
        )
    )
    return encontrados


def _nombre_corto_ejecucion(ruta_csv: Path) -> str:
    """Extrae una etiqueta limpia del nombre de archivo telemetria_<nombre>.csv."""
    stem = ruta_csv.stem
    if stem.startswith("telemetria_"):
        return stem[len("telemetria_"):]
    return stem


def _graficar_linea_tiempo(
    df_tel: pd.DataFrame,
    gt,
    ruta_salida: Path,
    titulo_extra: str = "",
    fps: float = config.TARGET_FPS,
    cada: int = 1,
    max_frames: int | None = None,
    n_frames_video: int = 3800,
):
    """Exporta diagrama de Gantt comparando intervalos reales (GT) vs. detectados por superficie."""
    validos_gt, _ = acotar_ground_truth(gt, max_frames=max_frames, fps=fps)
    ints_pred = consolidar_intervalos(df_tel, fps=fps, cada=cada)
    if max_frames is not None and not ints_pred.empty:
        t_lim = float(max_frames) / float(fps)
        ints_pred = ints_pred[ints_pred["inicio_s"] < t_lim].copy()
        ints_pred["fin_s"] = ints_pred["fin_s"].clip(upper=t_lim)

    filas_ejes = [
        ("fcb", "escena", "FCB\n(Escena)"),
        ("fcb", "rotulo", "FCB\n(Rótulo)"),
        ("spotify", "escena", "Spotify\n(Escena)"),
        ("spotify", "rotulo", "Spotify\n(Rótulo)"),
        ("nike", "escena", "Nike\n(Escena)"),
        ("nike", "rotulo", "Nike\n(Rótulo)"),
    ]

    t_max_s = (
        float(max_frames) / float(fps)
        if max_frames is not None
        else float(n_frames_video) / float(fps)
    )

    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=160)
    y_positions = np.arange(len(filas_ejes))[::-1]

    for y_pos, (marca, sup, _) in zip(y_positions, filas_ejes):
        color = COLORES_MARCA_HEX.get(marca, "#333333")
        # Franja base sutil
        ax.axhline(y_pos, color="#e6e6e6", linewidth=0.8, zorder=0)

        # Barras superiores: Ground Truth
        gt_sub = (
            validos_gt[(validos_gt["marca"] == marca) & (validos_gt["superficie"] == sup)]
            if not validos_gt.empty
            else pd.DataFrame()
        )
        if not gt_sub.empty:
            rangos_gt = [
                (float(r.inicio_s), max(0.15, float(r.fin_s) - float(r.inicio_s)))
                for r in gt_sub.itertuples(index=False)
            ]
            ax.broken_barh(
                rangos_gt,
                (y_pos + 0.06, 0.30),
                facecolors="#2b2d42",
                edgecolors="none",
                alpha=0.88,
            )

        # Barras inferiores: Sistema detectado/rastreado
        pred_sub = (
            ints_pred[(ints_pred["marca"] == marca) & (ints_pred["superficie"] == sup)]
            if not ints_pred.empty
            else pd.DataFrame()
        )
        if not pred_sub.empty:
            rangos_pred = [
                (float(r.inicio_s), max(0.15, float(r.fin_s) - float(r.inicio_s)))
                for r in pred_sub.itertuples(index=False)
            ]
            ax.broken_barh(
                rangos_pred,
                (y_pos - 0.34, 0.30),
                facecolors=color,
                edgecolors="none",
                alpha=0.85,
            )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([etq for _, _, etq in filas_ejes], fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, max(1.0, t_max_s))
    ax.set_xlabel("Tiempo en el video (segundos)", fontsize=10.5)
    titulo = "Línea de tiempo de exposición: Ground Truth vs. Sistema"
    if titulo_extra:
        titulo += f" ({titulo_extra})"
    ax.set_title(titulo, fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.45)

    leyenda = [
        Patch(facecolor="#2b2d42", alpha=0.88, label="Ground Truth (Anotación manual)"),
        Patch(facecolor="#1f77b4", alpha=0.85, label="Sistema — FC Barcelona"),
        Patch(facecolor="#2ca02c", alpha=0.85, label="Sistema — Spotify"),
        Patch(facecolor="#ff7f0e", alpha=0.85, label="Sistema — Nike"),
    ]
    ax.legend(handles=leyenda, loc="upper right", frameon=True, fontsize=8.8)

    plt.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida)
    plt.close(fig)


def _graficar_tiempo_real_vs_medido(
    tabla_temporal: pd.DataFrame,
    ruta_salida: Path,
    titulo_extra: str = "",
):
    """Exporta gráfica de barras agrupadas comparando segundos reales vs. segundos medidos."""
    sub = tabla_temporal[
        (tabla_temporal["marca"] != "global")
        & (tabla_temporal["superficie"].isin(("escena", "rotulo")))
    ].copy()
    sub["etiqueta"] = sub.apply(
        lambda r: f"{NOMBRES_MARCA.get(r['marca'], r['marca'].upper())}\n({r['superficie']})",
        axis=1,
    )

    x = np.arange(len(sub))
    ancho = 0.36

    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=160)
    b_real = ax.bar(
        x - ancho / 2,
        sub["tiempo_real_s"],
        width=ancho,
        label="Tiempo real (Ground Truth)",
        color="#2b2d42",
        alpha=0.90,
    )
    b_med = ax.bar(
        x + ancho / 2,
        sub["tiempo_medido_s"],
        width=ancho,
        label="Tiempo medido (Sistema)",
        color="#1f77b4",
        alpha=0.88,
    )

    for bar in b_real:
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}s",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#2b2d42",
        )

    for bar, err in zip(b_med, sub["error_abs_s"]):
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}s\n(Δ={err:.1f}s)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#0b4f8a",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(sub["etiqueta"], fontsize=9.2)
    ax.set_ylabel("Tiempo de exposición acumulado (s)", fontsize=10.5)
    y_max = max(5.0, float(max(sub["tiempo_real_s"].max(), sub["tiempo_medido_s"].max())) * 1.22)
    ax.set_ylim(0, y_max)
    titulo = "Comparativa de tiempo de exposición: Real vs. Medido"
    if titulo_extra:
        titulo += f" ({titulo_extra})"
    ax.set_title(titulo, fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, fontsize=9.5)

    plt.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida)
    plt.close(fig)


def _graficar_area_y_estados(
    df_tel: pd.DataFrame,
    ruta_salida: Path,
    titulo_extra: str = "",
    fps: float = config.TARGET_FPS,
    max_frames: int | None = None,
    n_frames_video: int = 3800,
):
    """Genera panel doble: evolución de área en pantalla (%) y composición de estados por marca."""
    sub = df_tel.copy() if df_tel is not None else pd.DataFrame()
    if max_frames is not None and not sub.empty:
        sub = sub[(sub["frame_id"] >= 0) & (sub["frame_id"] < int(max_frames))].copy()

    t_max_s = (
        float(max_frames) / float(fps)
        if max_frames is not None
        else float(n_frames_video) / float(fps)
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 5.2), dpi=160, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    # Panel izquierdo: Serie temporal de área ocupada (%) por marca (recortada a 15% visual con anotación)
    hay_datos = False
    max_real_obs = 0.0
    if not sub.empty:
        if "area_pct" not in sub.columns:
            sub["area_pct"] = (sub["area_px"].astype(float) / float(config.REF_WIDTH * config.REF_HEIGHT)) * 100.0
        for marca in config.MARCAS_EVALUADAS:
            gm = sub[sub["sponsor"] == marca]
            if gm.empty:
                continue
            hay_datos = True
            serie = gm.groupby("frame_id")["area_pct"].sum().clip(upper=100.0)
            max_real_obs = max(max_real_obs, float(serie.max()))
            tiempos = serie.index.astype(float) / float(fps)
            ax1.plot(
                tiempos,
                serie.values,
                label=NOMBRES_MARCA.get(marca, marca.upper()),
                color=COLORES_MARCA_HEX.get(marca, "#333333"),
                linewidth=1.15,
                alpha=0.88,
            )

    ax1.set_xlim(0, max(1.0, t_max_s))
    ax1.set_xlabel("Tiempo en el video (s)", fontsize=10)
    ax1.set_ylabel("Área ocupada en pantalla (%)", fontsize=10)
    ax1.set_title("Área ocupada en pantalla por patrocinador", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.45)
    if hay_datos:
        # Si hay deriva extrema > 15 %, limitar vista a 12 % para apreciar dinámica normal y anotar pico
        if max_real_obs > 15.0:
            ax1.set_ylim(0, 12.0)
            ax1.text(
                0.02,
                0.93,
                f"Nota: Pico máximo registrado = {max_real_obs:.1f}% (deriva de escala en movimiento rápido)",
                transform=ax1.transAxes,
                fontsize=8.2,
                color="#b02a37",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff3cd", edgecolor="#ffe69c"),
            )
        ax1.legend(frameon=True, fontsize=9)

    # Panel derecho: Distribución apilada de estados (medido / seguido / predicho) por marca
    marcas = list(config.MARCAS_EVALUADAS)
    conteos = {est: [] for est in ("medido", "seguido", "predicho")}
    for m in marcas:
        gm = sub[sub["sponsor"] == m] if not sub.empty else pd.DataFrame()
        for est in ("medido", "seguido", "predicho"):
            c = int((gm["estado"].astype(str).str.lower() == est).sum()) if not gm.empty else 0
            conteos[est].append(c)

    x = np.arange(len(marcas))
    colores_est = {
        "medido": "#198754",
        "seguido": "#0d6efd",
        "predicho": "#fd7e14",
    }
    bottom = np.zeros(len(marcas), dtype=float)
    for est in ("medido", "seguido", "predicho"):
        vals = np.array(conteos[est], dtype=float)
        ax2.bar(
            x,
            vals,
            bottom=bottom,
            width=0.52,
            label=est.capitalize(),
            color=colores_est[est],
            alpha=0.88,
        )
        bottom += vals

    ax2.set_xticks(x)
    ax2.set_xticklabels([NOMBRES_MARCA.get(m, m.upper()) for m in marcas], fontsize=9.5)
    ax2.set_ylabel("Registros por fotograma", fontsize=10)
    ax2.set_title("Origen cinemático de observaciones", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(frameon=True, fontsize=9)

    if titulo_extra:
        fig.suptitle(f"Visibilidad espacial y estabilidad temporal — {titulo_extra}", fontsize=12.5, fontweight="bold")

    plt.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida)
    plt.close(fig)


def _graficar_metricas_por_marca(
    tabla_temporal: pd.DataFrame,
    tabla_cajas: pd.DataFrame,
    ruta_salida: Path,
    titulo_extra: str = "",
):
    """Grafica Precisión, Recall y F1 tanto temporal (intervalos) como espacial (cajas)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)

    # Panel 1: Métricas temporales por marca (superficie = total)
    sub_t = tabla_temporal[
        (tabla_temporal["marca"].isin(config.MARCAS_EVALUADAS))
        & (tabla_temporal["superficie"] == "total")
    ].copy()
    x = np.arange(len(sub_t))
    w = 0.25
    ax1.bar(x - w, sub_t["precision_temporal"], width=w, label="Precisión", color="#0d6efd")
    ax1.bar(x, sub_t["recall_temporal"], width=w, label="Recall", color="#198754")
    ax1.bar(x + w, sub_t["f1_temporal"], width=w, label="F1-score", color="#6f42c1")
    ax1.set_xticks(x)
    ax1.set_xticklabels([NOMBRES_MARCA.get(m, m.upper()) for m in sub_t["marca"]], fontsize=9.5)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Puntuación (0 - 1)", fontsize=10)
    ax1.set_title("Métricas temporales por fotograma (vs. intervalos.csv)", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(frameon=True, fontsize=8.8)

    # Panel 2: Métricas espaciales en cajas anotadas (superficie = total)
    if tabla_cajas is not None and not tabla_cajas.empty:
        sub_c = tabla_cajas[
            (tabla_cajas["marca"].isin(config.MARCAS_EVALUADAS))
            & (tabla_cajas["superficie"] == "total")
        ].copy()
        xc = np.arange(len(sub_c))
        wc = 0.20
        ax2.bar(xc - 1.5 * wc, sub_c["precision"], width=wc, label="Precisión", color="#0d6efd")
        ax2.bar(xc - 0.5 * wc, sub_c["recall"], width=wc, label="Recall", color="#198754")
        ax2.bar(xc + 0.5 * wc, sub_c["f1"], width=wc, label="F1-score", color="#6f42c1")
        ax2.bar(xc + 1.5 * wc, sub_c["iou_medio_tp"], width=wc, label="IoU medio (TP)", color="#fd7e14")
        ax2.set_xticks(xc)
        ax2.set_xticklabels([NOMBRES_MARCA.get(m, m.upper()) for m in sub_c["marca"]], fontsize=9.5)
        ax2.set_ylim(0, 1.08)
        ax2.set_ylabel("Puntuación (0 - 1)", fontsize=10)
        ax2.set_title("Métricas espaciales en cuadros anotados (vs. cajas.csv)", fontsize=10.8, fontweight="bold")
        ax2.grid(axis="y", linestyle="--", alpha=0.45)
        ax2.legend(frameon=True, fontsize=8.5)

    if titulo_extra:
        fig.suptitle(f"Evaluación cuantitativa por marca — {titulo_extra}", fontsize=12.5, fontweight="bold")

    plt.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida)
    plt.close(fig)


def _graficar_benchmark_comparativa(
    df_bench: pd.DataFrame,
    ruta_salida: Path,
):
    """Genera comparativa de FPS efectivos, latencia y consumo de CPU/RAM entre métodos."""
    if df_bench is None or df_bench.empty:
        return

    df_plot = df_bench.copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    y = np.arange(len(df_plot))[::-1]
    colores_bar = [
        "#198754" if bool(k) else ("#0d6efd" if str(t) != "ninguno" else "#6c757d")
        for k, t in zip(df_plot["kalman"], df_plot["tracker"])
    ]

    bars = ax1.barh(y, df_plot["fps_efectivos"], color=colores_bar, alpha=0.90, height=0.62)
    for bar, lat in zip(bars, df_plot["latencia_ms_frame"]):
        w = bar.get_width()
        ax1.annotate(
            f"{w:.2f} fps ({lat:.1f} ms/f)",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8.2,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(df_plot["configuracion"], fontsize=9)
    ax1.set_xlim(0, max(5.0, float(df_plot["fps_efectivos"].max()) * 1.38))
    ax1.set_xlabel("Velocidad efectiva (FPS en CPU)", fontsize=10)
    ax1.set_title("Rendimiento de procesamiento por configuración", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    ax1.legend(
        handles=[
            Patch(facecolor="#6c757d", label="Detector solo"),
            Patch(facecolor="#0d6efd", label="Detector + Tracker + KLT"),
            Patch(facecolor="#198754", label="Híbrido + Tracker + Kalman/Húngaro"),
        ],
        loc="lower right",
        fontsize=8.2,
        frameon=True,
    )

    # Panel derecho: Memoria RAM pico (MB) y uso de CPU del sistema (%)
    x = np.arange(len(df_plot))
    ax2_cpu = ax2.twinx()
    b_ram = ax2.bar(x - 0.18, df_plot["ram_pico_mb"], width=0.35, color="#495057", label="RAM pico (MB)")
    b_cpu = ax2_cpu.bar(
        x + 0.18, df_plot["cpu_pct_sistema"], width=0.35, color="#e8590c", alpha=0.85, label="CPU sistema (%)"
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(df_plot["configuracion"], rotation=32, ha="right", fontsize=8.5)
    ax2.set_ylabel("Memoria RAM residente pico (MB)", fontsize=9.8, color="#495057")
    ax2_cpu.set_ylabel("Uso promedio CPU sistema (%)", fontsize=9.8, color="#e8590c")
    ax2.set_title("Huella de memoria RAM y carga de CPU", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    handles = [b_ram[0], b_cpu[0]]
    labels = ["RAM pico (MB)", "CPU sistema (%)"]
    ax2.legend(handles, labels, loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="Etapa 7: Evaluación cuantitativa, benchmark en CPU y gráficas finales."
    )
    ap.add_argument("--video", type=Path, default=config.PROCESSED_DIR / "VideoTarget.mp4")
    ap.add_argument("--telemetry-dir", type=Path, default=config.OUT_TELEMETRY)
    ap.add_argument(
        "--telemetria",
        nargs="*",
        default=None,
        help="Ruta(s) a CSV(s) de telemetría específicos; por defecto evalúa todos los telemetria_*.csv",
    )
    ap.add_argument("--max-frames", type=int, default=None, help="Acotar evaluación a los primeros N fotogramas")
    ap.add_argument("--cada", type=int, default=None, help="Paso de muestreo de la telemetría (auto si se omite)")
    ap.add_argument("--iou-umbral", type=float, default=0.5, help="Umbral de IoU para evaluar cajas (default 0.5)")
    ap.add_argument("--tol-frames", type=int, default=0, help="Tolerancia en fotogramas al buscar cajas anotadas")
    ap.add_argument("--run-benchmark", action="store_true", help="Ejecutar suite de benchmark en CPU")
    ap.add_argument("--bench-frames", type=int, default=300, help="Fotogramas para el benchmark en CPU")
    ap.add_argument(
        "--bench-configs",
        nargs="*",
        default=None,
        help="Nombres de configuraciones de benchmark a ejecutar (por defecto todas las definidas)",
    )
    ap.add_argument("--benchmark-csv", type=Path, default=config.OUT_TELEMETRY / "benchmark_etapa7.csv")
    ap.add_argument("--hilos", type=int, default=6, help="Número de hilos de OpenCV en CPU (default 6)")
    ap.add_argument("--out-dir", type=Path, default=config.OUT_TELEMETRY)
    ap.add_argument("--figures-dir", type=Path, default=config.OUT_FIGURES)
    args = ap.parse_args()

    cv2.setNumThreads(int(args.hilos))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    info = info_video(args.video)
    fps = float(info.get("fps", config.TARGET_FPS))
    n_frames_video = int(info["n_frames"])
    ancho_frame = int(info.get("ancho", config.REF_WIDTH))
    alto_frame = int(info.get("alto", config.REF_HEIGHT))

    gt = cargar_ground_truth(fps=fps, n_frames=n_frames_video)

    # 1. Benchmark opcional en CPU
    df_bench = None
    if args.run_benchmark:
        print(f"=== Ejecutando benchmark en CPU ({args.bench_frames} frames, hilos={args.hilos}) ===")
        df_micro = perfilar_deteccion_pura(
            args.video,
            max_frames=min(150, args.bench_frames),
            paso=10,
            hilos=args.hilos,
        )
        ruta_micro = args.out_dir / "microbenchmark_deteccion_etapa7.csv"
        df_micro.to_csv(ruta_micro, index=False)
        print(f"Micro-benchmark guardado en: {ruta_micro}")

        df_bench = ejecutar_suite_benchmark(
            ruta_video=args.video,
            gt=gt,
            nombres_filtro=args.bench_configs,
            max_frames=args.bench_frames,
            cada_override=5,
            hilos=args.hilos,
            guardar_telemetria_dir=args.out_dir,
            ruta_csv_salida=args.benchmark_csv,
        )
        print(f"Tabla de benchmark guardada en: {args.benchmark_csv}")
    elif args.benchmark_csv.exists():
        df_bench = pd.read_csv(args.benchmark_csv)

    if df_bench is not None and not df_bench.empty:
        fig_bench = args.figures_dir / "etapa7_benchmark_comparativa.png"
        _graficar_benchmark_comparativa(df_bench, fig_bench)
        print(f"Gráfica de benchmark guardada en: {fig_bench}")

    # 2. Evaluación cuantitativa de archivos de telemetría
    archivos_tel = _descubrir_archivos_telemetria(args.telemetry_dir, args.telemetria)
    if not archivos_tel:
        print(f"[AVISO] No se encontraron archivos telemetria_*.csv en {args.telemetry_dir}")
        return

    filas_comparativa = []
    for ruta_tel in archivos_tel:
        nombre = _nombre_corto_ejecucion(ruta_tel)
        df_tel = pd.read_csv(ruta_tel)
        cada_eff = _inferir_paso_cada(df_tel, args.cada)

        ev = evaluar_telemetria_completa(
            df_tel,
            gt,
            fps=fps,
            cada=cada_eff,
            max_frames=args.max_frames,
            iou_umbral=args.iou_umbral,
            tol_frames=args.tol_frames,
            ancho_frame=ancho_frame,
            alto_frame=alto_frame,
        )

        # Exportar tablas CSV detalladas
        p_temp = args.out_dir / f"evaluacion_temporal_{nombre}.csv"
        p_caj = args.out_dir / f"evaluacion_cajas_{nombre}.csv"
        p_det = args.out_dir / f"detalle_cajas_{nombre}.csv"
        ev.tabla_temporal.to_csv(p_temp, index=False)
        ev.tabla_cajas.to_csv(p_caj, index=False)
        ev.detalle_cajas.to_csv(p_det, index=False)

        # Exportar gráficas en outputs/figures/
        f_timeline = args.figures_dir / f"etapa7_timeline_{nombre}.png"
        f_tiempos = args.figures_dir / f"etapa7_tiempo_real_vs_medido_{nombre}.png"
        f_area = args.figures_dir / f"etapa7_area_pantalla_{nombre}.png"
        f_metricas = args.figures_dir / f"etapa7_metricas_por_marca_{nombre}.png"

        _graficar_linea_tiempo(
            df_tel,
            gt,
            f_timeline,
            titulo_extra=nombre,
            fps=fps,
            cada=cada_eff,
            max_frames=args.max_frames,
            n_frames_video=n_frames_video,
        )
        _graficar_tiempo_real_vs_medido(ev.tabla_temporal, f_tiempos, titulo_extra=nombre)
        _graficar_area_y_estados(
            df_tel,
            f_area,
            titulo_extra=nombre,
            fps=fps,
            max_frames=args.max_frames,
            n_frames_video=n_frames_video,
        )
        _graficar_metricas_por_marca(ev.tabla_temporal, ev.tabla_cajas, f_metricas, titulo_extra=nombre)

        print(f"\n=== Evaluación cuantitativa [{nombre}] (cada={cada_eff}, max_frames={args.max_frames}) ===")
        print("--- Métricas temporales (vs. intervalos.csv) ---")
        print(
            ev.tabla_temporal[
                (ev.tabla_temporal["tiempo_real_s"] > 0)
                | (ev.tabla_temporal["tiempo_medido_s"] > 0)
                | (ev.tabla_temporal["marca"] == "global")
            ].to_string(index=False)
        )
        print("\n--- Métricas espaciales en cuadros anotados (vs. cajas.csv) ---")
        print(ev.tabla_cajas[ev.tabla_cajas["n_gt"] > 0].to_string(index=False))
        print(f"Figuras guardadas en: {args.figures_dir} (prefijo etapa7_*_{nombre}.png)")

        fila_comp = {
            "ejecucion": nombre,
            "archivo_telemetria": ruta_tel.name,
            "cada_inferido": cada_eff,
            **ev.resumen_global,
        }
        filas_comparativa.append(fila_comp)

    df_comp = pd.DataFrame(filas_comparativa)
    ruta_comp = args.out_dir / "comparativa_telemetrias_etapa7.csv"
    df_comp.to_csv(ruta_comp, index=False)
    print(f"\nResumen comparativo global guardado en: {ruta_comp}")


if __name__ == "__main__":
    main()