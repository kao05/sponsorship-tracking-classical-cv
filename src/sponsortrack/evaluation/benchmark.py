"""Perfilado de eficiencia computacional (FPS, latencia, CPU y memoria RAM) (Etapa 7)."""
from dataclasses import dataclass
import ctypes
from ctypes import wintypes
import gc
import os
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import pandas as pd

from sponsortrack import config
from sponsortrack.analytics.telemetry import consolidar_intervalos, resumir_exposicion_y_area
from sponsortrack.evaluation.ground_truth import GroundTruth
from sponsortrack.evaluation.metrics import evaluar_telemetria_completa
from sponsortrack.ingestion.video_io import abrir_video, info_video, leer_fotograma
from sponsortrack.pipeline import (
    detectar_en_fotograma,
    ejecutar_pipeline_base,
    preparar_recursos_deteccion,
)

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None

COLUMNAS_BENCHMARK = [
    "configuracion",
    "descripcion",
    "metodo",
    "tracker",
    "kalman",
    "cada",
    "hilos",
    "frames_procesados",
    "tiempo_total_s",
    "fps_efectivos",
    "latencia_ms_frame",
    "speedup_vs_sift",
    "cpu_tiempo_s",
    "cpu_pct_proceso",
    "cpu_pct_sistema",
    "ram_inicio_mb",
    "ram_pico_mb",
    "delta_ram_mb",
    "registros_totales",
    "frames_medidos",
    "frames_seguidos",
    "frames_predichos",
    "f1_temporal",
    "f1_cajas",
    "iou_medio_tp",
    "mae_exposicion_s",
]


@dataclass(frozen=True)
class ConfiguracionBenchmark:
    nombre: str
    descripcion: str
    metodo: str
    tipo_tracker: str | None = None
    usar_kalman: bool = False
    detector_base: str = config.HIBRIDO_DETECTOR_BASE
    cada: int = 5
    redetect_cada: int = config.TRACKING_REDETECT_INTERVAL


CONFIGURACIONES_BENCHMARK_DEFAULT: tuple[ConfiguracionBenchmark, ...] = (
    ConfiguracionBenchmark(
        nombre="sift_solo",
        descripcion="Detector SIFT sin tracking",
        metodo="sift",
        tipo_tracker="ninguno",
        usar_kalman=False,
        cada=5,
    ),
    ConfiguracionBenchmark(
        nombre="orb_solo",
        descripcion="Detector ORB sin tracking",
        metodo="orb",
        tipo_tracker="ninguno",
        usar_kalman=False,
        cada=5,
    ),
    ConfiguracionBenchmark(
        nombre="akaze_solo",
        descripcion="Detector AKAZE sin tracking",
        metodo="akaze",
        tipo_tracker="ninguno",
        usar_kalman=False,
        cada=5,
    ),
    ConfiguracionBenchmark(
        nombre="template_solo",
        descripcion="Template Matching Canny sin tracking",
        metodo="template",
        tipo_tracker="ninguno",
        usar_kalman=False,
        cada=5,
    ),
    ConfiguracionBenchmark(
        nombre="hibrido_solo",
        descripcion="Detector hibrido (ORB + Canny) sin tracking",
        metodo="hibrido",
        tipo_tracker="ninguno",
        usar_kalman=False,
        cada=5,
    ),
    ConfiguracionBenchmark(
        nombre="hibrido_mosse",
        descripcion="Hibrido + MOSSE + KLT (sin Kalman)",
        metodo="hibrido",
        tipo_tracker="mosse",
        usar_kalman=False,
        cada=5,
    ),
    ConfiguracionBenchmark(
        nombre="hibrido_kcf",
        descripcion="Hibrido + KCF + KLT (sin Kalman)",
        metodo="hibrido",
        tipo_tracker="kcf",
        usar_kalman=False,
        cada=5,
    ),
    ConfiguracionBenchmark(
        nombre="hibrido_csrt",
        descripcion="Hibrido + CSRT + KLT (sin Kalman)",
        metodo="hibrido",
        tipo_tracker="csrt",
        usar_kalman=False,
        cada=5,
    ),
    ConfiguracionBenchmark(
        nombre="hibrido_kcf_kalman",
        descripcion="Hibrido + KCF + KLT + Kalman/Hungaro",
        metodo="hibrido",
        tipo_tracker="kcf",
        usar_kalman=True,
        cada=5,
    ),
    ConfiguracionBenchmark(
        nombre="hibrido_csrt_kalman",
        descripcion="Hibrido + CSRT + KLT + Kalman/Hungaro",
        metodo="hibrido",
        tipo_tracker="csrt",
        usar_kalman=True,
        cada=5,
    ),
)


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def obtener_memoria_rss_mb() -> float:
    """Devuelve la memoria residente (RSS) actual del proceso en megabytes."""
    if psutil is not None:
        try:
            rss = psutil.Process(os.getpid()).memory_info().rss
            return round(float(rss) / (1024.0 * 1024.0), 2)
        except Exception:
            pass

    if sys.platform.startswith("win"):
        try:
            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            h_proc = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                h_proc, ctypes.byref(counters), counters.cb
            )
            if ok:
                return round(float(counters.WorkingSetSize) / (1024.0 * 1024.0), 2)
        except Exception:
            pass

    try:
        import resource  # type: ignore

        max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(float(max_rss) / divisor, 2)
    except Exception:
        return 0.0


class MonitorRecursosProceso:
    """Muestrea en segundo plano la memoria RSS y mide tiempos de pared y de CPU."""

    def __init__(self, intervalo_s: float = 0.25):
        self.intervalo_s = max(0.05, float(intervalo_s))
        self.n_nucleos = max(1, os.cpu_count() or 1)
        self._stop_event = threading.Event()
        self._hilo: threading.Thread | None = None
        self._t0_wall = 0.0
        self._t0_cpu = 0.0
        self.ram_inicio_mb = 0.0
        self.ram_pico_mb = 0.0
        self.ram_fin_mb = 0.0

    def _bucle_muestreo(self):
        while not self._stop_event.wait(self.intervalo_s):
            rss = obtener_memoria_rss_mb()
            if rss > self.ram_pico_mb:
                self.ram_pico_mb = rss

    def iniciar(self):
        gc.collect()
        self.ram_inicio_mb = obtener_memoria_rss_mb()
        self.ram_pico_mb = self.ram_inicio_mb
        self._stop_event.clear()
        self._t0_wall = time.perf_counter()
        self._t0_cpu = time.process_time()
        self._hilo = threading.Thread(target=self._bucle_muestreo, daemon=True)
        self._hilo.start()

    def detener(self) -> dict:
        t1_wall = time.perf_counter()
        t1_cpu = time.process_time()
        self._stop_event.set()
        if self._hilo is not None:
            self._hilo.join(timeout=1.0)
        self.ram_fin_mb = obtener_memoria_rss_mb()
        self.ram_pico_mb = max(self.ram_pico_mb, self.ram_fin_mb)

        wall_s = max(1e-6, t1_wall - self._t0_wall)
        cpu_s = max(0.0, t1_cpu - self._t0_cpu)
        cpu_pct_proc = 100.0 * cpu_s / wall_s
        cpu_pct_sist = cpu_pct_proc / float(self.n_nucleos)

        return {
            "wall_s": round(wall_s, 3),
            "cpu_tiempo_s": round(cpu_s, 3),
            "cpu_pct_proceso": round(cpu_pct_proc, 1),
            "cpu_pct_sistema": round(cpu_pct_sist, 1),
            "ram_inicio_mb": round(self.ram_inicio_mb, 2),
            "ram_pico_mb": round(self.ram_pico_mb, 2),
            "ram_fin_mb": round(self.ram_fin_mb, 2),
            "delta_ram_mb": round(max(0.0, self.ram_pico_mb - self.ram_inicio_mb), 2),
        }


def perfilar_deteccion_pura(
    ruta_video: Path,
    metodos: tuple[str, ...] = config.METODOS_DETECCION,
    max_frames: int = 150,
    paso: int = 10,
    hilos: int = 6,
) -> pd.DataFrame:
    """Mide la latencia intrínseca por fotograma de cada paradigma de detección sin tracking."""
    cv2.setNumThreads(int(hilos))
    info = info_video(ruta_video)
    n_lim = min(int(info["n_frames"]), int(max_frames))
    indices = list(range(0, n_lim, max(1, int(paso))))

    cap = abrir_video(ruta_video)
    frames = []
    try:
        for idx in indices:
            frm = leer_fotograma(cap, idx)
            if frm is not None:
                frames.append(frm)
    finally:
        cap.release()

    filas = []
    for metodo in metodos:
        gc.collect()
        t_prep0 = time.perf_counter()
        recursos = preparar_recursos_deteccion(metodo=metodo)
        t_prep_ms = (time.perf_counter() - t_prep0) * 1000.0

        latencias_ms = []
        n_detecciones = 0
        t_cpu0 = time.process_time()
        for frm in frames:
            t0 = time.perf_counter()
            dets = detectar_en_fotograma(frm, recursos)
            latencias_ms.append((time.perf_counter() - t0) * 1000.0)
            n_detecciones += len(dets)
        cpu_s = max(0.0, time.process_time() - t_cpu0)

        lat_arr = np.array(latencias_ms, dtype=np.float64) if latencias_ms else np.array([0.0])
        lat_med = float(np.mean(lat_arr))
        fps_det = 1000.0 / lat_med if lat_med > 0 else 0.0

        filas.append({
            "metodo": metodo,
            "hilos": int(hilos),
            "frames_evaluados": len(frames),
            "prep_offline_ms": round(t_prep_ms, 1),
            "latencia_media_ms": round(lat_med, 2),
            "latencia_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "fps_deteccion_pura": round(fps_det, 2),
            "cpu_tiempo_s": round(cpu_s, 3),
            "detecciones_totales": int(n_detecciones),
        })

    return pd.DataFrame(filas)


def ejecutar_benchmark_configuracion(
    cfg: ConfiguracionBenchmark,
    ruta_video: Path,
    gt: GroundTruth | None = None,
    max_frames: int | None = 600,
    cada_override: int | None = None,
    hilos: int = 6,
    guardar_telemetria_dir: Path | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Ejecuta y perfila una configuración completa (FPS, CPU, RAM y métricas opcionales)."""
    cv2.setNumThreads(int(hilos))
    cada_eff = int(cada_override) if cada_override is not None else int(cfg.cada)

    monitor = MonitorRecursosProceso(intervalo_s=0.20)
    monitor.iniciar()
    try:
        df_tel, stats = ejecutar_pipeline_base(
            ruta_video=ruta_video,
            gt=gt,
            cada=cada_eff,
            ruta_video_salida=None,
            max_frames=max_frames,
            metodo=cfg.metodo,
            detector_base=cfg.detector_base,
            tipo_tracker=cfg.tipo_tracker,
            redetect_cada=cfg.redetect_cada,
            usar_kalman=cfg.usar_kalman,
        )
    finally:
        rec = monitor.detener()

    n_proc = max(1, int(stats.get("frames_procesados", 0)))
    tiempo_s = max(1e-6, float(stats.get("tiempo_total_s", rec["wall_s"])))
    fps_eff = float(n_proc) / tiempo_s
    lat_ms = 1000.0 * tiempo_s / float(n_proc)

    if guardar_telemetria_dir is not None:
        guardar_telemetria_dir.mkdir(parents=True, exist_ok=True)
        df_tel.to_csv(guardar_telemetria_dir / f"telemetria_bench_{cfg.nombre}.csv", index=False)
        ints_df = consolidar_intervalos(df_tel, fps=config.TARGET_FPS, cada=cada_eff)
        ints_df.to_csv(guardar_telemetria_dir / f"intervalos_bench_{cfg.nombre}.csv", index=False)
        res_df = resumir_exposicion_y_area(
            df_tel,
            total_frames_video=n_proc,
            fps=config.TARGET_FPS,
            cada=cada_eff,
        )
        res_df.to_csv(guardar_telemetria_dir / f"resumen_bench_{cfg.nombre}.csv", index=False)

    f1_temp = f1_cajas = iou_tp = mae_s = float("nan")
    if gt is not None:
        ev = evaluar_telemetria_completa(
            df_tel,
            gt,
            fps=config.TARGET_FPS,
            cada=cada_eff,
            max_frames=n_proc,
        )
        f1_temp = float(ev.resumen_global["f1_temporal_global"])
        f1_cajas = float(ev.resumen_global["f1_cajas_global"])
        iou_tp = float(ev.resumen_global["iou_medio_tp_global"])
        mae_s = float(ev.resumen_global["mae_exposicion_s"])

    fila = {
        "configuracion": cfg.nombre,
        "descripcion": cfg.descripcion,
        "metodo": cfg.metodo,
        "tracker": stats.get("tracker", "ninguno"),
        "kalman": bool(cfg.usar_kalman),
        "cada": cada_eff,
        "hilos": int(hilos),
        "frames_procesados": int(stats.get("frames_procesados", 0)),
        "tiempo_total_s": round(tiempo_s, 2),
        "fps_efectivos": round(fps_eff, 2),
        "latencia_ms_frame": round(lat_ms, 2),
        "speedup_vs_sift": float("nan"),
        "cpu_tiempo_s": rec["cpu_tiempo_s"],
        "cpu_pct_proceso": rec["cpu_pct_proceso"],
        "cpu_pct_sistema": rec["cpu_pct_sistema"],
        "ram_inicio_mb": rec["ram_inicio_mb"],
        "ram_pico_mb": rec["ram_pico_mb"],
        "delta_ram_mb": rec["delta_ram_mb"],
        "registros_totales": int(len(df_tel)),
        "frames_medidos": int(stats.get("frames_medidos", 0)),
        "frames_seguidos": int(stats.get("frames_seguidos", 0)),
        "frames_predichos": int(stats.get("frames_predichos", 0)),
        "f1_temporal": round(f1_temp, 4) if not pd.isna(f1_temp) else float("nan"),
        "f1_cajas": round(f1_cajas, 4) if not pd.isna(f1_cajas) else float("nan"),
        "iou_medio_tp": round(iou_tp, 4) if not pd.isna(iou_tp) else float("nan"),
        "mae_exposicion_s": round(mae_s, 2) if not pd.isna(mae_s) else float("nan"),
    }
    return fila, df_tel


def ejecutar_suite_benchmark(
    ruta_video: Path,
    gt: GroundTruth | None = None,
    configuraciones: tuple[ConfiguracionBenchmark, ...] | list[ConfiguracionBenchmark] | None = None,
    nombres_filtro: list[str] | tuple[str, ...] | None = None,
    max_frames: int | None = 600,
    cada_override: int | None = None,
    hilos: int = 6,
    guardar_telemetria_dir: Path | None = None,
    ruta_csv_salida: Path | None = None,
) -> pd.DataFrame:
    """Ejecuta la comparativa completa entre detectores y modos de tracking en CPU."""
    lista_cfg = list(configuraciones) if configuraciones is not None else list(CONFIGURACIONES_BENCHMARK_DEFAULT)
    if nombres_filtro:
        permitidos = {n.strip().lower() for n in nombres_filtro}
        lista_cfg = [c for c in lista_cfg if c.nombre.lower() in permitidos]

    if not lista_cfg:
        return pd.DataFrame(columns=COLUMNAS_BENCHMARK)

    filas = []
    for i, cfg in enumerate(lista_cfg, 1):
        print(
            f"\n[Benchmark {i}/{len(lista_cfg)}] {cfg.nombre} "
            f"(metodo={cfg.metodo}, tracker={cfg.tipo_tracker}, kalman={cfg.usar_kalman}, hilos={hilos})"
        )
        fila, _ = ejecutar_benchmark_configuracion(
            cfg=cfg,
            ruta_video=ruta_video,
            gt=gt,
            max_frames=max_frames,
            cada_override=cada_override,
            hilos=hilos,
            guardar_telemetria_dir=guardar_telemetria_dir,
        )
        filas.append(fila)

    df_bench = pd.DataFrame(filas, columns=COLUMNAS_BENCHMARK)

    # Calcular speedup relativo respecto a 'sift_solo' si está presente
    ref_sift = df_bench[df_bench["configuracion"] == "sift_solo"]
    if not ref_sift.empty and float(ref_sift.iloc[0]["fps_efectivos"]) > 0.0:
        fps_base = float(ref_sift.iloc[0]["fps_efectivos"])
        df_bench["speedup_vs_sift"] = (df_bench["fps_efectivos"] / fps_base).round(2)

    if ruta_csv_salida is not None:
        ruta_csv_salida.parent.mkdir(parents=True, exist_ok=True)
        df_bench.to_csv(ruta_csv_salida, index=False)

    return df_bench