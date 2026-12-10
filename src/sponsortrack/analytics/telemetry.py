"""Consolidación de telemetría y cálculo de tiempo de exposición (Etapa 3: versión mínima)."""
import math
import pandas as pd

from sponsortrack import config
from sponsortrack.evaluation.ground_truth import tiempo_union_s


def clasificar_superficie(bbox):
    """Distingue si la detección cae dentro del rótulo de gol o en escena."""
    x, y, w, h = bbox
    cx, cy = x + w / 2.0, y + h / 2.0
    x0, y0, x1, y1 = config.ROTULO_GOL_ROI_PX
    if x0 <= cx <= x1 and y0 <= cy <= y1:
        return "rotulo"
    return "escena"


def construir_telemetria(registros):
    """Convierte la lista de detecciones crudas en un DataFrame estándar."""
    columnas = [
        "frame_id", "timestamp", "track_id", "sponsor",
        "superficie", "bbox", "area_px", "inliers", "estado",
    ]
    if not registros:
        return pd.DataFrame(columns=columnas)
    return pd.DataFrame(registros, columns=columnas)


def consolidar_intervalos(df, fps=config.TARGET_FPS, cada=1):
    """Agrupa detecciones por marca/superficie uniendo huecos cortos y filtrando ruido."""
    if df.empty:
        return pd.DataFrame(columns=["marca", "superficie", "inicio_f", "fin_f", "inicio_s", "fin_s", "dur_s"])

    max_gap = max(config.MAX_GAP_FRAMES, cada)
    min_dur = config.MIN_DURATION_FRAMES
    intervalos = []

    for (marca, sup), grupo in df.groupby(["sponsor", "superficie"]):
        frames = sorted(grupo["frame_id"].unique())
        ini = prev = frames[0]
        for f in frames[1:]:
            if f - prev <= max_gap:
                prev = f
            else:
                fin_excl = prev + cada
                if fin_excl - ini >= min_dur:
                    intervalos.append((marca, sup, ini, fin_excl))
                ini = prev = f
        fin_excl = prev + cada
        if fin_excl - ini >= min_dur:
            intervalos.append((marca, sup, ini, fin_excl))

    if not intervalos:
        return pd.DataFrame(columns=["marca", "superficie", "inicio_f", "fin_f", "inicio_s", "fin_s", "dur_s"])

    res = pd.DataFrame(intervalos, columns=["marca", "superficie", "inicio_f", "fin_f"])
    res["inicio_s"] = res["inicio_f"] / fps
    res["fin_s"] = res["fin_f"] / fps
    res["dur_s"] = res["fin_s"] - res["inicio_s"]
    return res


def comparar_con_ground_truth(intervalos_medidos, gt):
    """Genera la tabla 'tiempo medido vs tiempo real' por marca y superficie."""
    filas = []
    for marca in config.MARCAS_EVALUADAS:
        for sup in ("escena", "rotulo"):
            gt_sub = gt.validos[(gt.validos["marca"] == marca) & (gt.validos["superficie"] == sup)]
            med_sub = intervalos_medidos[
                (intervalos_medidos["marca"] == marca) & (intervalos_medidos["superficie"] == sup)
            ]
            t_real = round(tiempo_union_s(gt_sub), 2) if not gt_sub.empty else 0.0
            t_med = round(tiempo_union_s(med_sub), 2) if not med_sub.empty else 0.0
            if t_real > 0 or t_med > 0:
                filas.append({
                    "marca": marca,
                    "superficie": sup,
                    "tiempo_real_s": t_real,
                    "tiempo_medido_s": t_med,
                    "error_abs_s": round(abs(t_med - t_real), 2),
                })
    return pd.DataFrame(filas)