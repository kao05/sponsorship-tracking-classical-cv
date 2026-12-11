"""Consolidación de telemetría, filtrado temporal y cálculo de exposición/área (Etapa 6)."""
import math

import pandas as pd

from sponsortrack import config
from sponsortrack.evaluation.ground_truth import tiempo_union_s

ESTADOS_VALIDOS = ("medido", "seguido", "predicho")

COLUMNAS_TELEMETRIA = [
    "frame_id",
    "timestamp",
    "track_id",
    "sponsor",
    "superficie",
    "bbox",
    "area_px",
    "area_pct",
    "inliers",
    "estado",
    "origen",
]

COLUMNAS_INTERVALOS = [
    "marca",
    "superficie",
    "inicio_f",
    "fin_f",
    "inicio_s",
    "fin_s",
    "dur_s",
    "n_frames",
    "frames_medidos",
    "frames_seguidos",
    "frames_predichos",
    "area_pct_media",
]

COLUMNAS_RESUMEN = [
    "marca",
    "superficie",
    "n_apariciones",
    "frames_activos",
    "frames_medidos",
    "frames_seguidos",
    "frames_predichos",
    "tiempo_exposicion_s",
    "exposicion_video_pct",
    "area_px_media",
    "area_pantalla_pct_media",
    "area_pantalla_pct_max",
    "area_ponderada_video_pct",
]


def parsear_bbox(bbox_val):
    """Convierte una caja '(x, y, w, h)' en texto o secuencia a tupla de 4 flotantes."""
    if bbox_val is None:
        return None
    if isinstance(bbox_val, str):
        partes = [p.strip() for p in bbox_val.split(",") if p.strip()]
        if len(partes) != 4:
            return None
        vals = [float(p) for p in partes]
    else:
        vals = [float(v) for v in bbox_val]
        if len(vals) != 4:
            return None

    if any(not math.isfinite(v) for v in vals):
        return None
    return tuple(vals)


def clasificar_superficie(bbox, ancho_frame=config.REF_WIDTH, alto_frame=config.REF_HEIGHT):
    """Distingue si el centro de la detección cae dentro del rótulo de gol o en escena."""
    parsed = parsear_bbox(bbox)
    if parsed is None:
        return "escena"

    x, y, w, h = parsed
    cx, cy = x + w / 2.0, y + h / 2.0

    sx = float(ancho_frame) / float(config.REF_WIDTH)
    sy = float(alto_frame) / float(config.REF_HEIGHT)
    rx0, ry0, rx1, ry1 = config.ROTULO_GOL_ROI_PX
    if (rx0 * sx) <= cx <= (rx1 * sx) and (ry0 * sy) <= cy <= (ry1 * sy):
        return "rotulo"
    return "escena"


def _normalizar_estado(estado):
    """Estandariza el estado de registro en {'medido', 'seguido', 'predicho'}."""
    est = str(estado or "medido").strip().lower()
    if est in ESTADOS_VALIDOS:
        return est
    if "pred" in est:
        return "predicho"
    if "seg" in est or "track" in est or "klt" in est:
        return "seguido"
    return "medido"


def construir_telemetria(
    registros,
    ancho_frame=config.REF_WIDTH,
    alto_frame=config.REF_HEIGHT,
):
    """Convierte la lista de registros por fotograma en un DataFrame normalizado."""
    if not registros:
        return pd.DataFrame(columns=COLUMNAS_TELEMETRIA)

    area_pantalla = max(1.0, float(ancho_frame) * float(alto_frame))
    filas = []
    for reg in registros:
        item = dict(reg)
        bbox_str = item.get("bbox", "")
        parsed = parsear_bbox(bbox_str)

        if "area_px" not in item or item["area_px"] is None:
            if parsed is not None:
                item["area_px"] = int(round(max(0.0, parsed[2]) * max(0.0, parsed[3])))
            else:
                item["area_px"] = 0

        area_px = float(item["area_px"])
        if "area_pct" not in item or item["area_pct"] is None:
            item["area_pct"] = round(100.0 * area_px / area_pantalla, 4)

        if "superficie" not in item or not item["superficie"]:
            item["superficie"] = clasificar_superficie(
                parsed if parsed is not None else bbox_str,
                ancho_frame=ancho_frame,
                alto_frame=alto_frame,
            )

        item["estado"] = _normalizar_estado(item.get("estado", "medido"))
        item.setdefault("origen", "")
        item.setdefault("inliers", 0)
        filas.append({col: item.get(col) for col in COLUMNAS_TELEMETRIA})

    df = pd.DataFrame(filas, columns=COLUMNAS_TELEMETRIA)
    if not df.empty:
        df = df.sort_values(["frame_id", "sponsor", "track_id"]).reset_index(drop=True)
    return df


def _preparar_df_estados(df, incluir_predichos=True):
    """Filtra por estados permitidos y asegura columnas auxiliares limpias."""
    if df is None or df.empty:
        return pd.DataFrame(columns=COLUMNAS_TELEMETRIA)

    sub = df.copy()
    sub["estado"] = sub["estado"].map(_normalizar_estado)
    if not incluir_predichos:
        sub = sub[sub["estado"].isin(("medido", "seguido"))].copy()
    if sub.empty:
        return pd.DataFrame(columns=COLUMNAS_TELEMETRIA)

    if "area_pct" not in sub.columns:
        area_ref = float(config.REF_WIDTH * config.REF_HEIGHT)
        sub["area_pct"] = (sub["area_px"].astype(float) / area_ref) * 100.0
    if "superficie" not in sub.columns:
        sub["superficie"] = sub["bbox"].map(clasificar_superficie)
    return sub


def _segmentar_frames_validos(frames_ordenados, max_gap_frames, min_dur_frames, cada=1):
    """Agrupa índices de fotograma uniendo huecos <= max_gap y exigiendo duración >= min_dur."""
    if not frames_ordenados:
        return []

    segmentos = []
    ini = prev = int(frames_ordenados[0])
    for f_raw in frames_ordenados[1:]:
        f = int(f_raw)
        if f - prev <= max_gap_frames:
            prev = f
        else:
            fin_excl = prev + int(cada)
            if fin_excl - ini >= min_dur_frames:
                segmentos.append((ini, fin_excl))
            ini = prev = f

    fin_excl = prev + int(cada)
    if fin_excl - ini >= min_dur_frames:
        segmentos.append((ini, fin_excl))
    return segmentos


def filtrar_telemetria_temporal(
    df,
    fps=config.TARGET_FPS,
    cada=1,
    min_duration_s=config.MIN_DURATION_S,
    max_gap_s=config.MAX_GAP_S,
    incluir_predichos=True,
):
    """Conserva únicamente los registros pertenecientes a apariciones temporalmente válidas."""
    sub = _preparar_df_estados(df, incluir_predichos=incluir_predichos)
    if sub.empty:
        return pd.DataFrame(columns=COLUMNAS_TELEMETRIA)

    max_gap = max(math.ceil(float(max_gap_s) * float(fps)), int(cada))
    min_dur = max(1, math.ceil(float(min_duration_s) * float(fps)))

    indices_validos = []
    for (_, _), grupo in sub.groupby(["sponsor", "superficie"]):
        frames = sorted(int(f) for f in grupo["frame_id"].unique())
        segmentos = _segmentar_frames_validos(frames, max_gap, min_dur, cada=cada)
        if not segmentos:
            continue
        mask_seg = pd.Series(False, index=grupo.index)
        for ini_f, fin_f in segmentos:
            mask_seg |= (grupo["frame_id"] >= ini_f) & (grupo["frame_id"] < fin_f)
        indices_validos.extend(grupo.index[mask_seg].tolist())

    if not indices_validos:
        return pd.DataFrame(columns=COLUMNAS_TELEMETRIA)

    filtrado = sub.loc[sorted(set(indices_validos))].reset_index(drop=True)
    return filtrado[[c for c in COLUMNAS_TELEMETRIA if c in filtrado.columns]]


def consolidar_intervalos(
    df,
    fps=config.TARGET_FPS,
    cada=1,
    min_duration_s=config.MIN_DURATION_S,
    max_gap_s=config.MAX_GAP_S,
    incluir_predichos=True,
):
    """Agrupa detecciones por marca/superficie uniendo huecos cortos y filtrando apariciones fugaces."""
    sub = _preparar_df_estados(df, incluir_predichos=incluir_predichos)
    if sub.empty:
        return pd.DataFrame(columns=COLUMNAS_INTERVALOS)

    fps_f = float(fps)
    max_gap = max(math.ceil(float(max_gap_s) * fps_f), int(cada))
    min_dur = max(1, math.ceil(float(min_duration_s) * fps_f))
    intervalos = []

    for (marca, sup), grupo in sub.groupby(["sponsor", "superficie"]):
        frames = sorted(int(f) for f in grupo["frame_id"].unique())
        segmentos = _segmentar_frames_validos(frames, max_gap, min_dur, cada=cada)

        for ini, fin_excl in segmentos:
            g_seg = grupo[(grupo["frame_id"] >= ini) & (grupo["frame_id"] < fin_f_clip(fin_excl))]
            n_frames = int(g_seg["frame_id"].nunique())
            n_med = int((g_seg["estado"] == "medido").sum())
            n_seg = int((g_seg["estado"] == "seguido").sum())
            n_pred = int((g_seg["estado"] == "predicho").sum())
            area_por_frame = g_seg.groupby("frame_id")["area_pct"].sum().clip(upper=100.0)
            area_pct_med = round(float(area_por_frame.mean()), 4) if not area_por_frame.empty else 0.0

            inicio_s = ini / fps_f
            fin_s = fin_excl / fps_f
            intervalos.append({
                "marca": marca,
                "superficie": sup,
                "inicio_f": ini,
                "fin_f": fin_excl,
                "inicio_s": round(inicio_s, 3),
                "fin_s": round(fin_s, 3),
                "dur_s": round(fin_s - inicio_s, 3),
                "n_frames": n_frames,
                "frames_medidos": n_med,
                "frames_seguidos": n_seg,
                "frames_predichos": n_pred,
                "area_pct_media": area_pct_med,
            })

    if not intervalos:
        return pd.DataFrame(columns=COLUMNAS_INTERVALOS)

    res = pd.DataFrame(intervalos, columns=COLUMNAS_INTERVALOS)
    return res.sort_values(["inicio_f", "marca", "superficie"]).reset_index(drop=True)


def fin_f_clip(fin_excl):
    """Auxiliar para comparaciones semiabiertas [inicio_f, fin_f)."""
    return int(fin_excl)


def _tiempo_union_intervalos_s(df_intervalos):
    """Calcula la duración total en segundos uniendo intervalos solapados [inicio_s, fin_s]."""
    if df_intervalos is None or df_intervalos.empty:
        return 0.0
    pares = sorted(
        zip(df_intervalos["inicio_s"].astype(float), df_intervalos["fin_s"].astype(float))
    )
    total = 0.0
    cur_ini, cur_fin = pares[0]
    for ini, fin in pares[1:]:
        if ini <= cur_fin:
            cur_fin = max(cur_fin, fin)
        else:
            total += max(0.0, cur_fin - cur_ini)
            cur_ini, cur_fin = ini, fin
    total += max(0.0, cur_fin - cur_ini)
    return total


def resumir_exposicion_y_area(
    df,
    total_frames_video=None,
    fps=config.TARGET_FPS,
    cada=1,
    ancho_frame=config.REF_WIDTH,
    alto_frame=config.REF_HEIGHT,
    min_duration_s=config.MIN_DURATION_S,
    max_gap_s=config.MAX_GAP_S,
    incluir_predichos=True,
    filtrar_temporal=True,
):
    """Genera la tabla completa de exposición temporal y área en pantalla por marca y superficie."""
    area_pantalla = max(1.0, float(ancho_frame) * float(alto_frame))
    fps_f = float(fps)
    duracion_video_s = (
        float(total_frames_video) / fps_f
        if total_frames_video is not None and total_frames_video > 0
        else None
    )

    sub_base = _preparar_df_estados(df, incluir_predichos=incluir_predichos)
    if not sub_base.empty:
        sub_base["area_pct"] = (sub_base["area_px"].astype(float) / area_pantalla) * 100.0

    intervalos = consolidar_intervalos(
        sub_base,
        fps=fps_f,
        cada=cada,
        min_duration_s=min_duration_s,
        max_gap_s=max_gap_s,
        incluir_predichos=incluir_predichos,
    )

    if filtrar_temporal:
        sub_eval = filtrar_telemetria_temporal(
            sub_base,
            fps=fps_f,
            cada=cada,
            min_duration_s=min_duration_s,
            max_gap_s=max_gap_s,
            incluir_predichos=incluir_predichos,
        )
    else:
        sub_eval = sub_base

    marcas = list(config.MARCAS_EVALUADAS)
    if not sub_eval.empty:
        for m in sub_eval["sponsor"].unique():
            if m not in marcas:
                marcas.append(m)

    filas = []
    for marca in marcas:
        g_marca = sub_eval[sub_eval["sponsor"] == marca] if not sub_eval.empty else pd.DataFrame()
        int_marca = intervalos[intervalos["marca"] == marca] if not intervalos.empty else pd.DataFrame()

        for sup in ("escena", "rotulo", "total"):
            if sup == "total":
                g_sup = g_marca
                int_sup = int_marca
                t_exp_s = _tiempo_union_intervalos_s(int_sup)
                n_apar = int(len(int_sup))
            else:
                g_sup = (
                    g_marca[g_marca["superficie"] == sup]
                    if not g_marca.empty
                    else pd.DataFrame()
                )
                int_sup = (
                    int_marca[int_marca["superficie"] == sup]
                    if not int_marca.empty
                    else pd.DataFrame()
                )
                t_exp_s = _tiempo_union_intervalos_s(int_sup)
                n_apar = int(len(int_sup))

            if g_sup.empty:
                frames_activos = 0
                n_med = n_seg = n_pred = 0
                area_px_med = 0.0
                area_pct_med = 0.0
                area_pct_max = 0.0
                area_pond_video = 0.0 if duracion_video_s is not None else None
            else:
                frames_activos = int(g_sup["frame_id"].nunique())
                n_med = int((g_sup["estado"] == "medido").sum())
                n_seg = int((g_sup["estado"] == "seguido").sum())
                n_pred = int((g_sup["estado"] == "predicho").sum())

                # Suma de áreas por fotograma (soporta múltiples instancias simultáneas)
                area_px_por_f = g_sup.groupby("frame_id")["area_px"].sum().clip(upper=area_pantalla)
                area_pct_por_f = (area_px_por_f / area_pantalla) * 100.0

                area_px_med = round(float(area_px_por_f.mean()), 1)
                area_pct_med = round(float(area_pct_por_f.mean()), 4)
                area_pct_max = round(float(area_pct_por_f.max()), 4)
                if total_frames_video is not None and total_frames_video > 0:
                    # Pondera por el paso de muestreo 'cada' cuando cada > 1
                    suma_area_pct = float(area_pct_por_f.sum()) * float(cada)
                    area_pond_video = round(
                        min(100.0, suma_area_pct / float(total_frames_video)), 4
                    )
                else:
                    area_pond_video = None

            exp_video_pct = (
                round(min(100.0, 100.0 * t_exp_s / duracion_video_s), 2)
                if duracion_video_s is not None
                else None
            )

            filas.append({
                "marca": marca,
                "superficie": sup,
                "n_apariciones": n_apar,
                "frames_activos": frames_activos,
                "frames_medidos": n_med,
                "frames_seguidos": n_seg,
                "frames_predichos": n_pred,
                "tiempo_exposicion_s": round(t_exp_s, 2),
                "exposicion_video_pct": exp_video_pct,
                "area_px_media": area_px_med,
                "area_pantalla_pct_media": area_pct_med,
                "area_pantalla_pct_max": area_pct_max,
                "area_ponderada_video_pct": area_pond_video,
            })

    return pd.DataFrame(filas, columns=COLUMNAS_RESUMEN)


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