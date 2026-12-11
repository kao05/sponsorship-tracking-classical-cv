"""Métricas cuantitativas de evaluación espacial y temporal contra Ground Truth (Etapas 3 y 7)."""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from sponsortrack import config
from sponsortrack.analytics.telemetry import (
    clasificar_superficie,
    consolidar_intervalos,
    filtrar_telemetria_temporal,
    parsear_bbox,
)
from sponsortrack.evaluation.ground_truth import GroundTruth, tiempo_union_s

COLUMNAS_METRICAS_CAJAS = [
    "marca",
    "superficie",
    "n_gt",
    "n_pred",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1",
    "iou_medio_tp",
    "iou_medio_gt",
]

COLUMNAS_DETALLE_CAJAS = [
    "frame",
    "marca",
    "superficie",
    "bbox_gt",
    "bbox_pred",
    "iou",
    "resultado",
]

COLUMNAS_METRICAS_TEMPORAL = [
    "marca",
    "superficie",
    "n_intervalos_gt",
    "n_intervalos_pred",
    "intervalos_gt_cubiertos",
    "tiempo_real_s",
    "tiempo_medido_s",
    "error_abs_s",
    "sesgo_s",
    "error_rel_pct",
    "tp_frames",
    "fp_frames",
    "fn_frames",
    "precision_temporal",
    "recall_temporal",
    "f1_temporal",
    "iou_temporal",
]

_COLS_NORM_EMPTY = [
    "frame_id",
    "sponsor",
    "superficie",
    "bbox",
    "area_px",
    "area_pct",
    "estado",
    "_bbox_tuple",
]


@dataclass
class ResultadoEvaluacion:
    tabla_temporal: pd.DataFrame
    tabla_cajas: pd.DataFrame
    detalle_cajas: pd.DataFrame
    resumen_global: dict


def iou_xywh(a, b):
    """IoU entre dos cajas (x, y, w, h). Devuelve 0.0 si alguna es None o NaN."""
    if a is None or b is None or any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (*a, *b)):
        return 0.0
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def acotar_ground_truth(
    gt: GroundTruth,
    max_frames: int | None = None,
    fps: float = config.TARGET_FPS,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Recorta intervalos válidos y cajas del Ground Truth al rango [0, max_frames)."""
    fps_f = float(fps)
    validos = gt.validos.copy()
    validos = validos[validos["marca"].isin(config.MARCAS_EVALUADAS)].copy()

    if max_frames is not None and not validos.empty:
        n_lim = int(max_frames)
        validos = validos[(validos["inicio_f"] < n_lim) & (validos["fin_f"] > 0)].copy()
        if not validos.empty:
            ini_clip = validos["inicio_f"].astype(int).clip(lower=0, upper=n_lim)
            fin_clip = validos["fin_f"].astype(int).clip(lower=0, upper=n_lim)
            validos["inicio_f"] = ini_clip
            validos["fin_f"] = fin_clip
            validos = validos[validos["fin_f"] > validos["inicio_f"]].copy()
            validos["inicio_s"] = validos["inicio_f"].astype(float) / fps_f
            validos["fin_s"] = validos["fin_f"].astype(float) / fps_f
            validos["dur_s"] = validos["fin_s"] - validos["inicio_s"]

    cajas = None
    if gt.cajas is not None:
        cajas = gt.cajas.copy()
        cajas = cajas[
            cajas["marca"].isin(config.MARCAS_EVALUADAS)
            & cajas["superficie"].isin(("escena", "rotulo"))
        ].copy()
        if max_frames is not None and not cajas.empty:
            n_lim = int(max_frames)
            cajas = cajas[(cajas["frame"] >= 0) & (cajas["frame"] < n_lim)].copy()

    return validos.reset_index(drop=True), (cajas.reset_index(drop=True) if cajas is not None else None)


def _normalizar_df_telemetria(
    df: pd.DataFrame | None,
    max_frames: int | None = None,
    ancho_frame: int = config.REF_WIDTH,
    alto_frame: int = config.REF_HEIGHT,
) -> pd.DataFrame:
    """Estandariza columnas clave de telemetría (incluyendo área) y acota a max_frames."""
    if df is None or df.empty:
        return pd.DataFrame(columns=_COLS_NORM_EMPTY)

    sub = df.copy()
    sub["frame_id"] = pd.to_numeric(sub["frame_id"], errors="coerce")
    sub = sub.dropna(subset=["frame_id"]).copy()
    sub["frame_id"] = sub["frame_id"].astype(int)

    if max_frames is not None:
        sub = sub[(sub["frame_id"] >= 0) & (sub["frame_id"] < int(max_frames))].copy()
    if sub.empty:
        return pd.DataFrame(columns=_COLS_NORM_EMPTY)

    sub["sponsor"] = sub["sponsor"].astype(str).str.strip().str.lower()
    sub = sub[sub["sponsor"].isin(config.MARCAS_EVALUADAS)].copy()
    if sub.empty:
        return pd.DataFrame(columns=_COLS_NORM_EMPTY)

    sub["_bbox_tuple"] = sub["bbox"].map(parsear_bbox)

    area_pantalla = max(1.0, float(ancho_frame) * float(alto_frame))
    if "area_px" not in sub.columns:
        sub["area_px"] = sub["_bbox_tuple"].map(
            lambda b: int(round(max(0.0, b[2]) * max(0.0, b[3]))) if b is not None else 0
        )
    else:
        sub["area_px"] = pd.to_numeric(sub["area_px"], errors="coerce").fillna(0).astype(int)

    if "area_pct" not in sub.columns:
        sub["area_pct"] = (sub["area_px"].astype(float) / area_pantalla) * 100.0
    else:
        sub["area_pct"] = pd.to_numeric(sub["area_pct"], errors="coerce").fillna(0.0)

    if "superficie" not in sub.columns:
        sub["superficie"] = sub["_bbox_tuple"].map(
            lambda b: clasificar_superficie(b, ancho_frame=ancho_frame, alto_frame=alto_frame)
        )
    else:
        sub["superficie"] = sub["superficie"].astype(str).str.strip().str.lower()

    if "estado" not in sub.columns:
        sub["estado"] = "medido"
    return sub[_COLS_NORM_EMPTY].reset_index(drop=True)


def _calcular_prf1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Calcula Precisión, Recall y F1-score evitando divisiones por cero."""
    prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def _formatear_bbox(box) -> str:
    """Convierte tupla (x, y, w, h) en cadena compacta."""
    if box is None:
        return ""
    return ",".join(str(int(round(v))) for v in box)


def _obtener_cajas_predichas_frame(
    pred_grupo: pd.DataFrame,
    frame_objetivo: int,
    tol_frames: int = 0,
) -> list[tuple[float, float, float, float]]:
    """Extrae cajas predichas en el fotograma exacto o el más cercano dentro de +-tol_frames."""
    if pred_grupo.empty:
        return []

    exacto = pred_grupo[pred_grupo["frame_id"] == frame_objetivo]
    if not exacto.empty or tol_frames <= 0:
        return [b for b in exacto["_bbox_tuple"].tolist() if b is not None]

    cercanos = pred_grupo[
        (pred_grupo["frame_id"] >= frame_objetivo - tol_frames)
        & (pred_grupo["frame_id"] <= frame_objetivo + tol_frames)
    ]
    if cercanos.empty:
        return []

    diffs = (cercanos["frame_id"] - frame_objetivo).abs()
    mejor_frame = int(cercanos.loc[diffs.idxmin(), "frame_id"])
    sel = cercanos[cercanos["frame_id"] == mejor_frame]
    return [b for b in sel["_bbox_tuple"].tolist() if b is not None]


def evaluar_cajas(
    df_telemetria: pd.DataFrame | None,
    gt: GroundTruth,
    fps: float = config.TARGET_FPS,
    cada: int = 1,
    max_frames: int | None = None,
    iou_umbral: float = 0.5,
    tol_frames: int = 0,
    incluir_predichos: bool = True,
    filtrar_temporal: bool = True,
    ignorar_no_medibles: bool = True,
    ancho_frame: int = config.REF_WIDTH,
    alto_frame: int = config.REF_HEIGHT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evalúa Precisión, Recall, F1 e IoU promedio contra cajas.csv mediante asignación óptima."""
    _, cajas_gt = acotar_ground_truth(gt, max_frames=max_frames, fps=fps)
    if cajas_gt is None or cajas_gt.empty:
        return (
            pd.DataFrame(columns=COLUMNAS_METRICAS_CAJAS),
            pd.DataFrame(columns=COLUMNAS_DETALLE_CAJAS),
        )

    if ignorar_no_medibles:
        cajas_gt = cajas_gt[
            (cajas_gt["w"] * cajas_gt["h"] >= config.MIN_LOGO_AREA_PX)
            & (cajas_gt["y"] >= config.EXCLUDE_TOP_PX)
        ].reset_index(drop=True)
        if cajas_gt.empty:
            return (
                pd.DataFrame(columns=COLUMNAS_METRICAS_CAJAS),
                pd.DataFrame(columns=COLUMNAS_DETALLE_CAJAS),
            )

    df_norm = _normalizar_df_telemetria(
        df_telemetria, max_frames=max_frames, ancho_frame=ancho_frame, alto_frame=alto_frame
    )
    if not df_norm.empty:
        if filtrar_temporal:
            df_filt = filtrar_telemetria_temporal(
                df_norm,
                fps=fps,
                cada=cada,
                incluir_predichos=incluir_predichos,
            )
            df_norm = _normalizar_df_telemetria(
                df_filt, max_frames=max_frames, ancho_frame=ancho_frame, alto_frame=alto_frame
            )
        elif not incluir_predichos:
            df_norm = df_norm[df_norm["estado"].isin(("medido", "seguido"))].reset_index(drop=True)

    acum = {
        (m, s): {"tp": 0, "fp": 0, "fn": 0, "ious_tp": [], "ious_gt": []}
        for m in config.MARCAS_EVALUADAS
        for s in ("escena", "rotulo")
    }
    detalles = []

    frames_anotados = sorted(int(f) for f in cajas_gt["frame"].unique())
    for frame_id in frames_anotados:
        gt_f = cajas_gt[cajas_gt["frame"] == frame_id]
        for marca in config.MARCAS_EVALUADAS:
            for sup in ("escena", "rotulo"):
                gt_ms = gt_f[(gt_f["marca"] == marca) & (gt_f["superficie"] == sup)]
                cajas_g = [
                    (float(r.x), float(r.y), float(r.w), float(r.h))
                    for r in gt_ms.itertuples(index=False)
                ]
                pred_ms = (
                    df_norm[(df_norm["sponsor"] == marca) & (df_norm["superficie"] == sup)]
                    if not df_norm.empty
                    else pd.DataFrame()
                )
                cajas_p = _obtener_cajas_predichas_frame(pred_ms, frame_id, tol_frames=tol_frames)

                if not cajas_g and not cajas_p:
                    continue

                if not cajas_g:
                    acum[(marca, sup)]["fp"] += len(cajas_p)
                    for bp in cajas_p:
                        detalles.append({
                            "frame": frame_id,
                            "marca": marca,
                            "superficie": sup,
                            "bbox_gt": "",
                            "bbox_pred": _formatear_bbox(bp),
                            "iou": 0.0,
                            "resultado": "FP",
                        })
                    continue

                if not cajas_p:
                    acum[(marca, sup)]["fn"] += len(cajas_g)
                    acum[(marca, sup)]["ious_gt"].extend([0.0] * len(cajas_g))
                    for bg in cajas_g:
                        detalles.append({
                            "frame": frame_id,
                            "marca": marca,
                            "superficie": sup,
                            "bbox_gt": _formatear_bbox(bg),
                            "bbox_pred": "",
                            "iou": 0.0,
                            "resultado": "FN",
                        })
                    continue

                mat_iou = np.zeros((len(cajas_g), len(cajas_p)), dtype=np.float64)
                for i, bg in enumerate(cajas_g):
                    for j, bp in enumerate(cajas_p):
                        mat_iou[i, j] = iou_xywh(bg, bp)

                filas_idx, cols_idx = linear_sum_assignment(-mat_iou)
                gt_emparejados = set()
                pred_emparejados = set()

                for i, j in zip(filas_idx, cols_idx):
                    val_iou = float(mat_iou[i, j])
                    gt_emparejados.add(int(i))
                    pred_emparejados.add(int(j))
                    acum[(marca, sup)]["ious_gt"].append(val_iou)

                    if val_iou >= float(iou_umbral):
                        acum[(marca, sup)]["tp"] += 1
                        acum[(marca, sup)]["ious_tp"].append(val_iou)
                        detalles.append({
                            "frame": frame_id,
                            "marca": marca,
                            "superficie": sup,
                            "bbox_gt": _formatear_bbox(cajas_g[i]),
                            "bbox_pred": _formatear_bbox(cajas_p[j]),
                            "iou": round(val_iou, 4),
                            "resultado": "TP",
                        })
                    else:
                        acum[(marca, sup)]["fn"] += 1
                        acum[(marca, sup)]["fp"] += 1
                        detalles.append({
                            "frame": frame_id,
                            "marca": marca,
                            "superficie": sup,
                            "bbox_gt": _formatear_bbox(cajas_g[i]),
                            "bbox_pred": _formatear_bbox(cajas_p[j]),
                            "iou": round(val_iou, 4),
                            "resultado": "FN_BAJO_IOU",
                        })

                for i, bg in enumerate(cajas_g):
                    if i not in gt_emparejados:
                        acum[(marca, sup)]["fn"] += 1
                        acum[(marca, sup)]["ious_gt"].append(0.0)
                        detalles.append({
                            "frame": frame_id,
                            "marca": marca,
                            "superficie": sup,
                            "bbox_gt": _formatear_bbox(bg),
                            "bbox_pred": "",
                            "iou": 0.0,
                            "resultado": "FN",
                        })

                for j, bp in enumerate(cajas_p):
                    if j not in pred_emparejados:
                        acum[(marca, sup)]["fp"] += 1
                        detalles.append({
                            "frame": frame_id,
                            "marca": marca,
                            "superficie": sup,
                            "bbox_gt": "",
                            "bbox_pred": _formatear_bbox(bp),
                            "iou": 0.0,
                            "resultado": "FP",
                        })

    def _construir_fila_cajas(marca_lbl: str, sup_lbl: str, bloques: list[dict]) -> dict:
        tp = sum(b["tp"] for b in bloques)
        fp = sum(b["fp"] for b in bloques)
        fn = sum(b["fn"] for b in bloques)
        ious_tp = [v for b in bloques for v in b["ious_tp"]]
        ious_gt = [v for b in bloques for v in b["ious_gt"]]
        prec, rec, f1 = _calcular_prf1(tp, fp, fn)
        return {
            "marca": marca_lbl,
            "superficie": sup_lbl,
            "n_gt": tp + fn,
            "n_pred": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "iou_medio_tp": round(float(np.mean(ious_tp)), 4) if ious_tp else 0.0,
            "iou_medio_gt": round(float(np.mean(ious_gt)), 4) if ious_gt else 0.0,
        }

    filas_resumen = []
    for marca in config.MARCAS_EVALUADAS:
        for sup in ("escena", "rotulo"):
            filas_resumen.append(_construir_fila_cajas(marca, sup, [acum[(marca, sup)]]))
        filas_resumen.append(
            _construir_fila_cajas(marca, "total", [acum[(marca, "escena")], acum[(marca, "rotulo")]])
        )

    todos_bloques = [
        acum[(m, s)] for m in config.MARCAS_EVALUADAS for s in ("escena", "rotulo")
    ]
    filas_resumen.append(_construir_fila_cajas("global", "total", todos_bloques))

    df_resumen = pd.DataFrame(filas_resumen, columns=COLUMNAS_METRICAS_CAJAS)
    df_detalle = pd.DataFrame(detalles, columns=COLUMNAS_DETALLE_CAJAS)
    return df_resumen, df_detalle


def _expandir_frames_predichos(
    df_sub: pd.DataFrame,
    cada: int = 1,
    max_frames: int | None = None,
) -> set[int]:
    """Expande los frame_id activos considerando el paso de muestreo 'cada'."""
    if df_sub is None or df_sub.empty:
        return set()
    paso = max(1, int(cada))
    unicos = sorted(int(f) for f in df_sub["frame_id"].unique())
    if paso == 1:
        return set(unicos)

    activos = set()
    for f in unicos:
        fin = f + paso if max_frames is None else min(int(max_frames), f + paso)
        activos.update(range(f, fin))
    return activos


def _frames_desde_intervalos(df_ints: pd.DataFrame) -> set[int]:
    """Convierte columnas semiabiertas [inicio_f, fin_f) a conjunto de índices de fotograma."""
    if df_ints is None or df_ints.empty:
        return set()
    activos = set()
    for ini, fin in zip(df_ints["inicio_f"].astype(int), df_ints["fin_f"].astype(int)):
        if fin > ini:
            activos.update(range(ini, fin))
    return activos


def _contar_intervalos_cubiertos(
    gt_ints: pd.DataFrame,
    pred_ints: pd.DataFrame,
    tol_s: float = config.GT_TOL_BORDE_S,
) -> int:
    """Cuenta cuántos intervalos reales tienen solape temporal (con tolerancia) con algún predicho."""
    if gt_ints is None or gt_ints.empty or pred_ints is None or pred_ints.empty:
        return 0
    cubiertos = 0
    for g_ini, g_fin in zip(gt_ints["inicio_s"].astype(float), gt_ints["fin_s"].astype(float)):
        solapa = (
            (pred_ints["fin_s"].astype(float) >= (g_ini - tol_s))
            & (pred_ints["inicio_s"].astype(float) <= (g_fin + tol_s))
        ).any()
        if solapa:
            cubiertos += 1
    return cubiertos


def evaluar_intervalos(
    df_telemetria: pd.DataFrame | None,
    gt: GroundTruth,
    fps: float = config.TARGET_FPS,
    cada: int = 1,
    max_frames: int | None = None,
    min_duration_s: float = config.MIN_DURATION_S,
    max_gap_s: float = config.MAX_GAP_S,
    incluir_predichos: bool = True,
    filtrar_temporal: bool = True,
    ancho_frame: int = config.REF_WIDTH,
    alto_frame: int = config.REF_HEIGHT,
) -> pd.DataFrame:
    """Evalúa Precisión/Recall/F1 temporal y error de exposición contra intervalos.csv."""
    validos_gt, _ = acotar_ground_truth(gt, max_frames=max_frames, fps=fps)
    df_norm = _normalizar_df_telemetria(
        df_telemetria, max_frames=max_frames, ancho_frame=ancho_frame, alto_frame=alto_frame
    )

    intervalos_pred = consolidar_intervalos(
        df_norm,
        fps=fps,
        cada=cada,
        min_duration_s=min_duration_s,
        max_gap_s=max_gap_s,
        incluir_predichos=incluir_predichos,
    )

    if not df_norm.empty:
        if filtrar_temporal:
            df_eval = filtrar_telemetria_temporal(
                df_norm,
                fps=fps,
                cada=cada,
                min_duration_s=min_duration_s,
                max_gap_s=max_gap_s,
                incluir_predichos=incluir_predichos,
            )
        elif not incluir_predichos:
            df_eval = df_norm[df_norm["estado"].isin(("medido", "seguido"))].reset_index(drop=True)
        else:
            df_eval = df_norm
    else:
        df_eval = df_norm

    def _fila_temporal(
        marca_lbl: str,
        sup_lbl: str,
        gt_ints: pd.DataFrame,
        pred_ints: pd.DataFrame,
        frames_gt: set[int],
        frames_pred: set[int],
    ) -> dict:
        t_real = round(tiempo_union_s(gt_ints), 2) if not gt_ints.empty else 0.0
        t_med = round(tiempo_union_s(pred_ints), 2) if not pred_ints.empty else 0.0
        err_abs = round(abs(t_med - t_real), 2)
        sesgo = round(t_med - t_real, 2)
        if t_real > 0.0:
            err_rel = round(100.0 * err_abs / t_real, 2)
        elif t_med == 0.0:
            err_rel = 0.0
        else:
            err_rel = float("nan")

        tp_f = len(frames_gt & frames_pred)
        fp_f = len(frames_pred - frames_gt)
        fn_f = len(frames_gt - frames_pred)
        union_f = len(frames_gt | frames_pred)
        prec_t, rec_t, f1_t = _calcular_prf1(tp_f, fp_f, fn_f)
        iou_t = round(float(tp_f) / float(union_f), 4) if union_f > 0 else 0.0

        return {
            "marca": marca_lbl,
            "superficie": sup_lbl,
            "n_intervalos_gt": int(len(gt_ints)),
            "n_intervalos_pred": int(len(pred_ints)),
            "intervalos_gt_cubiertos": _contar_intervalos_cubiertos(gt_ints, pred_ints),
            "tiempo_real_s": t_real,
            "tiempo_medido_s": t_med,
            "error_abs_s": err_abs,
            "sesgo_s": sesgo,
            "error_rel_pct": err_rel,
            "tp_frames": tp_f,
            "fp_frames": fp_f,
            "fn_frames": fn_f,
            "precision_temporal": prec_t,
            "recall_temporal": rec_t,
            "f1_temporal": f1_t,
            "iou_temporal": iou_t,
        }

    filas = []
    tot_tp = tot_fp = tot_fn = tot_union = 0
    tot_t_real = tot_t_med = tot_err_abs = 0.0
    tot_int_gt = tot_int_pred = tot_int_cub = 0

    for marca in config.MARCAS_EVALUADAS:
        gt_m = validos_gt[validos_gt["marca"] == marca] if not validos_gt.empty else pd.DataFrame()
        pred_m = (
            intervalos_pred[intervalos_pred["marca"] == marca]
            if not intervalos_pred.empty
            else pd.DataFrame()
        )
        df_m = df_eval[df_eval["sponsor"] == marca] if not df_eval.empty else pd.DataFrame()

        for sup in ("escena", "rotulo"):
            gt_ms = gt_m[gt_m["superficie"] == sup] if not gt_m.empty else pd.DataFrame()
            pred_ms = pred_m[pred_m["superficie"] == sup] if not pred_m.empty else pd.DataFrame()
            df_ms = df_m[df_m["superficie"] == sup] if not df_m.empty else pd.DataFrame()

            f_gt = _frames_desde_intervalos(gt_ms)
            f_pred = _expandir_frames_predichos(df_ms, cada=cada, max_frames=max_frames)
            fila = _fila_temporal(marca, sup, gt_ms, pred_ms, f_gt, f_pred)
            filas.append(fila)

            tot_tp += fila["tp_frames"]
            tot_fp += fila["fp_frames"]
            tot_fn += fila["fn_frames"]
            tot_union += len(f_gt | f_pred)
            tot_t_real += fila["tiempo_real_s"]
            tot_t_med += fila["tiempo_medido_s"]
            tot_err_abs += fila["error_abs_s"]
            tot_int_gt += fila["n_intervalos_gt"]
            tot_int_pred += fila["n_intervalos_pred"]
            tot_int_cub += fila["intervalos_gt_cubiertos"]

        # Fila 'total' por marca usando unión temporal entre escena y rótulo
        f_gt_m = _frames_desde_intervalos(gt_m)
        f_pred_m = _expandir_frames_predichos(df_m, cada=cada, max_frames=max_frames)
        filas.append(_fila_temporal(marca, "total", gt_m, pred_m, f_gt_m, f_pred_m))

    prec_g, rec_g, f1_g = _calcular_prf1(tot_tp, tot_fp, tot_fn)
    iou_g = round(float(tot_tp) / float(tot_union), 4) if tot_union > 0 else 0.0
    err_rel_g = round(100.0 * tot_err_abs / tot_t_real, 2) if tot_t_real > 0.0 else 0.0

    filas.append({
        "marca": "global",
        "superficie": "total",
        "n_intervalos_gt": tot_int_gt,
        "n_intervalos_pred": tot_int_pred,
        "intervalos_gt_cubiertos": tot_int_cub,
        "tiempo_real_s": round(tot_t_real, 2),
        "tiempo_medido_s": round(tot_t_med, 2),
        "error_abs_s": round(tot_err_abs, 2),
        "sesgo_s": round(tot_t_med - tot_t_real, 2),
        "error_rel_pct": err_rel_g,
        "tp_frames": tot_tp,
        "fp_frames": tot_fp,
        "fn_frames": tot_fn,
        "precision_temporal": prec_g,
        "recall_temporal": rec_g,
        "f1_temporal": f1_g,
        "iou_temporal": iou_g,
    })

    return pd.DataFrame(filas, columns=COLUMNAS_METRICAS_TEMPORAL)


def evaluar_telemetria_completa(
    df_telemetria: pd.DataFrame | None,
    gt: GroundTruth,
    fps: float = config.TARGET_FPS,
    cada: int = 1,
    max_frames: int | None = None,
    iou_umbral: float = 0.5,
    tol_frames: int = 0,
    incluir_predichos: bool = True,
    filtrar_temporal: bool = True,
    ancho_frame: int = config.REF_WIDTH,
    alto_frame: int = config.REF_HEIGHT,
) -> ResultadoEvaluacion:
    """Ejecuta evaluación completa (intervalos + cajas) y sintetiza indicadores globales."""
    tabla_temp = evaluar_intervalos(
        df_telemetria,
        gt,
        fps=fps,
        cada=cada,
        max_frames=max_frames,
        incluir_predichos=incluir_predichos,
        filtrar_temporal=filtrar_temporal,
        ancho_frame=ancho_frame,
        alto_frame=alto_frame,
    )
    tabla_caj, detalle_caj = evaluar_cajas(
        df_telemetria,
        gt,
        fps=fps,
        cada=cada,
        max_frames=max_frames,
        iou_umbral=iou_umbral,
        tol_frames=tol_frames,
        incluir_predichos=incluir_predichos,
        filtrar_temporal=filtrar_temporal,
        ancho_frame=ancho_frame,
        alto_frame=alto_frame,
    )

    glob_t = tabla_temp[tabla_temp["marca"] == "global"].iloc[0]
    sub_pares = tabla_temp[
        (tabla_temp["marca"] != "global")
        & (tabla_temp["superficie"].isin(("escena", "rotulo")))
        & ((tabla_temp["tiempo_real_s"] > 0) | (tabla_temp["tiempo_medido_s"] > 0))
    ]
    mae_s = round(float(sub_pares["error_abs_s"].mean()), 2) if not sub_pares.empty else 0.0

    if not tabla_caj.empty:
        glob_c = tabla_caj[tabla_caj["marca"] == "global"].iloc[0]
        prec_c = float(glob_c["precision"])
        rec_c = float(glob_c["recall"])
        f1_c = float(glob_c["f1"])
        iou_tp_c = float(glob_c["iou_medio_tp"])
        iou_gt_c = float(glob_c["iou_medio_gt"])
    else:
        prec_c = rec_c = f1_c = iou_tp_c = iou_gt_c = 0.0

    resumen = {
        "max_frames": max_frames,
        "iou_umbral": float(iou_umbral),
        "precision_temporal_global": float(glob_t["precision_temporal"]),
        "recall_temporal_global": float(glob_t["recall_temporal"]),
        "f1_temporal_global": float(glob_t["f1_temporal"]),
        "iou_temporal_global": float(glob_t["iou_temporal"]),
        "tiempo_real_total_s": float(glob_t["tiempo_real_s"]),
        "tiempo_medido_total_s": float(glob_t["tiempo_medido_s"]),
        "mae_exposicion_s": mae_s,
        "error_rel_exposicion_pct": float(glob_t["error_rel_pct"]),
        "precision_cajas_global": prec_c,
        "recall_cajas_global": rec_c,
        "f1_cajas_global": f1_c,
        "iou_medio_tp_global": iou_tp_c,
        "iou_medio_gt_global": iou_gt_c,
    }

    return ResultadoEvaluacion(
        tabla_temporal=tabla_temp,
        tabla_cajas=tabla_caj,
        detalle_cajas=detalle_caj,
        resumen_global=resumen,
    )