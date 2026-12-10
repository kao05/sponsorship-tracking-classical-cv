"""Paso 2 de la Etapa 3: mide el detector base sobre fotogramas con caja anotada
(positivos) y fotogramas sin logo válido (negativos) para calibrar MIN_INLIERS y LOWE_RATIO.

Uso:  python scripts/calibrar_detector.py [--n-neg 100] [--semilla 1]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(2)  # PC sin GPU: pocos hilos

from sponsortrack import config
from sponsortrack.ingestion.video_io import abrir_video, info_video, leer_fotograma
from sponsortrack.detection.features import crear_detector, preparar_referencia, extraer_frame
from sponsortrack.detection.matcher import emparejar
from sponsortrack.geometry.homography import estimar_homografia
from sponsortrack.evaluation.ground_truth import cargar_ground_truth
from sponsortrack.evaluation.metrics import iou_xywh

VIDEO = config.PROCESSED_DIR / "VideoTarget.mp4"
RATIOS = (0.65, 0.70, 0.75, 0.80)
UMBRALES = (5, 6, 8, 10, 12, 15, 20)
MAX_IMAGENES_FP = 40


def candidatos(frame, refs, sift):
    """Mejor candidato por referencia y por razón de Lowe, SIN aplicar MIN_INLIERS
    (el umbral se barre después sobre los resultados)."""
    kps, desc = extraer_frame(frame, sift)
    filas = []
    for archivo, (marca, ref) in refs.items():
        for ratio in RATIOS:
            buenos = emparejar(ref.desc, desc, ratio)
            det = estimar_homografia(ref.kps, kps, buenos, ref.esquinas, min_inliers=4, min_buenos=4)
            bx, by, bw, bh = det.bbox if det else (np.nan,) * 4
            filas.append(dict(
                marca=marca,
                variante=archivo,
                ratio=ratio,
                n_buenos=len(buenos),
                inliers=det.inliers if det else 0,
                bx=bx,
                by=by,
                bw=bw,
                bh=bh,
            ))
    return filas


def frames_negativos(gt, n_frames, n, semilla, margen_f=config.TARGET_FPS):
    """Fotogramas a más de 1 s de cualquier intervalo válido."""
    ocupado = np.zeros(n_frames, bool)
    for _, r in gt.validos.iterrows():
        ocupado[max(0, int(r.inicio_f) - margen_f): min(n_frames, int(r.fin_f) + margen_f)] = True
    libres = np.flatnonzero(~ocupado)
    rng = np.random.default_rng(semilla)
    return sorted(int(i) for i in rng.choice(libres, size=min(n, len(libres)), replace=False))


def mejor_por_grupo(df, claves):
    return df.loc[df.groupby(claves)["inliers"].idxmax()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-neg", type=int, default=100)
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--anchos", type=int, nargs="+", default=[config.SIFT_LOGO_WIDTH])
    ap.add_argument("--contraste", type=float, default=0.04)
    ap.add_argument("--salida", default="calibracion_detector")
    args = ap.parse_args()

    info = info_video(VIDEO)
    gt = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=info["n_frames"])
    cajas = gt.cajas[gt.cajas.marca.isin(config.MARCAS_EVALUADAS)].copy()
    cajas["medible"] = (cajas.w * cajas.h >= config.MIN_LOGO_AREA_PX) & (cajas.y >= config.EXCLUDE_TOP_PX)
    print(f"Cajas evaluadas: {len(cajas)} | medibles: {int(cajas.medible.sum())} "
          f"| excluidas (chicas o en franja superior): {int((~cajas.medible).sum())}")

    negativos = frames_negativos(gt, info["n_frames"], args.n_neg, args.semilla)
    positivos = sorted(int(f) for f in cajas.frame.unique())
    print(f"Fotogramas positivos: {len(positivos)} | negativos: {len(negativos)}")

    sift = crear_detector("sift", args.contraste)
    refs = {}
    for marca in config.MARCAS_EVALUADAS:
        cfg = config.BRANDS[marca]
        for archivo in cfg["variantes"]:
            for ancho in args.anchos:
                clave = f"{archivo[:-4]}@{ancho}"
                refs[clave] = (marca, preparar_referencia(archivo, cfg["fondo_solo_borde"], sift, ancho))

    cap = abrir_video(VIDEO)
    fp_dir = config.OUT_FIGURES / "fp_calibracion"
    fp_dir.mkdir(parents=True, exist_ok=True)
    n_fp_img = 0
    filas = []
    t0 = time.perf_counter()
    lista = [(f, "pos") for f in positivos] + [(f, "neg") for f in negativos]

    for k, (idx, tipo) in enumerate(lista, 1):
        frame = leer_fotograma(cap, idx)
        cands = candidatos(frame, refs, sift)
        if tipo == "pos":
            for caja in cajas[cajas.frame == idx].itertuples():
                gt_box = (caja.x, caja.y, caja.w, caja.h)
                for c in cands:
                    if c["marca"] != caja.marca:
                        continue
                    iou = iou_xywh((c["bx"], c["by"], c["bw"], c["bh"]), gt_box) if c["inliers"] else 0.0
                    filas.append(dict(
                        c,
                        tipo="pos",
                        frame=idx,
                        superficie=caja.superficie,
                        medible=bool(caja.medible),
                        iou=iou,
                        gw=caja.w,
                    ))
        else:
            for c in cands:
                filas.append(dict(c, tipo="neg", frame=idx, superficie="", medible=True, iou=0.0, gw=np.nan))
                if (c["ratio"] == 0.75 and c["inliers"] >= 8 and c["bw"] * c["bh"] >= config.MIN_LOGO_AREA_PX
                        and c["by"] >= config.EXCLUDE_TOP_PX and n_fp_img < MAX_IMAGENES_FP):
                    vis = frame.copy()
                    x, y, w, h = (int(c[k_]) for k_ in ("bx", "by", "bw", "bh"))
                    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 3)
                    cv2.putText(vis, f"{c['variante']} inl={c['inliers']}", (x, max(25, y - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                    cv2.imwrite(str(fp_dir / f"f{idx}_{c['variante']}.jpg"), vis)
                    n_fp_img += 1

        if k % 10 == 0 or k == len(lista):
            print(f"  {k}/{len(lista)} fotogramas ({(time.perf_counter() - t0) / k:.2f} s/fotograma)")

    df = pd.DataFrame(filas)
    config.OUT_TELEMETRY.mkdir(parents=True, exist_ok=True)
    ruta_csv = config.OUT_TELEMETRY / f"{args.salida}.csv"
    df.to_csv(ruta_csv, index=False)

    pos = mejor_por_grupo(df[(df.tipo == "pos") & df.medible], ["frame", "marca", "superficie", "ratio"])
    neg = mejor_por_grupo(df[df.tipo == "neg"], ["frame", "marca", "ratio"]).copy()
    neg["area"] = neg.bw * neg.bh

    print("\n=== Recall (inliers >= umbral e IoU >= 0.5), mal_loc (detecta pero IoU < 0.5), "
          "FP_neg (frames x marcas sin logo válido con detección de >= 40x40 px) ===")
    tabla = []
    for ratio in RATIOS:
        p = pos[pos.ratio == ratio]
        n = neg[neg.ratio == ratio]
        for thr in UMBRALES:
            ok = (p.inliers >= thr) & (p.iou >= 0.5)
            fila = {"ratio": ratio, "umbral": thr}
            for (marca, sup), g in p.groupby(["marca", "superficie"]):
                fila[f"{marca}/{sup}"] = f"{int(ok[g.index].sum())}/{len(g)}"
            fila["IoU_medio"] = round(float(p.loc[ok, "iou"].mean()), 2) if ok.any() else None
            fila["mal_loc"] = int(((p.inliers >= thr) & (p.iou < 0.5)).sum())
            fp = (n.inliers >= thr) & (n.area >= config.MIN_LOGO_AREA_PX) & (n.by >= config.EXCLUDE_TOP_PX)
            fila["FP_neg"] = f"{int(fp.sum())}/{len(n)}"
            tabla.append(fila)
    print(pd.DataFrame(tabla).to_string(index=False))

    print("\n=== Diagnóstico (ratio 0.75): mejor candidato por caja positiva ===")
    p = pos[pos.ratio == 0.75]
    print(p.groupby(["marca", "superficie"]).agg(
        ancho_gt_mediano=("gw", "median"),
        inliers_mediana=("inliers", "median"),
        inliers_max=("inliers", "max"),
        buenos_mediana=("n_buenos", "median"),
    ).round(1).to_string())

    n75 = neg[neg.ratio == 0.75]
    print("\nNegativos: inliers máximos por fotograma y marca")
    print(n75.groupby("marca").inliers.describe(percentiles=[.5, .9, .99])[["50%", "90%", "99%", "max"]].to_string())

    print(f"\nCSV: {ruta_csv}")
    print(f"Imágenes de posibles falsos positivos: {fp_dir} ({n_fp_img})")


if __name__ == "__main__":
    main()