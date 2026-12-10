"""Prueba pequeña del Paso 3 (Etapa 4): Template Matching multiescala con bordes Canny."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

cv2.setNumThreads(2)  # PC sin GPU: limitar hilos para proteger CPU

from sponsortrack import config
from sponsortrack.ingestion.video_io import abrir_video, info_video, leer_fotograma
from sponsortrack.ingestion.logo_loader import load_logo
from sponsortrack.detection.color_prefilter import construir_modelo_color
from sponsortrack.detection.template_matching import (
    preparar_plantilla_canny,
    preprocesar_bordes_frame,
    detectar_mejor_template_marca,
)
from sponsortrack.geometry.homography import dibujar_contorno
from sponsortrack.evaluation.ground_truth import cargar_ground_truth
from sponsortrack.evaluation.metrics import iou_xywh

VIDEO = config.PROCESSED_DIR / "VideoTarget.mp4"
FRAME_FONDO = 1500
FRAMES_REALES = (3600, 1362, 16425)


def pegar_logo_escala(frame, archivo, solo_borde, ancho_px, pos_xy):
    img, mask = load_logo(config.LOGOS_DIR / archivo, solo_borde)
    x, y, bw, bh = cv2.boundingRect(mask)
    img_c = img[y : y + bh, x : x + bw]
    mask_c = mask[y : y + bh, x : x + bw]
    alto_dest = max(1, round(bh * (ancho_px / float(bw))))
    img_s = cv2.resize(img_c, (ancho_px, alto_dest), interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(mask_c, (ancho_px, alto_dest), interpolation=cv2.INTER_NEAREST)

    out = frame.copy()
    px, py = pos_xy
    roi = out[py : py + alto_dest, px : px + ancho_px]
    roi[mask_s > 0] = img_s[mask_s > 0]
    return out, (px, py, ancho_px, alto_dest)


def main():
    info = info_video(VIDEO)
    gt = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=info["n_frames"])
    cap = abrir_video(VIDEO)
    fondo = leer_fotograma(cap, FRAME_FONDO)

    plantillas = {m: [] for m in config.MARCAS_EVALUADAS}
    modelos_color = {}
    for marca in config.MARCAS_EVALUADAS:
        cfg = config.BRANDS[marca]
        for archivo in cfg["variantes"]:
            plantillas[marca].append(preparar_plantilla_canny(archivo, cfg["fondo_solo_borde"]))
            modelos_color[archivo] = construir_modelo_color(
                archivo, cfg["fondo_solo_borde"], espacio=config.COLOR_ESPACIO
            )

    print("== 1. Prueba sintética en marcas sin keypoints (Spotify y Nike) ==")
    print(f"{'marca':10s}{'archivo':26s}{'ancho_px':>9s}{'score':>8s}{'IoU':>8s}{'t_ms':>8s}")
    for marca in ("spotify", "nike"):
        archivo = config.BRANDS[marca]["variantes"][0]
        solo_borde = config.BRANDS[marca]["fondo_solo_borde"]
        for ancho_px in (60, 120):
            img_test, gt_box = pegar_logo_escala(fondo, archivo, solo_borde, ancho_px, (850, 520))
            t0 = time.perf_counter()
            cache = preprocesar_bordes_frame(img_test)
            res = detectar_mejor_template_marca(
                img_test,
                plantillas[marca],
                edges_frame_cache=cache,
                umbral_score=0.35,
                modelos_color_por_variante=modelos_color,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if res is None:
                print(f"{marca:10s}{archivo:26s}{ancho_px:9d}{'-':>8s}{0.0:8.2f}{dt_ms:8.1f}")
            else:
                iou = iou_xywh(res.bbox, gt_box)
                print(f"{marca:10s}{archivo:26s}{ancho_px:9d}{res.score_final:8.3f}{iou:8.2f}{dt_ms:8.1f}")

    print("\n== 2. Evaluación en fotogramas reales con Ground Truth ==")
    print(f"{'frame':8s}{'marca':10s}{'variante':24s}{'score':>8s}{'IoU':>8s}{'pred_bbox':>22s}{'gt_bbox':>22s}")
    colores = {"fcb": (0, 220, 0), "spotify": (0, 220, 255), "nike": (255, 180, 0)}

    for f_idx in FRAMES_REALES:
        frame = leer_fotograma(cap, f_idx)
        t0 = time.perf_counter()
        cache = preprocesar_bordes_frame(frame)
        dt_prep = (time.perf_counter() - t0) * 1000.0

        cajas_f = gt.cajas[gt.cajas.frame == f_idx]
        gt_por_marca = {r.marca: (r.x, r.y, r.w, r.h) for r in cajas_f.itertuples()}
        vis = frame.copy()

        for marca in config.MARCAS_EVALUADAS:
            umbral = config.TM_UMBRALES_MARCA.get(marca, config.TM_UMBRAL_SCORE)
            res = detectar_mejor_template_marca(
                frame,
                plantillas[marca],
                edges_frame_cache=cache,
                umbral_score=umbral,
                modelos_color_por_variante=modelos_color,
            )
            gt_box = gt_por_marca.get(marca)
            if res is None:
                print(f"{f_idx:<8d}{marca:10s}{'-':24s}{'-':>8s}{0.0:8.2f}{'None':>22s}{str(gt_box):>22s}")
            else:
                iou = iou_xywh(res.bbox, gt_box) if gt_box is not None else 0.0
                print(
                    f"{f_idx:<8d}{marca:10s}{res.variante:24s}{res.score_final:8.3f}"
                    f"{iou:8.2f}{str(res.bbox):>22s}{str(gt_box):>22s}"
                )
                dibujar_contorno(vis, res.deteccion, color=colores[marca], etiqueta=marca.upper())

        print(f"  [frame {f_idx}: preprocesado bordes Canny = {dt_prep:.1f} ms]")
        if f_idx == 1362:
            config.OUT_FIGURES.mkdir(parents=True, exist_ok=True)
            salida = config.OUT_FIGURES / "test_template_matching_1362.jpg"
            cv2.imwrite(str(salida), vis)
            print(f"  Imagen diagnóstica guardada en: {salida}")


if __name__ == "__main__":
    main()