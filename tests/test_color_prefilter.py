"""Prueba pequeña del Paso 2 (Etapa 4): prefiltro cromático HSV y CIE Lab."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2

cv2.setNumThreads(2)  # PC sin GPU: limitar hilos para proteger CPU

from sponsortrack import config
from sponsortrack.ingestion.video_io import abrir_video, info_video, leer_fotograma
from sponsortrack.detection.color_prefilter import (
    construir_modelo_color,
    extraer_rois_color,
    validar_bbox_color,
    dibujar_rois_color,
)
from sponsortrack.evaluation.ground_truth import cargar_ground_truth

VIDEO = config.PROCESSED_DIR / "VideoTarget.mp4"
FRAME_ROTULO = 3600
FRAME_ESCENA = 1362


def _caja_cubierta_por_rois(gt_box, rois):
    """Comprueba si el centro de gt_box cae dentro de alguna ROI candidata."""
    gx, gy, gw, gh = gt_box
    cx, cy = gx + gw / 2.0, gy + gh / 2.0
    for rx, ry, rw, rh in rois:
        if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
            return True
    return False


def main():
    info = info_video(VIDEO)
    gt = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=info["n_frames"])
    cap = abrir_video(VIDEO)
    rotulo = leer_fotograma(cap, FRAME_ROTULO)
    escena = leer_fotograma(cap, FRAME_ESCENA)

    print("== 1. Perfil cromático offline por variante (HSV vs Lab) ==")
    print(f"{'archivo':26s}{'HSV_croma':>11s}{'HSV_acrom':>11s}{'Lab_croma':>11s}{'Lab_acrom':>11s}")
    modelos = {"hsv": {}, "lab": {}}
    for marca in config.MARCAS_EVALUADAS:
        cfg = config.BRANDS[marca]
        for archivo in cfg["variantes"]:
            m_hsv = construir_modelo_color(archivo, cfg["fondo_solo_borde"], espacio="hsv")
            m_lab = construir_modelo_color(archivo, cfg["fondo_solo_borde"], espacio="lab")
            modelos["hsv"][archivo] = (marca, m_hsv)
            modelos["lab"][archivo] = (marca, m_lab)
            print(
                f"{archivo:26s}"
                f"{m_hsv.fraccion_cromatica:11.2f}{str(m_hsv.es_acromatico):>11s}"
                f"{m_lab.fraccion_cromatica:11.2f}{str(m_lab.es_acromatico):>11s}"
            )

    print("\n== 2. Extracción de ROIs candidatas en fotogramas reales (espacio HSV) ==")
    print(f"{'frame':12s}{'variante':26s}{'n_rois':>8s}{'t_ms':>8s}{'rois_top3'}")
    rois_escena_por_marca = {m: [] for m in config.MARCAS_EVALUADAS}

    for etiqueta, frame in (("rotulo_3600", rotulo), ("escena_1362", escena)):
        for archivo, (marca, mod) in modelos["hsv"].items():
            t0 = time.perf_counter()
            rois = extraer_rois_color(frame, mod, permitir_fallback_acromatico=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            print(f"{etiqueta:12s}{archivo:26s}{len(rois):8d}{dt_ms:8.2f}  {rois[:3]}")
            if etiqueta == "escena_1362":
                rois_escena_por_marca[marca].extend(rois)

    print("\n== 3. Cobertura de cajas Ground Truth en escena_1362 ==")
    cajas_1362 = gt.cajas[gt.cajas.frame == FRAME_ESCENA]
    for row in cajas_1362.itertuples():
        gt_box = (row.x, row.y, row.w, row.h)
        cubierta = _caja_cubierta_por_rois(gt_box, rois_escena_por_marca.get(row.marca, []))
        # Validar también cobertura cromática directa dentro de la caja anotada
        coberturas = []
        for archivo in config.BRANDS[row.marca]["variantes"]:
            _, mod = modelos["hsv"][archivo]
            ok, cob = validar_bbox_color(escena, gt_box, mod)
            coberturas.append(f"{archivo[:-4]}:{cob:.2f}({'OK' if ok else 'NO'})")
        print(
            f"  {row.marca:8s} gt={gt_box} | cubierta_por_ROI={cubierta} | "
            + ", ".join(coberturas)
        )

    vis = escena.copy()
    colores = {"fcb": (0, 220, 0), "spotify": (0, 220, 255), "nike": (255, 180, 0)}
    for marca, rois in rois_escena_por_marca.items():
        dibujar_rois_color(vis, rois, color=colores[marca], etiqueta=marca.upper())
    config.OUT_FIGURES.mkdir(parents=True, exist_ok=True)
    salida = config.OUT_FIGURES / "test_color_prefilter_1362.jpg"
    cv2.imwrite(str(salida), vis)
    print(f"\nImagen diagnóstica guardada en: {salida}")


if __name__ == "__main__":
    main()