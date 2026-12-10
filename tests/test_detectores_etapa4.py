"""Prueba pequeña del Paso 1 (Etapa 4): comparación unificada de SIFT, ORB y AKAZE."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

cv2.setNumThreads(2)  # PC sin GPU: limitar hilos para proteger CPU

from sponsortrack import config
from sponsortrack.ingestion.video_io import abrir_video, leer_fotograma
from sponsortrack.detection.features import crear_detector, preparar_referencia, extraer_frame
from sponsortrack.detection.matcher import emparejar
from sponsortrack.geometry.homography import estimar_homografia

VIDEO = config.PROCESSED_DIR / "VideoTarget.mp4"
FRAME_FONDO = 1500
FRAME_ROTULO = 3600   # rótulo televisivo con escudo FCB (~120x124 px)
FRAME_ESCENA = 1362   # primer plano con escudo FCB en camiseta (~80x84 px)


def pegar_logo(frame, ref, M3):
    alto, ancho = frame.shape[:2]
    img_w = cv2.warpPerspective(ref.img, M3, (ancho, alto), flags=cv2.INTER_LINEAR)
    m_w = cv2.warpPerspective(ref.mascara, M3, (ancho, alto), flags=cv2.INTER_NEAREST)
    out = frame.copy()
    out[m_w > 0] = img_w[m_w > 0]
    return out


def main():
    cap = abrir_video(VIDEO)
    fondo = leer_fotograma(cap, FRAME_FONDO)
    rotulo = leer_fotograma(cap, FRAME_ROTULO)
    escena = leer_fotograma(cap, FRAME_ESCENA)

    detectores = {m: crear_detector(m) for m in config.DETECTORES_DISPONIBLES}
    refs = {m: {} for m in config.DETECTORES_DISPONIBLES}

    print("== 1. Keypoints offline por variante (@160 px) ==")
    print(f"{'archivo':26s}{'SIFT':>8s}{'ORB':>8s}{'AKAZE':>8s}")
    for marca in config.MARCAS_EVALUADAS:
        cfg = config.BRANDS[marca]
        for archivo in cfg["variantes"]:
            for m, det in detectores.items():
                refs[m][archivo] = preparar_referencia(archivo, cfg["fondo_solo_borde"], det)
            print(
                f"{archivo:26s}"
                f"{len(refs['sift'][archivo].kps):8d}"
                f"{len(refs['orb'][archivo].kps):8d}"
                f"{len(refs['akaze'][archivo].kps):8d}"
            )

    print("\n== 2. Logo sintético rotado 15° (fcb_clasico.png) ==")
    print(f"{'metodo':10s}{'escala':>8s}{'buenos':>8s}{'inliers':>9s}{'err_px':>9s}{'t_ms':>9s}")
    for m, det in detectores.items():
        ref = refs[m]["fcb_clasico.png"]
        h, w = ref.img.shape[:2]
        for escala in (1.0, 0.6):
            M = cv2.getRotationMatrix2D((w / 2, h / 2), 15, escala)
            M[:, 2] += (900 - w / 2, 500 - h / 2)
            M3 = np.vstack([M, [0, 0, 1]])
            esperado = cv2.perspectiveTransform(ref.esquinas, M3).reshape(4, 2)
            img_test = pegar_logo(fondo, ref, M3)

            t0 = time.perf_counter()
            kps, desc = extraer_frame(img_test, det)
            buenos = emparejar(ref.desc, desc, metodo=m)
            res = estimar_homografia(ref.kps, kps, buenos, ref.esquinas)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            if res is None:
                print(f"{m:10s}{escala:8.1f}{len(buenos):8d}{'-':>9s}{'-':>9s}{dt_ms:9.1f}")
            else:
                err = float(np.linalg.norm(res.cuadrilatero - esperado, axis=1).mean())
                print(f"{m:10s}{escala:8.1f}{len(buenos):8d}{res.inliers:9d}{err:9.2f}{dt_ms:9.1f}")

    print("\n== 3. Fotogramas reales: rótulo (3600) vs camiseta en escena (1362) ==")
    print(f"{'frame':12s}{'metodo':10s}{'t_ext_ms':>10s}{'buenos_fcb':>12s}{'inl_fcb':>9s}{'bbox':>24s}")
    for etiqueta, frame in (("rotulo_3600", rotulo), ("escena_1362", escena)):
        for m, det in detectores.items():
            t0 = time.perf_counter()
            kps, desc = extraer_frame(frame, det)
            dt_ext = (time.perf_counter() - t0) * 1000.0
            ref = refs[m]["fcb_clasico.png"]
            buenos = emparejar(ref.desc, desc, metodo=m)
            res = estimar_homografia(ref.kps, kps, buenos, ref.esquinas)
            inl = res.inliers if res else 0
            bbox = str(res.bbox) if res else "None"
            print(f"{etiqueta:12s}{m:10s}{dt_ext:10.1f}{len(buenos):12d}{inl:9d}{bbox:>24s}")


if __name__ == "__main__":
    main()