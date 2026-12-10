import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

cv2.setNumThreads(2)  # PC sin GPU: pocos hilos

from sponsortrack import config
from sponsortrack.ingestion.video_io import abrir_video, leer_fotograma
from sponsortrack.detection.features import crear_detector, preparar_referencia, extraer_frame
from sponsortrack.detection.matcher import emparejar
from sponsortrack.geometry.homography import estimar_homografia, dibujar_contorno

VIDEO = config.PROCESSED_DIR / "VideoTarget.mp4"
FRAME_FONDO = 1500    # fotograma real cualquiera donde pegar los logos
FRAME_ROTULO = 3600   # ~02:24, rótulo de gol con escudo FCB


def detectar(frame, ref, sift):
    kps, desc = extraer_frame(frame, sift)
    buenos = emparejar(ref.desc, desc)
    return estimar_homografia(ref.kps, kps, buenos, ref.esquinas), len(buenos)


def pegar_logo(frame, ref, M3):
    alto, ancho = frame.shape[:2]
    img_w = cv2.warpPerspective(ref.img, M3, (ancho, alto), flags=cv2.INTER_LINEAR)
    m_w = cv2.warpPerspective(ref.mascara, M3, (ancho, alto), flags=cv2.INTER_NEAREST)
    out = frame.copy()
    out[m_w > 0] = img_w[m_w > 0]
    return out


def main():
    sift = crear_detector("sift")
    cap = abrir_video(VIDEO)
    # Asumo que leer_fotograma(cap, idx) devuelve el fotograma BGR; ajusta esta línea si no.
    fondo = leer_fotograma(cap, FRAME_FONDO)
    rotulo = leer_fotograma(cap, FRAME_ROTULO)

    refs = {}
    for marca, cfg in config.BRANDS.items():
        for archivo in cfg["variantes"]:
            refs[archivo] = preparar_referencia(archivo, cfg["fondo_solo_borde"], sift)

    print("== Parte 1: logo pegado (rotado 15°) en un fotograma real ==")
    print(f"{'referencia':24s}{'escala':>7s}{'ancho px':>9s}{'buenos':>8s}{'inliers':>8s}{'err esq px':>11s}")
    for archivo, ref in refs.items():
        h, w = ref.img.shape[:2]
        for escala in (1.0, 0.6, 0.4):
            M = cv2.getRotationMatrix2D((w / 2, h / 2), 15, escala)
            M[:, 2] += (900 - w / 2, 500 - h / 2)
            M3 = np.vstack([M, [0, 0, 1]])
            esperado = cv2.perspectiveTransform(ref.esquinas, M3).reshape(4, 2)
            det, n_buenos = detectar(pegar_logo(fondo, ref, M3), ref, sift)
            if det is None:
                print(f"{archivo:24s}{escala:7.1f}{int(w * escala):9d}{n_buenos:8d}{'-':>8s}{'sin det.':>11s}")
                continue
            err = float(np.linalg.norm(det.cuadrilatero - esperado, axis=1).mean())
            print(f"{archivo:24s}{escala:7.1f}{int(w * escala):9d}{n_buenos:8d}{det.inliers:8d}{err:11.2f}")
            if archivo == "fcb_clasico.png" and escala == 1.0:
                assert err < 3.0, f"error de esquinas demasiado alto: {err:.2f}px"
    print("OK parte 1 (fcb_clasico a escala 1.0 recupera las esquinas)\n")

    print("== Parte 2: escudo FCB en el rótulo de gol (fotograma real) ==")
    mejor = None
    for archivo in config.BRANDS["fcb"]["variantes"]:
        t0 = time.perf_counter()
        det, n_buenos = detectar(rotulo, refs[archivo], sift)
        dt = time.perf_counter() - t0
        print(f"{archivo}: buenos={n_buenos} det={'sí' if det else 'no'} "
              f"inliers={det.inliers if det else 0} bbox={det.bbox if det else None} ({dt:.2f} s)")
        if det and (mejor is None or det.inliers > mejor[1].inliers):
            mejor = (archivo, det)
    vis = rotulo.copy()
    if mejor:
        dibujar_contorno(vis, mejor[1], etiqueta=mejor[0])
    config.OUT_FIGURES.mkdir(parents=True, exist_ok=True)
    salida = config.OUT_FIGURES / "test_detector_rotulo.jpg"
    cv2.imwrite(str(salida), vis)
    print(f"Imagen guardada en {salida}")


if __name__ == "__main__":
    main()