"""Prueba pequeña del Paso 4 (Etapa 4): integración unificada de métodos en pipeline."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2

cv2.setNumThreads(2)  # PC sin GPU: limitar hilos para proteger CPU

from sponsortrack import config
from sponsortrack.ingestion.video_io import abrir_video, info_video, leer_fotograma
from sponsortrack.pipeline import preparar_recursos_deteccion, detectar_en_fotograma
from sponsortrack.geometry.homography import Deteccion, dibujar_contorno
from sponsortrack.evaluation.ground_truth import cargar_ground_truth
from sponsortrack.evaluation.metrics import iou_xywh

VIDEO = config.PROCESSED_DIR / "VideoTarget.mp4"
FRAMES_PRUEBA = (3600, 1362, 16425)


def main():
    info = info_video(VIDEO)
    gt = cargar_ground_truth(fps=config.TARGET_FPS, n_frames=info["n_frames"])
    cap = abrir_video(VIDEO)
    frames = {f: leer_fotograma(cap, f) for f in FRAMES_PRUEBA}

    recursos_por_metodo = {
        m: preparar_recursos_deteccion(metodo=m) for m in config.METODOS_DETECCION
    }

    print("== Comparativa unificada por método (salida estándar Deteccion) ==")
    print(f"{'frame':8s}{'metodo':10s}{'t_ms':>8s}{'marcas_detectadas'}")
    for f_idx, frame in frames.items():
        cajas_f = gt.cajas[gt.cajas.frame == f_idx]
        gt_por_marca = {r.marca: (r.x, r.y, r.w, r.h) for r in cajas_f.itertuples()}

        for m, rec in recursos_por_metodo.items():
            t0 = time.perf_counter()
            dets = detectar_en_fotograma(frame, rec)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            resumen = []
            for marca, (clave, det) in dets.items():
                assert isinstance(det, Deteccion)
                assert len(det.bbox) == 4 and det.cuadrilatero.shape == (4, 2)
                gt_box = gt_por_marca.get(marca)
                iou_txt = f" IoU={iou_xywh(det.bbox, gt_box):.2f}" if gt_box else ""
                resumen.append(f"{marca}({clave}, inl={det.inliers}{iou_txt})")

            txt = ", ".join(resumen) if resumen else "ninguna"
            print(f"{f_idx:<8d}{m:10s}{dt_ms:8.1f}  {txt}")

        if f_idx == 1362:
            vis = frame.copy()
            dets_hib = detectar_en_fotograma(frame, recursos_por_metodo["hibrido"])
            colores = {"fcb": (0, 220, 0), "spotify": (0, 200, 255), "nike": (255, 180, 0)}
            for marca, (_, det) in dets_hib.items():
                dibujar_contorno(vis, det, color=colores[marca], etiqueta=marca.upper())
            config.OUT_FIGURES.mkdir(parents=True, exist_ok=True)
            out_img = config.OUT_FIGURES / "test_etapa4_hibrido_1362.jpg"
            cv2.imwrite(str(out_img), vis)
            print(f"  -> Imagen híbrida guardada en: {out_img}")


if __name__ == "__main__":
    main()