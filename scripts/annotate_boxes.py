"""Etapa 2: anota cajas del ground truth con cv2.selectROI -> data/annotations/cajas.csv

Muestrea fotogramas dentro de los intervalos válidos y, para cada marca activa en ese
fotograma, pide dibujar UNA caja (la instancia más grande y clara). Es reanudable:
lo ya guardado no se vuelve a pedir.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sponsortrack import config
from sponsortrack.evaluation.ground_truth import cargar_ground_truth, resumen
from sponsortrack.ingestion import video_io

VIDEO = config.PROCESSED_DIR / "VideoTarget.mp4"
CSV_CAJAS = config.ANNOTATIONS_DIR / "cajas.csv"
COLUMNAS = ["frame", "marca", "superficie", "x", "y", "w", "h"]
VENTANA = "annotate_boxes"
MARGEN_S = 0.5      # se evitan los bordes de los intervalos (la anotación tiene precisión de 1 s)


def muestrear_fotogramas(validos, n, seed, fps=config.TARGET_FPS):
    """n fotogramas repartidos por todos los intervalos válidos (uno al azar por tramo)."""
    frames = set()
    for _, r in validos.iterrows():
        ini, fin = int(r["inicio_f"]), int(r["fin_f"])
        m = min(int(MARGEN_S * fps), (fin - ini) // 4)
        frames.update(range(ini + m, fin - m))
    frames = sorted(frames)
    n = min(n, len(frames))
    rng = np.random.default_rng(seed)
    return sorted(int(rng.choice(c)) for c in np.array_split(frames, n))


def marcas_activas(validos, frame):
    act = validos[(validos["inicio_f"] <= frame) & (frame < validos["fin_f"])]
    return sorted({(r["marca"], r["superficie"]) for _, r in act.iterrows()})


def leer_hechos(path):
    if not path.exists():
        return set()
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {(int(r["frame"]), r["marca"].strip().lower(), r["superficie"].strip().lower())
                for r in csv.DictReader(f)}


def _vista(img, escala):
    return cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA) if escala != 1 else img.copy()


def pedir_caja(img, titulo, escala):
    """Devuelve (x, y, w, h) a resolución original, o None si se omite."""
    vista = _vista(img, escala)
    y_top = int(config.EXCLUDE_TOP_PX * escala)
    cv2.line(vista, (0, y_top), (vista.shape[1], y_top), (0, 0, 255), 1)      # fin de la franja ignorada
    cv2.putText(vista, titulo, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    x, y, w, h = cv2.selectROI(VENTANA, vista, showCrosshair=False, fromCenter=False, printNotice=False)
    if w == 0 or h == 0:
        return None
    x, y, w, h = (int(round(v / escala)) for v in (x, y, w, h))
    x, y = max(0, x), max(0, y)
    return x, y, min(w, config.REF_WIDTH - x), min(h, config.REF_HEIGHT - y)


def revisar(gt, escala):
    """Muestra cada caja guardada dibujada sobre su fotograma (para comprobar las coordenadas)."""
    if gt.cajas is None or gt.cajas.empty:
        print("Aún no hay cajas que revisar.")
        return
    cap = video_io.abrir_video(VIDEO)
    try:
        for k, (_, r) in enumerate(gt.cajas.iterrows(), 1):
            img = video_io.leer_fotograma(cap, int(r["frame"]))
            x, y, w, h = (int(r[c]) for c in ("x", "y", "w", "h"))
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            vista = _vista(img, escala)
            txt = f"[{k}/{len(gt.cajas)}] frame {int(r['frame'])} {r['marca']}/{r['superficie']} {w}x{h}px  (tecla=siguiente, ESC=salir)"
            cv2.putText(vista, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(VENTANA, vista)
            if cv2.waitKey(0) == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30, help="fotogramas a muestrear (elige uno y no lo cambies)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--escala", type=float, default=0.8, help="tamaño de la ventana (baja a 0.6 si no cabe)")
    ap.add_argument("--seco", action="store_true", help="solo muestra qué se pediría, sin abrir ventanas")
    ap.add_argument("--revisar", action="store_true", help="muestra las cajas guardadas dibujadas")
    args = ap.parse_args()

    info = video_io.info_video(VIDEO)
    fps = info["fps"]
    gt = cargar_ground_truth(n_frames=info["n_frames"])      # valida las anotaciones antes de empezar
    if args.revisar:
        revisar(gt, args.escala)
        return 0

    validos = gt.validos
    frames = muestrear_fotogramas(validos, args.n, args.seed, fps)
    hechos = leer_hechos(CSV_CAJAS)
    plan = [(fr, [t for t in marcas_activas(validos, fr) if (fr, *t) not in hechos]) for fr in frames]
    plan = [(fr, t) for fr, t in plan if t]
    print(f"{sum(len(t) for _, t in plan)} cajas pendientes en {len(plan)} fotogramas "
          f"({len(hechos)} ya guardadas).")
    if args.seco:
        for fr, t in plan:
            print(f"  frame {fr:6d} ({fr / fps:7.1f} s): " + ", ".join(f"{m}/{s}" for m, s in t))
        return 0
    if not plan:
        print(resumen(gt))
        return 0

    print("Dibuja la caja ajustada al logo (el más grande y claro). ENTER = guardar, C = omitir. "
          "Para parar: Ctrl+C en la terminal (lo guardado se conserva).")
    nuevo = not CSV_CAJAS.exists()
    try:
        with open(CSV_CAJAS, "a", newline="", encoding="utf-8") as f:
            if not nuevo and not CSV_CAJAS.read_bytes().endswith(b"\n"):
                f.write("\n")
            w = csv.writer(f)
            if nuevo:
                w.writerow(COLUMNAS)
            cap = video_io.abrir_video(VIDEO)
            for k, (fr, tareas) in enumerate(plan, 1):
                img = video_io.leer_fotograma(cap, fr)
                for m, s in tareas:
                    titulo = f"[{k}/{len(plan)}] frame {fr} ({fr / fps:.1f}s)  {m.upper()} / {s}"
                    caja = pedir_caja(img, titulo, args.escala)
                    if caja:
                        w.writerow([fr, m, s, *caja])
                        f.flush()
            cap.release()
    except KeyboardInterrupt:
        print("\nInterrumpido; lo ya guardado se conserva.")
    finally:
        cv2.destroyAllWindows()

    print()
    print(resumen(cargar_ground_truth(n_frames=info["n_frames"])))   # valida las cajas guardadas
    return 0


if __name__ == "__main__":
    sys.exit(main())