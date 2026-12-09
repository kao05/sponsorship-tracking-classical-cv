"""Etapa 2: normaliza un video a FPS constantes -> data/processed/ y verifica el resultado."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sponsortrack import config
from sponsortrack.ingestion import video_io


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", nargs="?", default="VideoTarget.mp4",
                    help="nombre dentro de data/videos/ o ruta completa")
    ap.add_argument("--fps", type=int, default=config.TARGET_FPS)
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--hilos", type=int, default=2, help="núcleos para FFmpeg (menos = menos calor)")
    ap.add_argument("--velocidad", type=float, default=None,
                    help="tope en múltiplos de tiempo real, p. ej. 2 (opcional)")
    ap.add_argument("--forzar", action="store_true", help="rehacer aunque ya exista la salida")
    ap.add_argument("--exacto", action="store_true",
                    help="además cuenta fotogramas leyendo ambos videos completos (más lento)")
    args = ap.parse_args()

    src = Path(args.video)
    if not src.exists():
        src = config.VIDEOS_DIR / args.video
    dst = config.PROCESSED_DIR / src.name

    if dst.exists() and not args.forzar:
        print(f"Ya existe {dst}; se omite la conversión (usa --forzar para rehacerla).")
    else:
        t0 = time.time()
        video_io.normalizar_video(src, dst, fps=args.fps, crf=args.crf,hilos=args.hilos, velocidad_max=args.velocidad)
        print(f"Normalizado en {time.time() - t0:.0f} s -> {dst} ({dst.stat().st_size / 1e6:.0f} MB)")

    a, b = video_io.info_video(src), video_io.info_video(dst)
    print(f"original : {a}")
    print(f"procesado: {b}")
    if args.exacto:
        a["n_frames"] = video_io.contar_fotogramas_exacto(src)
        b["n_frames"] = video_io.contar_fotogramas_exacto(dst)
        print(f"conteo exacto -> original: {a['n_frames']}  procesado: {b['n_frames']}")

    checks = {
        "fps == objetivo": abs(b["fps"] - args.fps) < 0.01,
        "fotogramas (+-1)": abs(b["n_frames"] - a["n_frames"]) <= 1,
        "misma resolución": (a["ancho"], a["alto"]) == (b["ancho"], b["alto"]),
    }
    for nombre, ok in checks.items():
        print(f"[{'OK' if ok else 'FALLA'}] {nombre}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())