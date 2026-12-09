"""Entrada/salida de video: normalización a FPS constante con FFmpeg y lectura de fotogramas."""
import subprocess
import os
import sys
from pathlib import Path



import cv2
import imageio_ffmpeg

from sponsortrack import config


# --- Tiempo <-> fotograma -------------------------------------------------
def segundos_a_frame(t_s: float, fps: float = config.TARGET_FPS) -> int:
    return int(round(t_s * fps))


def frame_a_segundos(frame: int, fps: float = config.TARGET_FPS) -> float:
    return frame / fps


# --- Normalización con FFmpeg ---------------------------------------------
def ffmpeg_exe() -> str:
    """Ruta al binario de FFmpeg que trae imageio-ffmpeg (no requiere instalar nada más)."""
    return imageio_ffmpeg.get_ffmpeg_exe()


def normalizar_video(src, dst, fps: int = config.TARGET_FPS, crf: int = 20, preset: str = "veryfast",
                     hilos: int = 2, prioridad_baja: bool = True, velocidad_max: float | None = None) -> Path:
    """Reescribe el video a `fps` constantes, sin recortar ni reescalar. Se descarta el audio.

    hilos: núcleos que puede usar FFmpeg (menos hilos = menos calor, más tiempo).
    velocidad_max: tope en múltiplos de tiempo real (p. ej. 2.0); None = sin tope.
    Escribe a un archivo temporal y lo renombra solo si termina bien.
    """
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp" + dst.suffix)

    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-threads", str(hilos)]
    if velocidad_max:
        cmd += ["-readrate", str(velocidad_max)]
    cmd += [
        "-i", str(src),
        "-vf", f"fps={fps}",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-threads", str(hilos),
        "-pix_fmt", "yuv420p",
        "-an",
        str(tmp),
    ]

    kwargs = {}
    if prioridad_baja:
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS
        else:
            kwargs["preexec_fn"] = lambda: os.nice(10)

    try:
        subprocess.run(cmd, check=True, **kwargs)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


# --- Lectura con OpenCV ---------------------------------------------------
def abrir_video(path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"OpenCV no pudo abrir {path}")
    return cap


def info_video(path) -> dict:
    cap = abrir_video(path)
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),   # estimado por el contenedor
        "ancho": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "alto": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    info["duracion_s"] = info["n_frames"] / info["fps"] if info["fps"] else 0.0
    return info


def contar_fotogramas_exacto(path) -> int:
    """Cuenta leyendo todo el video (tarda ~1-2 min en 17 min de 1080p)."""
    cap = abrir_video(path)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def leer_fotogramas(path, inicio: int = 0, fin: int | None = None, paso: int = 1):
    """Generador secuencial de (indice, fotograma BGR). `fin` es exclusivo."""
    cap = abrir_video(path)
    try:
        if inicio:
            cap.set(cv2.CAP_PROP_POS_FRAMES, inicio)
        idx = inicio
        while fin is None or idx < fin:
            if (idx - inicio) % paso == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx, frame
            elif not cap.grab():
                break
            idx += 1
    finally:
        cap.release()


def leer_fotograma(cap: cv2.VideoCapture, idx: int):
    """Acceso aleatorio a un fotograma (para anotar cajas). Recibe un VideoCapture ya abierto."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        raise IndexError(f"No se pudo leer el fotograma {idx}")
    return frame
