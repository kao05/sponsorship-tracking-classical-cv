import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sponsortrack import config
from sponsortrack.ingestion import video_io

VIDEO = config.PROCESSED_DIR / "VideoTarget.mp4"


def test_lectura():
    # 1) el acceso aleatorio devuelve el mismo fotograma que la lectura secuencial
    secuencial = None
    for idx, frame in video_io.leer_fotogramas(VIDEO, 0, 1001):
        secuencial = frame
    cap = video_io.abrir_video(VIDEO)
    aleatorio = video_io.leer_fotograma(cap, 1000)
    cap.release()
    assert secuencial.shape == (1080, 1920, 3)
    diff = np.abs(secuencial.astype(int) - aleatorio.astype(int)).mean()
    assert diff < 1.0, f"el seek no es exacto (diferencia media {diff:.2f})"

    # 2) inicio, fin y paso del generador
    idxs = [i for i, _ in video_io.leer_fotogramas(VIDEO, 500, 510, paso=2)]
    assert idxs == [500, 502, 504, 506, 508], idxs

    # 3) conversión tiempo <-> fotograma
    assert video_io.segundos_a_frame(2.5) == 62 or video_io.segundos_a_frame(2.5) == 63
    assert video_io.frame_a_segundos(50) == 2.0
    print("test_video_io: OK")


if __name__ == "__main__":
    test_lectura()