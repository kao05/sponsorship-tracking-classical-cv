import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sponsortrack import config
from sponsortrack.evaluation import ground_truth as gtm
from sponsortrack.ingestion import video_io


def test_datos_reales():
    n = video_io.info_video(config.PROCESSED_DIR / "VideoTarget.mp4")["n_frames"]
    gt = gtm.cargar_ground_truth(n_frames=n)
    print(gtm.resumen(gt))


def test_detecta_errores():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "segmentos.csv").write_text("inicio,fin\n0:00,0:30\n", encoding="utf-8")
        (d / "intervalos.csv").write_text(
            "marca,superficie,inicio,fin,tamano,nota\n"
            "fcb ,escena,0:05,0:10,medio ,espacios: se toleran\n"
            "nike,escena,0:05:00,0:10,grande,hora de Excel: error\n"
            "spotify,escena,0:20,0:40,grande,fuera del segmento: error\n"
            "adidas,escena,0:01,0:02,grande,marca desconocida: error\n",
            encoding="utf-8")
        try:
            gtm.cargar_ground_truth(intervalos=d / "intervalos.csv", segmentos=d / "segmentos.csv",
                                    cajas=d / "cajas.csv")
        except ValueError as e:
            msg = str(e)
            assert "m:ss" in msg and "fuera de los segmentos" in msg and "adidas" in msg, msg
            print("Errores detectados correctamente:\n" + msg)
        else:
            raise AssertionError("debió fallar con anotaciones inválidas")


if __name__ == "__main__":
    test_detecta_errores()
    print("\n--- datos reales ---")
    test_datos_reales()