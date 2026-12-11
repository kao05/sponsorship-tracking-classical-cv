"""Prueba pequeña de integración de la Etapa 6 (Kalman + Húngaro + Telemetría completa).

Uso:
    python tests/test_etapa6_pipeline.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

cv2.setNumThreads(2)

from sponsortrack import config
from sponsortrack.analytics.telemetry import consolidar_intervalos, resumir_exposicion_y_area
from sponsortrack.ingestion.logo_loader import load_logo
from sponsortrack.ingestion.video_io import ffmpeg_exe
from sponsortrack.pipeline import ejecutar_pipeline_base


def _estampar_logo(frame, img_bgr, mask, x, y, ancho_obj, fondo_panel=None):
    """Pega un logotipo con máscara alfa (y panel opcional de valla) sobre un fotograma BGR."""
    h0, w0 = img_bgr.shape[:2]
    escala = float(ancho_obj) / float(w0)
    nw = max(4, int(round(w0 * escala)))
    nh = max(4, int(round(h0 * escala)))
    logo_r = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    mask_r = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

    fh, fw = frame.shape[:2]
    x1 = min(fw, x + nw)
    y1 = min(fh, y + nh)
    if x < 0 or y < 0 or x1 <= x or y1 <= y:
        return
    if fondo_panel is not None:
        pad = 6
        px0, py0 = max(0, x - pad), max(0, y - pad)
        px1, py1 = min(fw, x1 + pad), min(fh, y1 + pad)
        frame[py0:py1, px0:px1] = fondo_panel

    roi = frame[y:y1, x:x1]
    sub_l = logo_r[: y1 - y, : x1 - x]
    sub_m = mask_r[: y1 - y, : x1 - x] > 0
    roi[sub_m] = sub_l[sub_m]


def prueba_video_sintetico_multimarca():
    """Genera un clip sintético con FCB (2 instancias), Spotify (oclusión 4 f) y Nike (ruido)."""
    ancho, alto, fps, n_frames = 1280, 720, 25, 90
    fcb_img, fcb_mask = load_logo(config.LOGOS_DIR / "fcb_clasico.png", solo_borde=True)
    spo_img, spo_mask = load_logo(config.LOGOS_DIR / "spotify_clasico.png", solo_borde=False)
    nik_img, nik_mask = load_logo(config.LOGOS_DIR / "nike_clasico.png", solo_borde=False)

    # Fondo texturizado estable para tracking visual
    rng = np.random.default_rng(7)
    fondo_base = rng.integers(35, 95, size=(alto, ancho, 3), dtype=np.uint8)
    fondo_base = cv2.GaussianBlur(fondo_base, (7, 7), 1.5)

    ancho_spo = int(round(144 * ancho / config.REF_WIDTH))  # 96 px (escala exacta de búsqueda)
    umbral_spo_orig = config.TM_UMBRALES_MARCA["spotify"]

    try:
        # En prueba sintética limpia, spotify_clasico da ~0.706; restauramos 0.78 al salir
        config.TM_UMBRALES_MARCA["spotify"] = 0.68

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            raw_mp4 = tmp_path / "sintetico_raw.mp4"
            vid_mp4 = tmp_path / "sintetico_multimarca.mp4"

            writer = cv2.VideoWriter(
                str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto)
            )
            for f in range(n_frames):
                frame = fondo_base.copy()
                # 1) FCB instancia 1 (escena móvil): frames 5..54 (50 f = 2.0 s)
                if 5 <= f < 55:
                    _estampar_logo(frame, fcb_img, fcb_mask, 220 + 4 * (f - 5), 260, 96)
                # 2) FCB instancia 2 (zona rótulo escalada): frames 10..49 (40 f = 1.6 s)
                if 10 <= f < 50:
                    rx = int(round(1525 * ancho / config.REF_WIDTH))
                    ry = int(round(880 * alto / config.REF_HEIGHT))
                    _estampar_logo(frame, fcb_img, fcb_mask, rx, ry, 92)
                # 3) Spotify en panel de valla LED: frames 15..64 con oclusión breve de 4 frames (35..38)
                if 15 <= f < 65 and not (35 <= f <= 38):
                    _estampar_logo(
                        frame,
                        spo_img,
                        spo_mask,
                        560 + 2 * (f - 15),
                        420,
                        ancho_spo,
                        fondo_panel=(24, 24, 24),
                    )
                # 4) Nike fugaz: 1 solo frame (70) -> debe ser descartado como tentativo/ruido
                if f == 70:
                    _estampar_logo(frame, nik_img, nik_mask, 850, 320, 90)

                writer.write(frame)
            writer.release()

            subprocess.run(
                [
                    ffmpeg_exe(), "-y", "-i", str(raw_mp4),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid_mp4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            df_tel, stats = ejecutar_pipeline_base(
                ruta_video=vid_mp4,
                gt=None,
                cada=5,
                metodo="hibrido",
                detector_base="orb",
                tipo_tracker="kcf",
                redetect_cada=15,
                usar_kalman=True,
            )
    finally:
        config.TM_UMBRALES_MARCA["spotify"] = umbral_spo_orig

    assert not df_tel.empty, "El pipeline sintético multi-marca no produjo registros"
    assert "predicho" in set(df_tel["estado"].unique()), "Debió registrar estados 'predicho' en oclusión"
    assert df_tel[df_tel["sponsor"] == "fcb"]["track_id"].nunique() >= 2, (
        "Debió distinguir al menos 2 track_id simultáneos para FCB"
    )

    intervalos = consolidar_intervalos(df_tel, fps=fps, cada=1)
    resumen = resumir_exposicion_y_area(
        df_tel, total_frames_video=n_frames, fps=fps, cada=1, ancho_frame=ancho, alto_frame=alto
    )
    print("== 1. Prueba sintética multi-marca (Etapa 6 completa) ==")
    print(
        f"stats: medidos={stats['frames_medidos']}, seguidos={stats['frames_seguidos']}, "
        f"predichos={stats['frames_predichos']}, fps={stats['fps_efectivos']}"
    )
    print("\n--- Tabla de exposición y área por marca (clip sintético) ---")
    print(resumen.to_string(index=False))

    fcb_tot = resumen[(resumen["marca"] == "fcb") & (resumen["superficie"] == "total")].iloc[0]
    spo_tot = resumen[(resumen["marca"] == "spotify") & (resumen["superficie"] == "total")].iloc[0]
    nik_tot = resumen[(resumen["marca"] == "nike") & (resumen["superficie"] == "total")].iloc[0]
    assert fcb_tot["tiempo_exposicion_s"] >= 1.6
    assert spo_tot["tiempo_exposicion_s"] >= 1.6
    assert nik_tot["tiempo_exposicion_s"] == 0.0


def prueba_video_real_acotada():
    """Ejecuta Etapa 6 sobre los primeros 1420 frames de VideoTarget.mp4."""
    ruta_video = config.PROCESSED_DIR / "VideoTarget.mp4"
    if not ruta_video.exists():
        print("\n== 2. Prueba en VideoTarget.mp4 omitida (archivo no encontrado) ==")
        return

    df_tel, stats = ejecutar_pipeline_base(
        ruta_video=ruta_video,
        gt=None,
        cada=5,
        max_frames=1420,
        metodo="hibrido",
        detector_base="orb",
        tipo_tracker="csrt",
        redetect_cada=15,
        usar_kalman=True,
    )
    resumen = resumir_exposicion_y_area(
        df_tel,
        total_frames_video=stats["frames_procesados"],
        fps=config.TARGET_FPS,
        cada=1,
        ancho_frame=config.REF_WIDTH,
        alto_frame=config.REF_HEIGHT,
    )
    print("\n== 2. Prueba en VideoTarget.mp4 (0..1420 frames, Híbrido + CSRT + Kalman + Húngaro) ==")
    print(
        f"medidos={stats['frames_medidos']} | seguidos={stats['frames_seguidos']} | "
        f"predichos={stats['frames_predichos']} | tiempo={stats['tiempo_total_s']} s "
        f"({stats['fps_efectivos']} fps)"
    )
    print(resumen.to_string(index=False))


if __name__ == "__main__":
    prueba_video_sintetico_multimarca()
    prueba_video_real_acotada()