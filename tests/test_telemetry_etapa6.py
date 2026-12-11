"""Prueba pequeña de telemetría completa, filtrado temporal y área (Etapa 6 - Paso 3).

Uso:
    python tests/test_telemetry_etapa6.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2

cv2.setNumThreads(2)

from sponsortrack import config
from sponsortrack.analytics.telemetry import (
    clasificar_superficie,
    consolidar_intervalos,
    construir_telemetria,
    filtrar_telemetria_temporal,
    resumir_exposicion_y_area,
)


def _generar_registros_prueba():
    """Construye una secuencia controlada de 200 frames (8.0 s a 25 fps) con varias marcas."""
    fps = config.TARGET_FPS
    regs = []

    # 1. Ruido fugaz de Nike: 6 frames (0.24 s < MIN_DURATION_S=0.5 s) -> debe filtrarse
    for f in range(10, 16):
        regs.append({
            "frame_id": f,
            "timestamp": round(f / fps, 3),
            "track_id": "nike_1",
            "sponsor": "nike",
            "bbox": "960,580,80,45",
            "inliers": 0,
            "estado": "medido" if f == 10 else "seguido",
            "origen": "nike_clasico@canny",
        })

    # 2. Aparición válida de Spotify en escena con hueco corto de 5 frames (0.20 s <= MAX_GAP_S=0.3 s):
    # Tramo A: frames 25..34 (10 f) + Hueco: 35..39 (5 f) + Tramo B: frames 40..54 (15 f)
    # Unión continua: [25, 55) = 30 frames = 1.20 s
    for f in list(range(25, 35)) + list(range(40, 55)):
        estado = "medido" if f in (25, 40) else ("predicho" if f in (33, 34) else "seguido")
        regs.append({
            "frame_id": f,
            "timestamp": round(f / fps, 3),
            "track_id": "spotify_1",
            "sponsor": "spotify",
            "bbox": "1024,734,144,144",   # área = 20,736 px -> 1.0000 % de 1920x1080
            "inliers": 0,
            "estado": estado,
            "origen": "spotify_clasico@canny",
        })

    # 3. FCB con dos instancias simultáneas en frames 100..124 (25 frames = 1.00 s):
    # - fcb_1 en escena (100x100 = 10,000 px -> 0.4823 %)
    # - fcb_2 en rótulo de gol (1527, 881, 120, 120 = 14,400 px -> 0.6944 %)
    # Total simultáneo en pantalla: 24,400 px (1.1767 %), pero tiempo unión = 1.00 s (no 2.00 s)
    for f in range(100, 125):
        est = "medido" if f % 15 == 10 else ("predicho" if f in (112, 113) else "seguido")
        regs.append({
            "frame_id": f,
            "timestamp": round(f / fps, 3),
            "track_id": "fcb_1",
            "sponsor": "fcb",
            "bbox": "1180,600,100,100",
            "inliers": 14 if est == "medido" else 0,
            "estado": est,
            "origen": "fcb_naranja@160",
        })
        regs.append({
            "frame_id": f,
            "timestamp": round(f / fps, 3),
            "track_id": "fcb_2",
            "sponsor": "fcb",
            "bbox": "1527,881,120,120",
            "inliers": 32 if est == "medido" else 0,
            "estado": "medido" if est == "medido" else "seguido",
            "origen": "fcb_clasico@160",
        })

    return regs


def prueba_telemetria_completa():
    regs = _generar_registros_prueba()
    df = construir_telemetria(regs, ancho_frame=1920, alto_frame=1080)
    assert len(df) == len(regs)
    assert set(df["estado"].unique()) == {"medido", "seguido", "predicho"}
    assert clasificar_superficie((1527, 881, 120, 120)) == "rotulo"
    assert clasificar_superficie((1180, 600, 100, 100)) == "escena"

    df_filtrado = filtrar_telemetria_temporal(df, fps=25, cada=1)
    assert "nike" not in set(df_filtrado["sponsor"].unique()), "El ruido fugaz de Nike debió filtrarse"

    intervalos = consolidar_intervalos(df, fps=25, cada=1)
    print("== 1. Intervalos consolidados tras filtrado temporal y unión de huecos ==")
    print(intervalos.to_string(index=False))

    assert len(intervalos) == 3  # spotify/escena, fcb/escena, fcb/rotulo
    dur_spotify = float(intervalos[intervalos["marca"] == "spotify"]["dur_s"].iloc[0])
    assert abs(dur_spotify - 1.20) < 1e-6, f"Duración Spotify esperada 1.20 s, obtenida {dur_spotify}"

    resumen = resumir_exposicion_y_area(
        df, total_frames_video=200, fps=25, cada=1, ancho_frame=1920, alto_frame=1080
    )
    print("\n== 2. Resumen de exposición temporal y porcentaje de área en pantalla ==")
    print(resumen.to_string(index=False))

    fcb_total = resumen[(resumen["marca"] == "fcb") & (resumen["superficie"] == "total")].iloc[0]
    assert abs(fcb_total["tiempo_exposicion_s"] - 1.00) < 1e-6, "FCB total no debe duplicar tiempo simultáneo"
    assert abs(fcb_total["area_px_media"] - 24400.0) < 1e-3
    assert abs(fcb_total["area_pantalla_pct_media"] - 1.1767) < 1e-3

    # Comprobar seguridad con DataFrame vacío
    resumen_vacio = resumir_exposicion_y_area(construir_telemetria([]), total_frames_video=200)
    assert len(resumen_vacio) == len(config.MARCAS_EVALUADAS) * 3
    assert float(resumen_vacio["tiempo_exposicion_s"].sum()) == 0.0


if __name__ == "__main__":
    prueba_telemetria_completa()