"""Prueba pequeña de asignación húngara y ciclo de vida de tracks (Etapa 6 - Paso 2).

Uso:
    python tests/test_association.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

cv2.setNumThreads(2)

from sponsortrack.tracking.association import (
    GestorAsociacion,
    MedicionObservada,
    resolver_asignacion_hungara,
)


def prueba_multi_instancia_persistencia_id():
    """Verifica que dos instancias simultáneas de FCB mantengan su track_id sin cruzarse."""
    gestor = GestorAsociacion(
        marcas=("fcb", "spotify", "nike"),
        iou_min=0.25,
        max_frames_sin_medicion=6,
        min_hits_confirmacion=2,
    )

    # Instancia A (camiseta izquierda -> derecha) e Instancia B (rótulo fijo inferior derecho)
    traj_a = [(400 + 6 * t, 520 + 2 * t, 84, 88) for t in range(15)]
    traj_b = [(1527, 881, 125, 126) for _ in range(15)]

    t0 = time.perf_counter()
    for t in range(15):
        gestor.predecir_todos(ancho_frame=1920, alto_frame=1080)
        # Alternamos el orden de entrega de las detecciones para probar invarianza de orden
        if t % 2 == 0:
            obs = [
                MedicionObservada("fcb", traj_a[t], tipo="medido", origen="orb", inliers=18),
                MedicionObservada("fcb", traj_b[t], tipo="medido", origen="sift", inliers=34),
            ]
        else:
            obs = [
                MedicionObservada("fcb", traj_b[t], tipo="medido", origen="sift", inliers=34),
                MedicionObservada("fcb", traj_a[t], tipo="medido", origen="orb", inliers=18),
            ]
        gestor.asociar_y_actualizar_marca("fcb", obs, ancho_frame=1920, alto_frame=1080, ya_predicho=True)

    dt_ms = (time.perf_counter() - t0) * 1000.0 / 15.0
    activos = gestor.obtener_tracks_activos("fcb", solo_confirmados=True)
    assert len(activos) == 2, f"Se esperaban 2 tracks confirmados, obtenidos: {len(activos)}"

    ids = sorted(t.track_id for t in activos)
    assert ids == ["fcb_1", "fcb_2"], f"IDs inesperados: {ids}"

    # Verificar que fcb_1 siguió la trayectoria móvil (~484, 548) y fcb_2 el rótulo (~1527, 881)
    mapa = {t.track_id: t.bbox for t in activos}
    assert abs(mapa["fcb_1"][0] - traj_a[-1][0]) < 12
    assert abs(mapa["fcb_2"][0] - traj_b[-1][0]) < 5

    print("== 1. Prueba multi-instancia simultánea (2x FCB) y persistencia de track_id ==")
    print(
        f"tracks_confirmados={ids} | fcb_1_final={mapa['fcb_1']} | "
        f"fcb_2_final={mapa['fcb_2']} | t_asoc_med={dt_ms:.3f} ms/f"
    )


def prueba_ciclo_vida_tentativo_oclusion_y_baja():
    """Valida filtrado de ruido (1 frame), coasting en oclusión y eliminación al expirar."""
    gestor = GestorAsociacion(
        marcas=("spotify",),
        iou_min=0.25,
        max_frames_sin_medicion=4,
        min_hits_confirmacion=2,
    )

    # Frame 0: aparece una detección real (spotify_1) y un falso positivo aislado (spotify_2)
    gestor.predecir_todos(ancho_frame=1920, alto_frame=1080)
    gestor.asociar_y_actualizar_marca(
        "spotify",
        [
            MedicionObservada("spotify", (1020, 730, 140, 150), tipo="medido", origen="canny"),
            MedicionObservada("spotify", (300, 300, 60, 60), tipo="medido", origen="canny"),
        ],
        ancho_frame=1920,
        alto_frame=1080,
        ya_predicho=True,
    )
    # En frame 0 ambos son tentativos (0 confirmados)
    assert len(gestor.obtener_tracks_activos("spotify", solo_confirmados=True)) == 0

    # Frame 1: solo continúa el logotipo real -> spotify_1 pasa a confirmado; spotify_2 entra en coasting
    gestor.predecir_todos(ancho_frame=1920, alto_frame=1080)
    gestor.asociar_y_actualizar_marca(
        "spotify",
        [MedicionObservada("spotify", (1024, 732, 140, 150), tipo="seguido", origen="csrt+klt")],
        ancho_frame=1920,
        alto_frame=1080,
        ya_predicho=True,
    )
    confirmados = gestor.obtener_tracks_activos("spotify", solo_confirmados=True)
    assert len(confirmados) == 1 and confirmados[0].track_id == "spotify_1"

    # Frames 2..4: oclusión total (0 observaciones) durante 3 cuadros (<= 4)
    for _ in range(3):
        gestor.predecir_todos(ancho_frame=1920, alto_frame=1080)
        gestor.asociar_y_actualizar_marca(
            "spotify", [], ancho_frame=1920, alto_frame=1080, ya_predicho=True
        )

    # spotify_2 (que solo tuvo 1 hit y lleva 4 frames sin medición) sigue tentativo; spotify_1 sigue confirmado en "predicho"
    trk_real = [t for t in gestor.obtener_tracks_activos("spotify") if t.track_id == "spotify_1"][0]
    assert trk_real.confirmado and trk_real.estado_cinematico == "predicho"

    # Frame 5: reaparece el logotipo real y se reasocia al mismo spotify_1; spotify_2 expira (>4 frames sin medición)
    gestor.predecir_todos(ancho_frame=1920, alto_frame=1080)
    gestor.asociar_y_actualizar_marca(
        "spotify",
        [MedicionObservada("spotify", (1036, 738, 140, 150), tipo="medido", origen="canny")],
        ancho_frame=1920,
        alto_frame=1080,
        ya_predicho=True,
    )
    activos_f5 = gestor.obtener_tracks_activos("spotify")
    assert len(activos_f5) == 1 and activos_f5[0].track_id == "spotify_1"
    assert activos_f5[0].estado_cinematico == "medido"

    cerrados = gestor.tracks_cerrados()
    assert len(cerrados) == 1 and cerrados[0].track_id == "spotify_2" and not cerrados[0].confirmado

    # Frames 6..10: desaparición definitiva (>4 cuadros sin medición) -> spotify_1 se da de baja
    for _ in range(5):
        gestor.predecir_todos(ancho_frame=1920, alto_frame=1080)
        gestor.asociar_y_actualizar_marca(
            "spotify", [], ancho_frame=1920, alto_frame=1080, ya_predicho=True
        )

    assert len(gestor.obtener_tracks_activos("spotify")) == 0
    assert len(gestor.tracks_cerrados()) == 2
    print("\n== 2. Prueba de ciclo de vida (tentativo -> confirmado -> coasting -> baja) ==")
    print(
        f"ruido_filtrado='spotify_2' (confirmado={cerrados[0].confirmado}) | "
        f"reasociacion_post_oclusion='spotify_1' (estado='{activos_f5[0].estado_cinematico}') | "
        f"tracks_cerrados_final={len(gestor.tracks_cerrados())}"
    )


def prueba_compuerta_espacial_hungara():
    """Verifica que una detección lejana no se asocie erróneamente a un track existente."""
    gestor = GestorAsociacion(marcas=("nike",), iou_min=0.25, max_dist_rel=1.20)
    gestor.predecir_todos(ancho_frame=1920, alto_frame=1080)
    gestor.asociar_y_actualizar_marca(
        "nike",
        [MedicionObservada("nike", (960, 580, 84, 50), tipo="medido")],
        ancho_frame=1920,
        alto_frame=1080,
        ya_predicho=True,
    )

    tracks = gestor.obtener_tracks_activos("nike")
    obs_lejana = [MedicionObservada("nike", (200, 800, 84, 50), tipo="medido")]
    pares, trk_libres, obs_libres = resolver_asignacion_hungara(tracks, obs_lejana)
    assert pares == [] and trk_libres == [0] and obs_libres == [0]
    print("\n== 3. Prueba de compuerta espacial (gating IoU + distancia relativa) ==")
    print(f"pares_asociados={pares} | tracks_libres={trk_libres} | obs_libres={obs_libres}")


if __name__ == "__main__":
    prueba_multi_instancia_persistencia_id()
    prueba_ciclo_vida_tentativo_oclusion_y_baja()
    prueba_compuerta_espacial_hungara()