"""Prueba pequeña de métricas de evaluación espacial y temporal (Etapa 7 - Paso 1).

Uso:
    python tests/test_metrics_etapa7.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import pandas as pd

cv2.setNumThreads(6)

from sponsortrack import config
from sponsortrack.evaluation.ground_truth import GroundTruth, cargar_ground_truth
from sponsortrack.evaluation.metrics import (
    evaluar_cajas,
    evaluar_intervalos,
    evaluar_telemetria_completa,
    iou_xywh,
)


def _gt_sintetico() -> GroundTruth:
    """Construye un GroundTruth mínimo en memoria para verificar fórmulas exactas."""
    segmentos = pd.DataFrame([{
        "inicio": "0:00",
        "fin": "0:10",
        "inicio_s": 0.0,
        "fin_s": 10.0,
    }])
    intervalos = pd.DataFrame([
        {
            "marca": "fcb",
            "superficie": "escena",
            "inicio": "0:01",
            "fin": "0:03",
            "tamano": "grande",
            "inicio_s": 1.0,
            "fin_s": 3.0,
            "dur_s": 2.0,
            "inicio_f": 25,
            "fin_f": 75,
            "valido": True,
        },
        {
            "marca": "spotify",
            "superficie": "escena",
            "inicio": "0:04",
            "fin": "0:06",
            "tamano": "medio",
            "inicio_s": 4.0,
            "fin_s": 6.0,
            "dur_s": 2.0,
            "inicio_f": 100,
            "fin_f": 150,
            "valido": True,
        },
    ])
    cajas = pd.DataFrame([
        # Frame 30: FCB anotado en (500, 500, 100, 100)
        {"frame": 30, "marca": "fcb", "superficie": "escena", "x": 500, "y": 500, "w": 100, "h": 100},
        # Frame 110: Spotify anotado en (800, 600, 120, 60) -> no será detectado (FN)
        {"frame": 110, "marca": "spotify", "superficie": "escena", "x": 800, "y": 600, "w": 120, "h": 60},
    ])
    return GroundTruth(intervalos=intervalos, segmentos=segmentos, cajas=cajas, avisos=[])


def prueba_sintetica_exacta():
    assert abs(iou_xywh((0, 0, 10, 10), (5, 0, 10, 10)) - (50.0 / 150.0)) < 1e-6
    gt = _gt_sintetico()

    # FCB detectado exactamente en frames 25..74 (50 frames = 2.0 s) + 1 FP en frame 30
    regs = []
    for f in range(25, 75):
        regs.append({
            "frame_id": f,
            "timestamp": round(f / 25.0, 3),
            "track_id": "fcb_1",
            "sponsor": "fcb",
            "superficie": "escena",
            "bbox": "502,500,100,100",  # IoU ~ 0.9608 con (500,500,100,100)
            "estado": "medido",
        })
    # Falso positivo adicional de FCB en frame 30 lejos de la caja real
    regs.append({
        "frame_id": 30,
        "timestamp": 1.2,
        "track_id": "fcb_2",
        "sponsor": "fcb",
        "superficie": "escena",
        "bbox": "200,300,80,80",
        "estado": "medido",
    })
    df_tel = pd.DataFrame(regs)

    res = evaluar_telemetria_completa(df_tel, gt, fps=25, cada=1, iou_umbral=0.5)
    print("== 1. Prueba sintética exacta (temporal) ==")
    print(res.tabla_temporal[res.tabla_temporal["superficie"] != "total"].to_string(index=False))

    fcb_esc = res.tabla_temporal[
        (res.tabla_temporal["marca"] == "fcb") & (res.tabla_temporal["superficie"] == "escena")
    ].iloc[0]
    assert fcb_esc["tp_frames"] == 50 and fcb_esc["fp_frames"] == 0 and fcb_esc["fn_frames"] == 0
    assert abs(fcb_esc["f1_temporal"] - 1.0) < 1e-6

    spo_esc = res.tabla_temporal[
        (res.tabla_temporal["marca"] == "spotify") & (res.tabla_temporal["superficie"] == "escena")
    ].iloc[0]
    assert spo_esc["fn_frames"] == 50 and spo_esc["recall_temporal"] == 0.0

    print("\n== 2. Prueba sintética exacta (cajas) ==")
    print(res.tabla_cajas[res.tabla_cajas["marca"] == "global"].to_string(index=False))
    glob_c = res.tabla_cajas[res.tabla_cajas["marca"] == "global"].iloc[0]
    # 1 TP (FCB frame 30), 1 FP (fcb_2 frame 30), 1 FN (Spotify frame 110) -> P=0.5, R=0.5, F1=0.5
    assert glob_c["tp"] == 1 and glob_c["fp"] == 1 and glob_c["fn"] == 1
    assert abs(glob_c["f1"] - 0.5) < 1e-6


def prueba_telemetria_real_etapa6():
    ruta_tel = config.OUT_TELEMETRY / "telemetria_etapa6_hibrido_csrt_kalman.csv"
    if not ruta_tel.exists():
        print("\n[AVISO] No se encontró telemetria_etapa6_hibrido_csrt_kalman.csv; se omite prueba real.")
        return

    gt = cargar_ground_truth()
    df_tel = pd.read_csv(ruta_tel)
    res = evaluar_telemetria_completa(df_tel, gt, fps=config.TARGET_FPS, cada=1, max_frames=3800)

    print("\n== 3. Evaluación real Etapa 6 (frames 0..3800) — Intervalos ==")
    print(
        res.tabla_temporal[
            (res.tabla_temporal["tiempo_real_s"] > 0)
            | (res.tabla_temporal["tiempo_medido_s"] > 0)
            | (res.tabla_temporal["marca"] == "global")
        ].to_string(index=False)
    )

    print("\n== 4. Evaluación real Etapa 6 (frames 0..3800) — Cajas anotadas ==")
    print(res.tabla_cajas[res.tabla_cajas["n_gt"] > 0].to_string(index=False))

    print("\n== 5. Resumen global KPIs ==")
    for k, v in res.resumen_global.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    prueba_sintetica_exacta()
    prueba_telemetria_real_etapa6()