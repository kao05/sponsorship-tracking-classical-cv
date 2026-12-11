"""Prueba pequeña del Paso 3 de la Etapa 7: scripts/evaluate.py.

Uso:
    python tests/test_evaluate_etapa7.py
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sponsortrack import config

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_EVAL = ROOT / "scripts" / "evaluate.py"


def main():
    ruta_tel = config.OUT_TELEMETRY / "telemetria_etapa6_hibrido_csrt_kalman.csv"
    if not ruta_tel.exists():
        print(f"[AVISO] No existe {ruta_tel}; prueba omitida.")
        return

    cmd = [
        sys.executable,
        str(SCRIPT_EVAL),
        "--telemetria",
        str(ruta_tel),
        "--max-frames",
        "3800",
        "--hilos",
        "6",
    ]
    subprocess.run(cmd, check=True)

    nombre = "etapa6_hibrido_csrt_kalman"
    esperados_csv = [
        config.OUT_TELEMETRY / f"evaluacion_temporal_{nombre}.csv",
        config.OUT_TELEMETRY / f"evaluacion_cajas_{nombre}.csv",
        config.OUT_TELEMETRY / f"detalle_cajas_{nombre}.csv",
        config.OUT_TELEMETRY / "comparativa_telemetrias_etapa7.csv",
    ]
    esperados_png = [
        config.OUT_FIGURES / f"etapa7_timeline_{nombre}.png",
        config.OUT_FIGURES / f"etapa7_tiempo_real_vs_medido_{nombre}.png",
        config.OUT_FIGURES / f"etapa7_area_pantalla_{nombre}.png",
        config.OUT_FIGURES / f"etapa7_metricas_por_marca_{nombre}.png",
    ]

    for archivo in [*esperados_csv, *esperados_png]:
        assert archivo.exists(), f"No se generó el archivo esperado: {archivo}"
        assert archivo.stat().st_size > 0, f"El archivo generado está vacío: {archivo}"

    print("\nOK Paso 3 (scripts/evaluate.py validado y gráficas generadas correctamente).")


if __name__ == "__main__":
    main()