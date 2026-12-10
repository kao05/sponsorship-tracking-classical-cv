"""Umbrales y parámetros del proyecto en un solo lugar.

Los valores marcados como INICIAL se calibran en la Etapa 3 con el ground truth.
"""
import math
from pathlib import Path

# --- Rutas ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
VIDEOS_DIR = DATA / "videos"
PROCESSED_DIR = DATA / "processed"
LOGOS_DIR = DATA / "logos"
ANNOTATIONS_DIR = DATA / "annotations"
OUTPUTS = ROOT / "outputs"
OUT_VIDEOS = OUTPUTS / "videos"
OUT_TELEMETRY = OUTPUTS / "telemetry"
OUT_FIGURES = OUTPUTS / "figures"

# --- Video (original: 1920x1080, 25 fps; no se recorta) ------------------
TARGET_FPS = 25
REF_WIDTH = 1920
REF_HEIGHT = 1080

# Franja superior con gráficos de transmisión (marcador, LaLiga, escudo fijo).
# Se ignora en la detección: medida en el original, 170 px de 1080.
EXCLUDE_TOP_PX = 170
EXCLUDE_TOP_FRAC = EXCLUDE_TOP_PX / REF_HEIGHT   # para otras resoluciones

# Zona del escudo en el rótulo de gol (x0, y0, x1, y1) a REF_WIDTH x REF_HEIGHT.
# NO se excluye: sirve para etiquetar la superficie como "rotulo" y no "escena".
ROTULO_GOL_ROI_PX = (1500, 860, 1680, 1020)

# --- Marcas (una entrada por marca, varias variantes de color) -----------
# Los archivos viven planos en data/logos/ como marca_variante.png
# fondo_solo_borde=True: el logo tiene zonas blancas propias (ver logo_loader)
BRANDS = {
    "fcb": {
        "nombre": "FC Barcelona",
        "variantes": ["fcb_clasico.png", "fcb_naranja.png"],
        "fondo_solo_borde": True,
    },
    "spotify": {
        "nombre": "Spotify",
        "variantes": ["spotify_clasico.png", "spotify_alternativo.png"],
        "fondo_solo_borde": False,
    },
    "nike": {
        "nombre": "Nike",
        "variantes": ["nike_clasico.png", "nike_alternativo.png"],
        "fondo_solo_borde": False,
    },
    # Reserva: "kobe": {"nombre": "Kobe", "variantes": ["Kobe.png"], "fondo_solo_borde": False},
}

# --- Exposición válida (INICIAL) ------------------------------------------
MIN_LOGO_AREA_PX = 40 * 40    # a REF_WIDTH; se escala con (ancho_real / REF_WIDTH)**2
MIN_DURATION_S = 0.5          # duración mínima de una aparición válida
MAX_GAP_S = 0.3               # huecos menores se unen a la misma aparición
MIN_DURATION_FRAMES = math.ceil(MIN_DURATION_S * TARGET_FPS)   # 13
MAX_GAP_FRAMES = math.ceil(MAX_GAP_S * TARGET_FPS)             # 8

# Etiquetas de tamaño de la anotación (ancho del logo en px a REF_WIDTH)
TAMANOS_PX = {"medio": 40, "grande": 100}   # menor a 40 = "chico", no se anota

# --- Detector base: SIFT + Lowe + RANSAC (Etapa 3, INICIAL) ---------------
SIFT_LOGO_WIDTH = 160         # ancho al que se redimensiona el logo antes de SIFT
LOWE_RATIO = 0.75
MIN_GOOD_MATCHES = 8
RANSAC_REPROJ_THRESH = 5.0
MIN_INLIERS = 12              # en la captura, el escudo de ~100 px dio 29-32

# --- Evaluación / ground truth ---------------------------------------------
MARCAS_EVALUADAS = tuple(BRANDS)                 # fcb, spotify, nike (kobe es reserva)
TAMANOS_EVALUADOS = ("grande", "medio")          # "chico" no se anota ni se evalúa
GT_TOL_BORDE_S = 1.0                             # tolerancia en los bordes de los intervalos



# Validación del cuadrilátero proyectado (Etapa 3, INICIAL)
ESCALA_MIN = 0.15        # escala lineal mínima respecto a la referencia (160 px)
ESCALA_MAX = 6.0
MAX_RAZON_LADOS = 3.0    # razón máxima entre lados opuestos (perspectiva extrema = falso)