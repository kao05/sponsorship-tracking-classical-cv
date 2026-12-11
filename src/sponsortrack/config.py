"""Umbrales y parámetros del proyecto en un solo lugar.

Los valores marcados como INICIAL se calibran en las Etapas 3, 4, 5 y 6 con el ground truth.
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

# --- Detector base: SIFT + Lowe + RANSAC (Etapa 3) ------------------------
SIFT_LOGO_WIDTH = 160         # ancho al que se redimensiona el logo antes de extraer features
LOWE_RATIO = 0.75
MIN_GOOD_MATCHES = 8
RANSAC_REPROJ_THRESH = 5.0
MIN_INLIERS = 12              # en la captura, el escudo de ~100 px dio 29-32

# --- Detectores unificados: SIFT, ORB y AKAZE (Etapa 4) -------------------
DETECTORES_DISPONIBLES = ("sift", "orb", "akaze")
METODOS_DETECCION = ("sift", "orb", "akaze", "template", "hibrido")
HIBRIDO_DETECTOR_BASE = "orb" # detector primario rápido en CPU para el modo híbrido
SIFT_CONTRAST_THRESH = 0.04
ORB_NFEATURES = 2000
ORB_EDGE_THRESHOLD = 15       # margen reducido para no perder puntos en logos de 60-160 px
ORB_PATCH_SIZE = 15
ORB_FAST_THRESH = 15
AKAZE_THRESHOLD = 0.001
LOWE_RATIOS = {
    "sift": 0.75,
    "orb": 0.78,
    "akaze": 0.78,
}

# --- Prefiltro de color: retroproyección HSV / Lab (Etapa 4) --------------
COLOR_ESPACIO = "lab"         # "lab" discrimina mejor variantes acromáticas que "hsv"
COLOR_BINS_HSV = (30, 32)     # bins para (H, S)
COLOR_BINS_LAB = (32, 32)     # bins para (a, b)
COLOR_MIN_SAT = 45            # saturación mínima (0-255) para píxel cromático en HSV
COLOR_MIN_VAL = 35            # brillo mínimo (0-255) en HSV
COLOR_MIN_CHROMA_LAB = 18     # distancia mínima al gris neutro (a=128, b=128) en Lab
COLOR_MIN_L_LAB = 30          # luminosidad mínima L en Lab
COLOR_MIN_CHROMA_FRAC = 0.15  # fracción mínima de píxeles cromáticos en el logo para usar color
COLOR_BACKPROJ_THRESH = 55    # umbral sobre el mapa de retroproyección (0-255)
COLOR_ESCALA_PROCESO = 0.5    # factor de escala para acelerar retroproyección en CPU
COLOR_ROI_PAD_FRAC = 0.20     # margen relativo alrededor de cada ROI candidata
COLOR_MAX_ROIS = 12           # máximo de ROIs candidatas por variante y fotograma
COLOR_MIN_COBERTURA = 0.12    # fracción mínima de píxeles activos para validar una bbox por color

# --- Template Matching multiescala con bordes Canny (Etapa 4, calibrado) --
TM_ANCHOS_BUSQUEDA = (56, 72, 90, 114, 144, 180)  # anchos en px a REF_WIDTH (evita ruido <56 px)
TM_ANGULOS = (0.0,)           # rotaciones en grados; usar (-10.0, 0.0, 10.0) si hay inclinación
TM_CANNY_LOW = 60
TM_CANNY_HIGH = 150
TM_BLUR_KERNEL = 5            # suavizado gaussiano de bordes para tolerar 1-2 px de deformación
TM_ESCALA_FRAME = 0.75        # submuestreo del fotograma para acelerar matchTemplate en CPU
TM_UMBRAL_SCORE = 0.55        # correlación mínima normalizada general (TM_CCOEFF_NORMED)
TM_UMBRALES_MARCA = {
    "fcb": 0.55,
    "spotify": 0.78,
    "nike": 0.65,
}
TM_NMS_IOU = 0.35             # supresión de no máximos entre escalas solapadas
TM_PESO_COLOR = 0.04          # bonificación suave si la caja coincide con el modelo de color

# Criterio de activación del respaldo (Etapa 4)
FALLBACK_MIN_KEYPOINTS_REF = 15   # si la plantilla tiene menos keypoints, usar respaldo directo
FALLBACK_MIN_INLIERS = MIN_INLIERS

# --- Propagación temporal: Trackers clásicos (Etapa 5) --------------------
TRACKERS_DISPONIBLES = ("csrt", "kcf", "mosse")
TRACKER_TIPO_DEFAULT = "csrt" # CSRT ajusta escala/aspecto en camiseta; KCF/MOSSE son más rápidos
TRACKER_MIN_AREA_FACTOR = 0.75  # tolerancia de área mínima respecto a MIN_LOGO_AREA_PX
TRACKER_MIN_ESCALA_REL = 0.40   # reducción lineal mínima permitida respecto a la caja inicial
TRACKER_MAX_ESCALA_REL = 2.50   # ampliación lineal máxima permitida respecto a la caja inicial
TRACKER_MAX_SALTO_REL = 1.50    # desplazamiento máximo por cuadro relativo a max(w, h)

# --- Propagación temporal: Esquinas de Harris + KLT (Etapa 5) -------------
KLT_MAX_CORNERS = 40          # máximo de esquinas de Harris dentro del cuadrilátero
KLT_HARRIS_QUALITY = 0.01     # nivel de calidad relativa de respuesta de Harris
KLT_HARRIS_MIN_DIST = 4.0     # distancia euclidiana mínima entre esquinas (px)
KLT_HARRIS_BLOCK_SIZE = 5     # vecindad de autocorrelación de gradientes
KLT_HARRIS_K = 0.04           # parámetro libre del detector de Harris
KLT_WIN_SIZE = (15, 15)       # ventana de integración Lucas-Kanade
KLT_MAX_LEVEL = 3             # niveles de pirámide gaussiana
KLT_FB_MAX_ERR_PX = 1.5       # error máximo de consistencia bidireccional (forward-backward)
KLT_MIN_PUNTOS = 6            # mínimo de puntos sobrevivientes para mantener seguimiento
KLT_RANSAC_THRESH = 3.0       # umbral de reproyección RANSAC para ajustar contorno (px)
KLT_SUAVIZADO_ALPHA = 0.65    # factor EMA de suavizado del cuadrilátero para evitar parpadeo

# --- Máquina de estados buscar <-> seguir (Etapa 5) -----------------------
TRACKING_REDETECT_INTERVAL = 15       # redetección periódica cada N fotogramas (0.6 s a 25 fps)
TRACKING_MIN_IOU_CONSISTENCIA = 0.25  # IoU mínimo entre tracker clásico y cuadrilátero KLT
TRACKING_USAR_KLT = True              # combinar esquinas Harris + KLT con el tracker clásico

# --- Filtro de Kalman y asociación húngara (Etapa 6, calibrado) ----------
KALMAN_Q_POS = 0.25                   # varianza ruido de proceso en centro y tamaño (px^2)
KALMAN_Q_VEL = 0.05                   # varianza ruido de proceso en velocidades (px^2/frame^2)
KALMAN_R_POS = 15.0                   # varianza ruido de medición base (amortigua saltos ~30 px)
KALMAN_R_FACTOR_TRACKER = 1.25        # factor de ruido relativo cuando mide el tracker vs detector
KALMAN_MAX_FRAMES_SIN_MEDICION = 6    # límite de fotogramas predichos sin medición (0.24 s a 25 fps)
KALMAN_MIN_HITS_CONFIRMACION = 2      # mediciones mínimas para confirmar un track nuevo
KALMAN_VEL_DAMPING_OCLUSION = 0.85    # amortiguación de velocidad durante coasting sin medición
ASSOC_IOU_MIN = 0.25                  # IoU mínimo de compuerta espacial para asociar medición a track
ASSOC_MAX_DIST_REL = 1.20             # distancia máxima entre centros relativa a max(w, h)

# --- Evaluación / ground truth ---------------------------------------------
MARCAS_EVALUADAS = tuple(BRANDS)                 # fcb, spotify, nike (kobe es reserva)
TAMANOS_EVALUADOS = ("grande", "medio")          # "chico" no se anota ni se evalúa
GT_TOL_BORDE_S = 1.0                             # tolerancia en los bordes de los intervalos

# Validación del cuadrilátero proyectado (Etapa 3, INICIAL)
ESCALA_MIN = 0.15        # escala lineal mínima respecto a la referencia (160 px)
ESCALA_MAX = 6.0
MAX_RAZON_LADOS = 3.0    # razón máxima entre lados opuestos (perspectiva extrema = falso)