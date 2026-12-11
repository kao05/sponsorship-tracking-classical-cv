# Sponsorship Tracking

Sistema de visión por computadora clásica que detecta, rastrea y cuantifica el tiempo de exposición y el área en pantalla de patrocinadores deportivos en video Full HD, **sin utilizar redes neuronales ni aprendizaje profundo**.

---

## Motivación del proyecto

Cuando una marca patrocina a un equipo o evento deportivo, necesita medir de forma objetiva el retorno de su inversión. Ese valor depende de cuánto tiempo y con qué visibilidad (tamaño en pantalla) aparece su logotipo durante la transmisión. Medirlo manualmente es lento, costoso y subjetivo. Este proyecto ofrece un flujo automatizado, reproducible y ejecutable en CPU estándar sin GPU ni fase de entrenamiento (*zero-training*).

## Hipótesis

Los modelos convencionales de visión artificial —combinando puntos clave locales, coincidencia multiescala de contornos, validación cromática en espacio perceptual, filtros de correlación, flujo óptico y estimación cinemática mediante Filtro de Kalman— permiten medir la exposición de marcas en video deportivo en CPU sin GPU, logrando una precisión útil frente a anotaciones manuales y superando las limitaciones de costo computacional y entrenamiento de los enfoques profundos.

---

## Alcance del sistema

* **Marcas evaluadas:** FC Barcelona (escudo clásico y monocromático), Spotify (clásico y alternativo) y Nike (clásico y alternativo).
* **Video de prueba:** Resumen de partido de fútbol en Full HD ($1920 \times 1080\text{ px}$ normalizado a $25\text{ fps}$ constantes, $25{,}872$ fotogramas / $17\text{ min } 14\text{ s}$).
* **Criterio de exposición válida:** Logotipo con área $\ge 40 \times 40\text{ px}$ durante $\ge 0.5\text{ s}$ ($13\text{ fotogramas}$); las interrupciones breves $\le 0.3\text{ s}$ se fusionan en una misma aparición y las instancias simultáneas de una misma marca suman sus áreas sin duplicar segundos.
* **Zona de exclusión:** Franja superior de $170\text{ px}$ correspondiente al marcador y gráficos permanentes de la transmisión televisiva.

---

## Flujo del algoritmo (*Tracking-by-Detection*)

El sistema opera en tres fases mediante una máquina de estados `BUSCAR <-> SEGUIR` independiente por patrocinador:

1. **Fase A — Ingesta y precálculo (una sola vez):** Normalización del video a $25\text{ fps}$ constantes con FFmpeg y extracción offline de puntos clave, descriptores, pirámide de bordes Canny y estadísticas cromáticas en espacio CIE Lab para cada variante de logotipo.
2. **Fase B — Procesamiento fotograma a fotograma:**
   * **Detección híbrida bajo demanda (`BUSCAR`):** Extracción rápida de características binarias (**ORB** + distancia de Hamming) con verificación geométrica (**RANSAC** y validación de cuadrilátero convexo). Cuando un logotipo posee poca textura interna (Nike, Spotify) o sufre *motion blur*, se activa automáticamente el respaldo multiescala con bordes **Canny** y bonificación cromática en **CIE Lab**.
   * **Propagación temporal (`SEGUIR`):** Seguimiento ligero entre fotogramas mediante filtro de correlación (**CSRT** / **KCF** / **MOSSE**) acoplado a flujo óptico bidireccional **Lucas-Kanade (KLT)** sobre esquinas de Harris.
   * **Estabilización e identidad:** Predicción y suavizado de caja delimitadora mediante **Filtro de Kalman** (soportando oclusiones breves en modo *coasting*) y asignación óptima multi-instancia con el **algoritmo húngaro** sobre matriz de IoU.
3. **Fase C — Consolidación y evaluación:** Filtrado temporal en segundos, unión de huecos cortos, cálculo de métricas de área/exposición y comparación cuantitativa frente al *ground truth* manual.

---

## Arquitectura del repositorio

```text
sponsorship-tracking/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── videos/                     # Video original de transmisión
│   ├── processed/                  # Video normalizado a 25 fps (VideoTarget.mp4)
│   ├── logos/                      # Plantillas de referencia por marca y variante
│   └── annotations/                # Ground truth manual: intervalos.csv, segmentos.csv, cajas.csv
├── outputs/
│   ├── videos/                     # Videos renderizados con contornos, estados e IDs
│   ├── telemetry/                  # Telemetría cuadro a cuadro, intervalos y resúmenes CSV
│   └── figures/                    # Líneas de tiempo y gráficas comparativas
├── notebooks/                      # Cuadernos de exploración y validación por etapa
├── scripts/
│   ├── prepare_video.py            # Normalización de FPS y resolución con FFmpeg
│   ├── annotate_boxes.py           # Herramienta interactiva de anotación de cajas (selectROI)
│   ├── calibrar_detector.py        # Barrido de umbrales y escalas de detección
│   ├── run_pipeline.py             # Ejecución secuencial del pipeline completo
│   ├── run_pipeline_paralelo.py    # Ejecución paralela por segmentos con checkpoints en CPU
│   ├── consolidar_y_graficar.py    # Unión de bloques, telemetría global y línea de tiempo
│   └── evaluate.py                 # Evaluación cuantitativa y micro-benchmark en CPU
├── src/sponsortrack/
│   ├── config.py                   # Parámetros, rutas y umbrales calibrados
│   ├── ingestion/
│   │   ├── video_io.py             # Lectura de video y envoltorio FFmpeg
│   │   └── logo_loader.py          # Carga de logotipos y precálculo de plantillas
│   ├── detection/
│   │   ├── features.py             # Interfaz unificada SIFT, ORB y AKAZE
│   │   ├── matcher.py              # Emparejamiento L2 / Hamming + test de Lowe
│   │   ├── color_prefilter.py      # Validación cromática suave en espacio CIE Lab
│   │   └── template_matching.py    # Respaldo multiescala con bordes Canny
│   ├── geometry/
│   │   └── homography.py           # Estimación RANSAC y validación de cuadriláteros
│   ├── tracking/
│   │   ├── trackers.py             # Envoltorio de trackers clásicos (CSRT, KCF, MOSSE)
│   │   ├── klt.py                  # Esquinas de Harris + flujo óptico Lucas-Kanade
│   │   ├── kalman.py               # Filtro de Kalman de 8 estados (posición, escala y velocidad)
│   │   └── association.py          # Asignación húngara (IoU) y ciclo de vida de tracks
│   ├── analytics/
│   │   └── telemetry.py            # Consolidación temporal, unión de huecos y métricas de área
│   ├── evaluation/
│   │   ├── ground_truth.py         # Carga y validación de anotaciones manuales
│   │   ├── metrics.py              # Métricas espaciales y temporales (IoU, Precisión, Recall, F1)
│   │   └── benchmark.py            # Perfilado de FPS, CPU y memoria RAM
│   └── pipeline.py                 # Orquestador principal de detección, tracking y renderizado
└── tests/                          # Pruebas unitarias y de integración por módulo
```

---

## Instalación y uso

### 1. Preparar el entorno (sin Docker)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\activate
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'SIFT_create'))"
```

### 2. Normalizar el video de entrada

```bash
python scripts/prepare_video.py
```

### 3. Ejecutar el pipeline de detección y seguimiento

* **Ejecución paralela por bloques en CPU (recomendada para el video completo):**
  ```bash
  python scripts/run_pipeline_paralelo.py --metodo hibrido --tracker csrt --cada 10 --workers 4 --chunks 16 --hilos-worker 2
  ```
* **Ejecución secuencial en tramo acotado:**
  ```bash
  python scripts/run_pipeline.py --metodo hibrido --tracker csrt --cada 5 --max-frames 3800 --hilos 2
  ```
* **Consolidación de bloques y generación de línea de tiempo:**
  ```bash
  python scripts/consolidar_y_graficar.py
  ```

### 4. Evaluación cuantitativa y benchmark

```bash
python scripts/evaluate.py --run-benchmark --bench-frames 300 --hilos 6
```

---

## Resultados experimentales (Video completo)

Evaluación consolidada sobre el encuentro completo en Full HD ($1920 \times 1080$, $25\text{ fps}$, **15/16 bloques** equivalentes al **93.8 %** del video; $62{,}363$ registros procesados y $218$ intervalos válidos):

| Marca | Superficie | Apariciones | Tiempo real (GT) | Tiempo medido | Error abs. (s) | Área media pantalla (%) | Área máx. pantalla (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FC Barcelona** | Escena | 62 | $37.00\text{ s}$ | **$121.24\text{ s}$** | $84.24\text{ s}$ | $0.4006\,\%$ | $3.3370\,\%$ |
| **FC Barcelona** | Rótulo | 3 | $5.00\text{ s}$ | **$8.00\text{ s}$** | **$3.00\text{ s}$** | $0.6860\,\%$ | $1.1491\,\%$ |
| **Spotify** | Escena | 66 | $44.00\text{ s}$ | **$139.80\text{ s}$** | $95.80\text{ s}$ | $0.6172\,\%$ | $13.2460\,\%$ |
| **Spotify** | Rótulo | 2 | $0.00\text{ s}$ | **$2.04\text{ s}$** | **$2.04\text{ s}$** | $0.2286\,\%$ | $0.5674\,\%$ |
| **Nike** | Escena | 81 | $38.00\text{ s}$ | **$242.56\text{ s}$** | $204.56\text{ s}$ | $0.7253\,\%$ | $61.4461\,\%$ |
| **Nike** | Rótulo | 4 | $0.00\text{ s}$ | **$6.64\text{ s}$** | **$6.64\text{ s}$** | $0.2286\,\%$ | $0.7652\,\%$ |

### Conclusiones principales

1. **Eficiencia de la arquitectura híbrida en CPU:** El **96.7 %** de las detecciones registradas provino de propagación visual ligera ($41{,}531$ cuadros seguidos) y predicción cinemática de Kalman ($18{,}401$ cuadros predichos durante oclusiones breves), recurriendo al detector de fotograma completo únicamente en el **3.3 %** restante ($2{,}046$ cuadros medidos).
2. **Alta precisión en rótulos televisivos y logotipos con textura:** El escudo del FC Barcelona mantuvo cajas delimitadoras estables durante todo el encuentro (área media de $0.42\,\%$ y máxima de $3.34\,\%$), logrando una desviación de apenas **$3.00\text{ s}$** en rótulo ($8.00\text{ s}$ vs. $5.00\text{ s}$ reales) y manteniendo los falsos positivos en zona de rótulo por debajo de $6.7\text{ s}$ en marcas de indumentaria.
3. **Diferencia de criterio y deriva de escala en escena abierta:** Las duraciones mayores en escena abierta se deben a que el *ground truth* anotó únicamente primeros planos nítidos mientras el detector continuó capturando planos medios ($\ge 40 \times 40\text{ px}$), sumado a la expansión adaptativa de escala de CSRT sobre tela uniforme en logotipos minimalistas sin textura interna (alcanzando $13.25\,\%$ de pantalla en Spotify y $61.45\,\%$ en Nike, causante también del agotamiento de memoria en el bloque 8).
4. **Trabajo futuro:** Incorporar un tope máximo de área relativa por superficie (descartando cajas de camiseta $> 5\,\%\text{–}8\,\%$ de pantalla) y asignar trackers de escala fija (**KCF**) para logotipos minimalistas reservando **CSRT** para emblemas complejos.

---

## Autor

**Kevin Vargas Flores**  
Centro de Investigación en Ciencias (CInC) — Universidad Autónoma del Estado de Morelos (UAEM)