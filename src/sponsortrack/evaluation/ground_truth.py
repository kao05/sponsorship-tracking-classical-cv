"""Lectura y validación del ground truth: intervalos.csv, segmentos.csv y cajas.csv.

Reglas: utf-8-sig y strip de espacios; tiempos en m:ss; kobe y tamano=chico se leen pero
quedan con valido=False y no se evalúan. Todos los errores se reportan juntos.
"""
import io
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from sponsortrack import config

MARCAS_GT = set(config.BRANDS) | {"kobe"}
SUPERFICIES = {"escena", "rotulo"}
TAMANOS = {"grande", "medio", "chico"}
_M_SS = re.compile(r"^(\d{1,2}):([0-5]\d)$")


@dataclass
class GroundTruth:
    intervalos: pd.DataFrame          # + inicio_s, fin_s, dur_s, inicio_f, fin_f, valido
    segmentos: pd.DataFrame           # + inicio_s, fin_s
    cajas: pd.DataFrame | None        # frame, marca, superficie, x, y, w, h (None si no existe aún)
    avisos: list

    @property
    def validos(self) -> pd.DataFrame:
        return self.intervalos[self.intervalos["valido"]]


# --- Utilidades ------------------------------------------------------------
def _a_segundos(txt):
    m = _M_SS.match(txt)
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def _leer_csv(path: Path, columnas, avisos) -> pd.DataFrame:
    with open(path, encoding="utf-8-sig") as f:
        lineas = [l for l in f.read().splitlines() if l.strip()]
    if lineas and lineas[0].lower().startswith("sep="):      # línea que Excel a veces añade
        lineas = lineas[1:]
    # Excel guarda cada fila como UN solo texto entre comillas si todo quedó en una celda
    if lineas and all(len(l) >= 2 and l[0] == '"' and l[-1] == '"' for l in lineas):
        lineas = [l[1:-1] for l in lineas]
        avisos.append(f"{path.name}: cada fila venía entera entre comillas "
                      "(se corrigió al leer; conviene re-exportar el CSV)")
    cabecera = lineas[0] if lineas else ""
    sep = max((",", ";", "\t"), key=cabecera.count)
    df = pd.read_csv(io.StringIO("\n".join(lineas)), sep=sep, dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    faltan = set(columnas) - set(df.columns)
    if faltan:
        raise ValueError(f"{path.name}: faltan las columnas {sorted(faltan)}; "
                         f"encontré {list(df.columns)} (separador {sep!r})")
    for c in df.columns:
        limpio = df[c].str.strip()
        if (limpio != df[c]).any():
            avisos.append(f"{path.name}: espacios sobrantes en '{c}' (se ignoran; conviene corregir el CSV)")
        df[c] = limpio
    return df[df.ne("").any(axis=1)]      # quita filas vacías; el índice original da el número de fila

def _col_tiempo(df, campo, nombre, errores) -> pd.Series:
    vals = []
    for i, txt in df[campo].items():
        t = _a_segundos(txt)
        if t is None:
            errores.append(f"{nombre} fila {i + 2}: {campo}={txt!r} no tiene formato m:ss "
                           "(si Excel lo convirtió a hora, formatea la columna como Texto)")
        vals.append(t)
    return pd.Series(vals, index=df.index, dtype="float64")


def tiempo_union_s(df: pd.DataFrame) -> float:
    """Segundos con al menos un intervalo activo (une los traslapes)."""
    total, fin_prev = 0.0, None
    for ini, fin in sorted(zip(df["inicio_s"], df["fin_s"])):
        if fin_prev is None or ini > fin_prev:
            total += fin - ini
            fin_prev = fin
        elif fin > fin_prev:
            total += fin - fin_prev
            fin_prev = fin
    return total


# --- Segmentos -------------------------------------------------------------
def _cargar_segmentos(path, errores, avisos):
    df = _leer_csv(path, ["inicio", "fin"], avisos)
    df["inicio_s"] = _col_tiempo(df, "inicio", path.name, errores)
    df["fin_s"] = _col_tiempo(df, "fin", path.name, errores)
    if df.empty:
        errores.append(f"{path.name}: está vacío")
    for i, r in df.iterrows():
        if r["fin_s"] <= r["inicio_s"]:
            errores.append(f"{path.name} fila {i + 2}: el fin no es mayor que el inicio")
    return df


# --- Intervalos ------------------------------------------------------------
def _cargar_intervalos(path, segs, duracion_s, fps, errores, avisos):
    nombre = path.name
    df = _leer_csv(path, ["marca", "superficie", "inicio", "fin", "tamano"], avisos)
    for campo, permitidos in (("marca", MARCAS_GT), ("superficie", SUPERFICIES), ("tamano", TAMANOS)):
        df[campo] = df[campo].str.lower()
        for i, v in df[campo].items():
            if v not in permitidos:
                errores.append(f"{nombre} fila {i + 2}: {campo}={v!r} no es uno de {sorted(permitidos)}")

    df["inicio_s"] = _col_tiempo(df, "inicio", nombre, errores)
    df["fin_s"] = _col_tiempo(df, "fin", nombre, errores)
    for i, r in df.iterrows():
        if pd.isna(r["inicio_s"]) or pd.isna(r["fin_s"]):
            continue
        fila = i + 2
        if r["fin_s"] <= r["inicio_s"]:
            errores.append(f"{nombre} fila {fila}: el fin no es mayor que el inicio")
        if not ((segs["inicio_s"] <= r["inicio_s"]) & (r["fin_s"] <= segs["fin_s"])).any():
            errores.append(f"{nombre} fila {fila}: queda fuera de los segmentos anotados")
        if duracion_s is not None and r["fin_s"] > duracion_s:
            errores.append(f"{nombre} fila {fila}: termina después del final del video ({duracion_s:.1f} s)")

    df["dur_s"] = df["fin_s"] - df["inicio_s"]
    df["inicio_f"] = (df["inicio_s"] * fps).round().astype("Int64")
    df["fin_f"] = (df["fin_s"] * fps).round().astype("Int64")      # exclusivo
    df["valido"] = df["marca"].isin(config.MARCAS_EVALUADAS) & df["tamano"].isin(config.TAMANOS_EVALUADOS)

    # Traslapes dentro de la misma marca y superficie: contarían tiempo doble.
    conocidos = df.dropna(subset=["inicio_s", "fin_s"]).sort_values("inicio_s")
    for (m, s), g in conocidos.groupby(["marca", "superficie"]):
        fin_prev = -1.0
        for i, r in g.iterrows():
            if r["inicio_s"] < fin_prev:
                avisos.append(f"{nombre} fila {i + 2}: se traslapa con otro intervalo de {m}/{s}")
            fin_prev = max(fin_prev, r["fin_s"])
    return df


# --- Cajas -----------------------------------------------------------------
def _cargar_cajas(path, ints, n_frames, fps, errores, avisos):
    nombre = path.name
    cols = ["frame", "x", "y", "w", "h"]
    df = _leer_csv(path, ["frame", "marca", "superficie", *cols[1:]], avisos)
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        for i in df.index[df[c].isna()]:
            errores.append(f"{nombre} fila {i + 2}: '{c}' no es un número")
    df["marca"], df["superficie"] = df["marca"].str.lower(), df["superficie"].str.lower()

    val = ints[ints["valido"]]
    tol = config.GT_TOL_BORDE_S * fps
    rx0, ry0, rx1, ry1 = config.ROTULO_GOL_ROI_PX
    for i, r in df.iterrows():
        fila = i + 2
        if r["marca"] not in config.MARCAS_EVALUADAS:
            errores.append(f"{nombre} fila {fila}: marca={r['marca']!r} no se evalúa")
        if r["superficie"] not in SUPERFICIES:
            errores.append(f"{nombre} fila {fila}: superficie={r['superficie']!r} inválida")
        if r[cols].isna().any():
            continue
        if (r["w"] <= 0 or r["h"] <= 0 or r["x"] < 0 or r["y"] < 0
                or r["x"] + r["w"] > config.REF_WIDTH or r["y"] + r["h"] > config.REF_HEIGHT):
            errores.append(f"{nombre} fila {fila}: caja vacía o fuera del fotograma")
        if n_frames and not (0 <= r["frame"] < n_frames):
            errores.append(f"{nombre} fila {fila}: frame {int(r['frame'])} fuera del video")

        activo = val[(val["marca"] == r["marca"]) & (val["superficie"] == r["superficie"])
                     & (val["inicio_f"] - tol <= r["frame"]) & (r["frame"] < val["fin_f"] + tol)]
        if activo.empty:
            avisos.append(f"{nombre} fila {fila}: el frame {int(r['frame'])} no cae en ningún intervalo "
                          f"válido de {r['marca']}/{r['superficie']}")
        if r["w"] * r["h"] < config.MIN_LOGO_AREA_PX:
            avisos.append(f"{nombre} fila {fila}: caja menor al mínimo medible (no se penalizará)")
        if r["y"] < config.EXCLUDE_TOP_PX:
            avisos.append(f"{nombre} fila {fila}: caja dentro de la franja superior ignorada")
        if r["superficie"] == "rotulo":
            cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
            if not (rx0 <= cx <= rx1 and ry0 <= cy <= ry1):
                avisos.append(f"{nombre} fila {fila}: marcada 'rotulo' pero fuera de la zona del rótulo de gol")

    if not df[cols].isna().any().any():
        df[cols] = df[cols].round().astype(int)
    return df


# --- API pública -----------------------------------------------------------
def cargar_ground_truth(intervalos=None, segmentos=None, cajas=None,
                        fps: float = config.TARGET_FPS, n_frames: int | None = None) -> GroundTruth:
    """Carga y valida las anotaciones. Lanza ValueError con TODOS los errores encontrados."""
    d = config.ANNOTATIONS_DIR
    p_int = Path(intervalos) if intervalos else d / "intervalos.csv"
    p_seg = Path(segmentos) if segmentos else d / "segmentos.csv"
    p_caj = Path(cajas) if cajas else d / "cajas.csv"

    errores, avisos = [], []
    duracion_s = n_frames / fps if n_frames else None
    segs = _cargar_segmentos(p_seg, errores, avisos)
    ints = _cargar_intervalos(p_int, segs, duracion_s, fps, errores, avisos)
    cj = None
    if p_caj.exists():
        cj = _cargar_cajas(p_caj, ints, n_frames, fps, errores, avisos)
    else:
        avisos.append(f"{p_caj.name} aún no existe")

    if errores:
        raise ValueError(f"{len(errores)} error(es) en las anotaciones:\n  " + "\n  ".join(errores))
    return GroundTruth(ints, segs, cj, avisos)


def resumen(gt: GroundTruth) -> str:
    v = gt.validos
    dur = float((gt.segmentos["fin_s"] - gt.segmentos["inicio_s"]).sum())
    out = [f"intervalos: {len(gt.intervalos)} filas, {len(v)} válidas (kobe y 'chico' se ignoran); "
           f"segmentos: {dur:.0f} s"]
    for (m, s), g in v.groupby(["marca", "superficie"]):
        out.append(f"  {m:8s} {s:7s} {len(g):3d} filas  {g['dur_s'].sum():5.0f} s")
    u = tiempo_union_s(v)
    out.append(f"con algún logo bien visible: {u:.0f} s ({100 * u / dur:.1f} % del video)")
    if gt.cajas is None:
        out.append("cajas: aún no hay")
    else:
        por_marca = gt.cajas.groupby("marca").size()
        out.append(f"cajas: {len(gt.cajas)} (" + ", ".join(f"{m}={n}" for m, n in por_marca.items()) + ")")
    out += [f"AVISO: {a}" for a in dict.fromkeys(gt.avisos)]
    return "\n".join(out)