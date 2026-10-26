"""
27_revisar_normalizacion.py
Revision de la normalizacion de los 17 tamanos (lee cribado.csv y normalizacion.json; no usa PowerFactory).
"""
import sys
import json
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg


def leer_csv(archivo):
    """Lee el csv con el formato de la tesis (; y coma decimal); si no, con el formato por defecto."""
    tabla = pd.read_csv(archivo, sep=";", decimal=",")
    return tabla if tabla.shape[1] > 1 else pd.read_csv(archivo)


def columnas_con(tabla, *textos):
    """Columnas cuyo nombre contiene alguno de los textos (sin importar mayusculas)."""
    return [c for c in tabla.columns if any(t in c.lower() for t in textos)]


tamanos = sorted(set(cfg.TAMANOS_FIJO_ENTRENAMIENTO + cfg.TAMANOS_FIJO_PRUEBA))
mostradas = False
for tamano in tamanos:
    carpeta = cfg.carpeta_tamano(tamano)
    tabla = leer_csv(carpeta / "cribado.csv")
    with open(carpeta / "normalizacion.json", encoding="utf-8") as f:
        norm = json.load(f)
    if not mostradas:
        print("Columnas de cribado.csv:", list(tabla.columns))
        print("Claves de normalizacion.json:", list(norm.keys()), "\n")
        mostradas = True

    partes = [f"{tamano:4d} MVA | corridas: {len(tabla)}"]
    for c in columnas_con(tabla, "valid"):
        partes.append(f"{c}: {int(tabla[c].astype(bool).sum())}")
    for c in columnas_con(tabla, "termin"):
        partes.append(f"{c}: {int(tabla[c].astype(bool).sum())}")
    for c in columnas_con(tabla, "error"):
        if pd.api.types.is_numeric_dtype(tabla[c]):
            partes.append(f"max {c}: {tabla[c].abs().max():.4g}")
    partes.append("M: " + ", ".join(f"{k}={v:.4g}" for k, v in norm["referencias_M"].items()))
    print(" | ".join(partes))

    # Peor caso de Line5 en la linea base
    linea = columnas_con(tabla, "linea")
    if linea:
        l5 = tabla[tabla[linea[0]] == "Line5"]
        detalles = []
        for c in columnas_con(l5, "rocof"):
            if pd.api.types.is_numeric_dtype(l5[c]):
                detalles.append(f"max {c} = {l5[c].abs().max():.3f}")
        for c in columnas_con(l5, "700"):
            if pd.api.types.is_numeric_dtype(l5[c]):
                detalles.append(f"min {c} = {l5[c].min():.3f}")
        for c in columnas_con(l5, "angulo"):
            if pd.api.types.is_numeric_dtype(l5[c]):
                detalles.append(f"max {c} = {l5[c].max():.1f}")
        print("        Line5: " + (" | ".join(detalles) if detalles else "(no se encontraron columnas de RoCoF, V700 o angulo)"))