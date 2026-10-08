"""
20_detalle.py
Detalle por escenario de la evaluacion (lee metricas.csv, no usa PowerFactory).
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica"))
import configuracion as cfg

tabla = pd.read_csv(cfg.carpeta_tamano(cfg.TAMANO_REFERENCIA) / "evaluacion" / "metricas.csv",
                    sep=";", decimal=",")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
columnas = ["grupo", "linea", "despeje", "metodo", "R", "zeta", "pico_rocof_gen", "v_700ms",
            "cumple_zeta", "cumple_rocof", "cumple_v_700", "sincronismo", "Ta", "Dp", "wc"]
for grupo in ("prueba", "robustez"):
    print(f"\n=== {grupo} ===")
    print(tabla[tabla["grupo"] == grupo][columnas].round(4).to_string(index=False))