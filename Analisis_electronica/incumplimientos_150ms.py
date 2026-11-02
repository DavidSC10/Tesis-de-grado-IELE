"""
Nombre del Módulo: incumplimientos_150ms.py
Descripción: Archivo que muestra que criterios se incumplen en las fallas de 150 ms por metodo, por linea y por tamano, y como
    referencia en las fallas normales. Solo lee metricas.csv, no usa PowerFactory.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg

CARPETA = cfg.CARPETA_RESULTADOS / "evaluacion_fijo"
AGENTE = f"agente_s{cfg.SEMILLAS[0]}"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

m = pd.read_csv(CARPETA / "metricas.csv", sep=";", dtype=str)
for c in ("tamano", "despeje", "zeta", "pico_rocof_gen", "v_700ms", "pico_corriente"):
    m[c] = pd.to_numeric(m[c].str.replace(",", "."), errors="coerce")
m["terminado"] = m["terminado"].str.strip().str.lower().eq("true")

#Incumplimientos de cada escenario, donde True es que incumple.
m["sincronismo o frecuencia"] = m["terminado"]
m["zeta bajo 8 %"] = ~m["terminado"] & (m["zeta"].isna() | (m["zeta"] < cfg.ZETA_MINIMA))
m["tension bajo 0,8 pu"] = ~m["terminado"] & (m["v_700ms"] < cfg.LIMITE_V_POSFALLA)
m["corriente sobre 1,5 pu"] = ~m["terminado"] & (m["pico_corriente"] > cfg.LIMITE_CORRIENTE)
m["RoCoF sobre 1 Hz/s"] = ~m["terminado"] & (m["pico_rocof_gen"] > cfg.LIMITE_ROCOF)
CRITERIOS = ["sincronismo o frecuencia", "zeta bajo 8 %", "tension bajo 0,8 pu", "corriente sobre 1,5 pu", "RoCoF sobre 1 Hz/s"]

lentas = m[m["despeje"] > 0.1 + 1e-9]
normales = m[m["despeje"] <= 0.1 + 1e-9]

print("Porcentaje de las fallas de 150 ms que incumplen cada criterio por metodo")
print((100*lentas.groupby("metodo")[CRITERIOS].mean()).round(1).to_string())

print("\nFallas de 150 ms que incumplen cada criterio por linea, con todos los metodos con BESS")
con_bess = lentas[lentas["metodo"] != "sin_bess"]
print(con_bess.groupby("linea")[CRITERIOS].sum().astype(int).to_string())

for metodo in (AGENTE, "optuna_directo"):
    print(f"\nFallas de 150 ms de {metodo} que incumplen cada criterio por tamano, de 6")
    g = lentas[lentas["metodo"] == metodo]
    print(g.groupby("tamano")[CRITERIOS].sum().astype(int).rename(index=int).to_string())

print("\nComo referencia, porcentaje de las fallas normales que incumplen cada criterio por metodo")
print((100*normales.groupby("metodo")[CRITERIOS].mean()).round(1).to_string())