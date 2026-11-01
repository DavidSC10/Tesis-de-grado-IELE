"""
49_incumplimientos_150ms.py
Que criterios se incumplen en las fallas de 150 ms (y, como referencia, en las normales), por metodo,
por linea y por tamano. Solo lee metricas.csv; no usa PowerFactory.
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg

CARPETA = cfg.CARPETA_RESULTADOS / "evaluacion_fijo"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

m = pd.read_csv(CARPETA / "metricas.csv", sep=";", dtype=str)
for c in ("tamano", "despeje", "zeta", "pico_rocof_gen", "v_700ms", "pico_corriente"):
    m[c] = pd.to_numeric(m[c].str.replace(",", "."), errors="coerce")
m["terminado"] = m["terminado"].str.strip().str.lower().eq("true")

# Incumplimientos de cada escenario (True = incumple)
m["sincronismo_o_f"] = m["terminado"]
m["zeta<8%"] = ~m["terminado"] & (m["zeta"].isna() | (m["zeta"] < cfg.ZETA_MINIMA))
m["V<0,8 a 700 ms"] = ~m["terminado"] & (m["v_700ms"] < cfg.LIMITE_V_POSFALLA)
m["I>1,5 pu"] = ~m["terminado"] & (m["pico_corriente"] > cfg.LIMITE_CORRIENTE)
m["RoCoF>1 Hz/s"] = ~m["terminado"] & (m["pico_rocof_gen"] > cfg.LIMITE_ROCOF)
CRITERIOS = ["sincronismo_o_f", "zeta<8%", "V<0,8 a 700 ms", "I>1,5 pu", "RoCoF>1 Hz/s"]

lentas = m[m["despeje"] > 0.100 + 1e-9]
normales = m[m["despeje"] <= 0.100 + 1e-9]

print("=== a) Fallas de 150 ms: % de escenarios que incumplen cada criterio, por metodo ===")
print((100 * lentas.groupby("metodo")[CRITERIOS].mean()).round(1).to_string())

print("\n=== b) Fallas de 150 ms: escenarios que incumplen, por linea (todos los metodos con BESS) ===")
con_bess = lentas[lentas["metodo"] != "sin_bess"]
print(con_bess.groupby("linea")[CRITERIOS].sum().astype(int).to_string())

for metodo in ("agente_s64", "optuna_directo"):
    print(f"\n=== c) Fallas de 150 ms, {metodo}: escenarios que incumplen (de 6), por tamano ===")
    g = lentas[lentas["metodo"] == metodo]
    print(g.groupby("tamano")[CRITERIOS].sum().astype(int).rename(index=int).to_string())

print("\n=== Referencia: fallas normales (80-100 ms): % de escenarios que incumplen, por metodo ===")
print((100 * normales.groupby("metodo")[CRITERIOS].mean()).round(1).to_string())