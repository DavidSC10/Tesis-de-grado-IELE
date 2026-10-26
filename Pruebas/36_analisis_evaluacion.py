"""
36_analisis_evaluacion.py
Analisis de la evaluacion del enfoque fijo (lee metricas.csv; no usa PowerFactory).
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from evaluar_fijo import CARPETA, cumplimiento, grupos, leer_metricas

pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)
tabla = leer_metricas()
c = cumplimiento(tabla)
c.to_csv(CARPETA / "cumplimiento.csv", index=False, sep=";", decimal=",")

# 1) El dimensionamiento: que tamanos cumplen con cada metodo
print("=== 1) Cumple todo (si/no), por tamano y metodo ===")
print(c.pivot(index="tamano", columns="metodo", values="cumple").replace({True: "SI", False: "-"}).fillna("").to_string())

print("\n=== zeta minimo [%] (escenarios normales) ===")
print((100 * c.pivot(index="tamano", columns="metodo", values="zeta_min")).round(2).to_string())

print("\n=== Terminaciones con 150 ms (de 6) ===")
print(c.pivot(index="tamano", columns="metodo", values="terminados_150").to_string())

print("\n=== Ventana de tamanos que cumplen ===")
for metodo, g in c.groupby("metodo"):
    t = sorted(g.loc[g["cumple"], "tamano"])
    print(f"   {metodo:20s}: {t if t else 'ninguno'}")

# 2) Generalizacion a tamanos no vistos: agente frente a Optuna (directo e interpolado)
print("\n=== 2) Tamanos no vistos: R ponderada y cumplimiento ===")
no_vistos = c[c["tamano"].isin(cfg.TAMANOS_FIJO_PRUEBA)]
print(no_vistos.pivot(index="tamano", columns="metodo", values="R_ponderada").round(3).to_string())

# 3) Los cuatro grupos
print("\n=== 3) Fraccion de escenarios que cumplen y R promedio, por grupo ===")
print(grupos(tabla).round(3).to_string())

# 4) Sin BESS
sb = tabla[tabla["metodo"] == "sin_bess"]
print(f"\n=== 4) Sin BESS: zeta min = {100 * sb.loc[~sb['robustez'], 'zeta'].min():.2f} % | "
      f"terminaciones 150 ms = {int(sb.loc[sb['robustez'], 'terminado'].sum())} de 6 ===")