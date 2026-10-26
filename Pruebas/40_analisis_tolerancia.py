"""
40_analisis_tolerancia.py
Resultados de la prueba de tolerancia (lee tolerancia.csv; no usa PowerFactory).
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
from evaluar_fijo import CARPETA, leer_metricas, cumple_fila

pd.set_option("display.width", 240)
t = leer_metricas(CARPETA / "tolerancia.csv")
t["variante"] = pd.read_csv(CARPETA / "tolerancia.csv", sep=";", decimal=",", dtype=str)["variante"]
t["cumple_fila"] = t.apply(cumple_fila, axis=1)
orden = ["base", "Dp -5%", "Dp +5%", "Ta -1", "Ta +1", "wc -0.1", "wc +0.1"]

filas = []
for (metodo, tamano, variante), g in t.groupby(["metodo", "tamano", "variante"]):
    normales, rob = g[~g["robustez"]], g[g["robustez"]]
    zeta_min = normales.loc[~normales["terminado"], "zeta"].min()
    fallas_rob = ",".join(rob.loc[rob["terminado"], "linea"])
    filas.append({"metodo": metodo, "tamano": int(tamano), "variante": variante,
                  "texto": ("OK " if g["cumple_fila"].all() else "NO ")
                           + f"{100 * zeta_min:5.2f}%" + (f" [{fallas_rob}]" if fallas_rob else "")})
r = pd.DataFrame(filas)

print("Cada celda: cumple (OK/NO), zeta minimo con 90 ms, y [lineas que terminan con 150 ms]\n")
for metodo, g in r.groupby("metodo"):
    print(f"=== {metodo} ===")
    print(g.pivot(index="tamano", columns="variante", values="texto")[orden].to_string())
    print()

print("=== Resumen: variaciones que cumplen (de 6, sin contar la base) ===")
c = t.groupby(["metodo", "tamano", "variante"])["cumple_fila"].all().reset_index()
c = c[c["variante"] != "base"]
print(c.groupby(["metodo", "tamano"])["cumple_fila"].sum().astype(int).unstack(0).to_string())