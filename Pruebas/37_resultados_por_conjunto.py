"""
37_resultados_por_conjunto.py
Resultados de la prueba final separados por conjunto de lineas (entrenamiento frente a prueba),
para cada metodo y tamano, y en que lineas termina cada uno con 150 ms. No usa PowerFactory.
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from evaluar_fijo import leer_metricas
from barrido import cumple_zeta

pd.set_option("display.width", 240)
pd.set_option("display.max_rows", 300)
tabla = leer_metricas()
tabla = tabla[tabla["metodo"] != "sin_bess"]
tabla["conjunto"] = tabla["linea_vista"].map({True: "entren", False: "prueba"})

filas = []
for (metodo, tamano, conjunto), g in tabla.groupby(["metodo", "tamano", "conjunto"]):
    normales, rob = g[~g["robustez"]], g[g["robustez"]]
    zeta_min = normales.loc[~normales["terminado"], "zeta"].min()
    cumple = (bool(cumple_zeta(zeta_min)) and not normales["terminado"].any()
              and normales["v_700ms"].min() >= 0.8 and not rob["terminado"].any())
    filas.append({"metodo": metodo, "tamano": int(tamano), "conjunto": conjunto,
                  "zeta_min_%": round(100 * zeta_min, 2) if pd.notna(zeta_min) else None,
                  "term_150": f"{int(rob['terminado'].sum())}/{len(rob)}",
                  "lineas_que_terminan": ",".join(rob.loc[rob["terminado"], "linea"]) or "-",
                  "cumple": "SI" if cumple else "-"})
r = pd.DataFrame(filas)

for metodo, g in r.groupby("metodo"):
    print(f"\n=== {metodo} ===")
    print(g.pivot(index="tamano", columns="conjunto",
                  values=["cumple", "zeta_min_%", "term_150", "lineas_que_terminan"]).to_string())