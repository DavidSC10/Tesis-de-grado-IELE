"""
Nombre del Módulo: analisis_evaluacion.py
Descripción: Archivo que analiza la evaluacion principal del enfoque fijo: el cumplimiento por metodo y tamano, los limites de cada
    metodo, la generalizacion del agente en 4 grupos y el RoCoF. Solo lee los resultados, no usa PowerFactory.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg

CARPETA = cfg.CARPETA_RESULTADOS / "evaluacion_fijo"
NORMAL_MAX = 0.1 + 1e-9 # Despejes normales de 80, 90 y 100 ms
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

def a_bool(serie):
    "Funcion que convierte a booleano una columna leida del CSV"
    return serie.astype(str).str.strip().str.lower().eq("true")

m = pd.read_csv(CARPETA / "metricas.csv", sep=";", decimal=",")
for columna in ("zeta", "v_700ms", "pico_corriente", "pico_rocof_gen", "R", "Ta", "Dp", "wc", "despeje", "tamano"):
    m[columna] = pd.to_numeric(m[columna].astype(str).str.replace(",", "."), errors="coerce")
m["terminado"] = a_bool(m["terminado"])
m["normal"] = m["despeje"] <= NORMAL_MAX

#Cumplimiento de cada escenario, donde la terminacion incluye la perdida de sincronismo y la frecuencia fuera de 57,5 a 63 Hz.
m["ok_normal"] = (~m["terminado"] & m["zeta"].notna() & (m["zeta"] >= cfg.ZETA_MINIMA) & (m["v_700ms"] >= cfg.LIMITE_V_POSFALLA)
                  & ((m["pico_corriente"].isna()) | (m["pico_corriente"] <= cfg.LIMITE_CORRIENTE)))
m["ok_robustez"] = ~m["terminado"]
m["ok"] = np.where(m["normal"], m["ok_normal"], m["ok_robustez"])

#Resumen por metodo y tamano.
filas = []
for (metodo, tamano), g in m[m["metodo"] != "sin_bess"].groupby(["metodo", "tamano"]):
    n, r = g[g["normal"]], g[~g["normal"]]
    term = r[r["terminado"]]
    filas.append({"metodo": metodo, "tamano": int(tamano), "Ta": g["Ta"].iloc[0], "Dp": g["Dp"].iloc[0], "wc": g["wc"].iloc[0],
                  "normales_ok": f"{int(n['ok_normal'].sum())}/{len(n)}", "zeta_min": n.loc[~n["terminado"], "zeta"].min(),
                  "term_150": len(term), "lineas_term": ",".join(sorted(term["linea"])) or "-", "R": g["R"].mean(),
                  "rocof_max": n["pico_rocof_gen"].max(), "cumple": bool(n["ok_normal"].all() and r["ok_robustez"].all())})
res = pd.DataFrame(filas).sort_values(["metodo", "tamano"])
res.to_csv(CARPETA / "resumen_metodos.csv", index=False, sep=";", decimal=",")

print("Tamanos que cumplen todo, vacio si el metodo no tiene ajuste")
tabla = res.pivot(index="tamano", columns="metodo", values="cumple").replace({True: "si", False: "no"}).fillna("")
print(tabla.to_string())

print("\nZeta minimo de las fallas normales en %")
print((100*res.pivot(index="tamano", columns="metodo", values="zeta_min")).round(2).to_string())

print("\nLineas que terminan con 150 ms")
print(res.pivot(index="tamano", columns="metodo", values="lineas_term").fillna("").to_string())

print("\nRecompensa promedio de los 24 escenarios")
print(res.pivot(index="tamano", columns="metodo", values="R").round(3).to_string())

#Limites de cada metodo.
print("\nLimites de cada metodo")
for metodo, g in res.groupby("metodo"):
    cumplen = sorted(g.loc[g["cumple"], "tamano"])
    probados = sorted(g["tamano"])
    if cumplen:
        huecos = [t for t in probados if cumplen[0] < t < cumplen[-1] and t not in cumplen]
        print(f"   {metodo} cumple en {cumplen}, el menor es {cumplen[0]} MVA y el mayor {cumplen[-1]} MVA, huecos: {huecos or 'ninguno'}")
    else:
        print(f"   {metodo} no cumple en ningun tamano")

#Generalizacion del agente en los 4 grupos.
print("\nPorcentaje de escenarios que cumple el agente segun si vio el tamano y la linea")
agente = m[m["metodo"].str.startswith("agente")].copy()
agente["tamano_visto"] = agente["tamano"].isin(cfg.TAMANOS_FIJO_ENTRENAMIENTO)
agente["linea_vista"] = agente["linea"].isin(cfg.LINEAS_ENTRENAMIENTO)
grupos = agente.groupby(["tamano_visto", "linea_vista"])["ok"].agg(["mean", "size"])
grupos["mean"] = (100*grupos["mean"]).round(1)
print(grupos.rename(columns={"mean": "cumple %", "size": "escenarios"}).to_string())

#RoCoF, que no hace parte del criterio.
print("\nRoCoF maximo de los generadores en las fallas normales en Hz/s, con limite de 1 en la recompensa")
print(res.pivot(index="tamano", columns="metodo", values="rocof_max").round(3).to_string())

s = m[m["metodo"] == "sin_bess"]
print(f"\nSin BESS el zeta minimo de las fallas normales es {100*s.loc[s['normal'] & ~s['terminado'], 'zeta'].min():.2f} % "
      f"y terminan {int(s.loc[~s['normal'], 'terminado'].sum())} fallas con 150 ms")