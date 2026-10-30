"""
45_analisis_evaluacion.py
Analisis de la evaluacion principal del enfoque fijo (rango nuevo): cumplimiento por metodo y tamano,
limites de cada metodo, generalizacion del agente (4 grupos) y RoCoF. No usa PowerFactory.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg

CARPETA = cfg.CARPETA_RESULTADOS / "evaluacion_fijo"
NORMAL_MAX = 0.100 + 1e-9                     # despejes normales: 80, 90 y 100 ms
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)


def a_bool(serie):
    """Convierte una columna leida del CSV (True/False como texto o booleano) a booleano."""
    return serie.astype(str).str.strip().str.lower().eq("true")


m = pd.read_csv(CARPETA / "metricas.csv", sep=";", decimal=",")
for columna in ("zeta", "v_700ms", "pico_corriente", "pico_rocof_gen", "R", "Ta", "Dp", "wc", "despeje", "tamano"):
    m[columna] = pd.to_numeric(m[columna].astype(str).str.replace(",", "."), errors="coerce")
m["terminado"] = a_bool(m["terminado"])
m["normal"] = m["despeje"] <= NORMAL_MAX

# Cumplimiento de cada escenario
m["ok_normal"] = (~m["terminado"] & m["zeta"].notna() & (m["zeta"] >= cfg.ZETA_MINIMA)
                  & (m["v_700ms"] >= cfg.LIMITE_V_POSFALLA)
                  & ((m["pico_corriente"].isna()) | (m["pico_corriente"] <= cfg.LIMITE_CORRIENTE)))
m["ok_robustez"] = ~m["terminado"]           # la terminacion incluye perdida de sincronismo y frecuencia fuera de 57,5-63 Hz
m["ok"] = np.where(m["normal"], m["ok_normal"], m["ok_robustez"])

# ---------- 1) Resumen por metodo y tamano ----------
filas = []
for (metodo, tamano), g in m[m["metodo"] != "sin_bess"].groupby(["metodo", "tamano"]):
    n, r = g[g["normal"]], g[~g["normal"]]
    term = r[r["terminado"]]
    filas.append({"metodo": metodo, "tamano": int(tamano),
                  "Ta": g["Ta"].iloc[0], "Dp": g["Dp"].iloc[0], "wc": g["wc"].iloc[0],
                  "normales_ok": f"{int(n['ok_normal'].sum())}/{len(n)}",
                  "zeta_min": n.loc[~n["terminado"], "zeta"].min(),
                  "term_150": len(term), "lineas_term": ",".join(sorted(term["linea"])) or "-",
                  "R": g["R"].mean(), "rocof_max": n["pico_rocof_gen"].max(),
                  "cumple": bool(n["ok_normal"].all() and r["ok_robustez"].all())})
res = pd.DataFrame(filas).sort_values(["metodo", "tamano"])
res.to_csv(CARPETA / "resumen_metodos.csv", index=False, sep=";", decimal=",")

print("=== 1) Cumple todo (S = si, . = no, vacio = sin ajuste) ===")
tabla = res.pivot(index="tamano", columns="metodo", values="cumple").replace({True: "S", False: "."}).fillna("")
print(tabla.to_string())

print("\n=== 2) zeta minimo de los normales [%] ===")
print((100 * res.pivot(index="tamano", columns="metodo", values="zeta_min")).round(2).to_string())

print("\n=== 3) Terminaciones a 150 ms (lineas) ===")
print(res.pivot(index="tamano", columns="metodo", values="lineas_term").fillna("").to_string())

print("\n=== 4) Recompensa promedio (24 escenarios) ===")
print(res.pivot(index="tamano", columns="metodo", values="R").round(3).to_string())

# ---------- 2) Limites de cada metodo ----------
print("\n=== 5) Limites de cada metodo ===")
for metodo, g in res.groupby("metodo"):
    cumplen = sorted(g.loc[g["cumple"], "tamano"])
    probados = sorted(g["tamano"])
    if cumplen:
        huecos = [t for t in probados if cumplen[0] < t < cumplen[-1] and t not in cumplen]
        print(f"   {metodo:20s}: cumplen {cumplen} | menor = {cumplen[0]} | mayor = {cumplen[-1]} | huecos = {huecos or 'ninguno'}")
    else:
        print(f"   {metodo:20s}: ningun tamano cumple")

# ---------- 3) Generalizacion del agente (4 grupos) ----------
print("\n=== 6) Generalizacion del agente: % de escenarios que cumplen ===")
agente = m[m["metodo"].str.startswith("agente")].copy()
agente["tamano_visto"] = agente["tamano"].isin(cfg.TAMANOS_FIJO_ENTRENAMIENTO)
agente["linea_vista"] = agente["linea"].isin(cfg.LINEAS_ENTRENAMIENTO)
grupos = agente.groupby(["tamano_visto", "linea_vista"])["ok"].agg(["mean", "size"])
grupos["mean"] = (100 * grupos["mean"]).round(1)
print(grupos.rename(columns={"mean": "% cumple", "size": "escenarios"}).to_string())

# ---------- 4) RoCoF (aparte del criterio) ----------
print("\n=== 7) RoCoF maximo de los generadores en los normales [Hz/s] (limite de la recompensa: 1) ===")
print(res.pivot(index="tamano", columns="metodo", values="rocof_max").round(3).to_string())

print("\n=== Sin BESS ===")
s = m[m["metodo"] == "sin_bess"]
print(f"   zeta minimo (normales) = {100 * s.loc[s['normal'] & ~s['terminado'], 'zeta'].min():.2f} % | "
      f"terminaciones a 150 ms = {int(s.loc[~s['normal'], 'terminado'].sum())}")
print(f"\nResumen guardado en {CARPETA / 'resumen_metodos.csv'}")