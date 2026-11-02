"""
Nombre del Módulo: analisis_tolerancia.py
Descripción: Archivo que analiza la prueba de tolerancia del enfoque fijo: cuantas de las 6 variaciones cumplen por metodo y tamano,
    y el tamano robusto (ajuste exacto y 6 de 6) y el recomendado (ajuste exacto y al menos 5 de 6). Solo lee los resultados.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg

CARPETA = cfg.CARPETA_RESULTADOS / "evaluacion_fijo"
NORMAL_MAX = 0.1 + 1e-9
VARIANTES = ["base", "Dp -5%", "Dp +5%", "Ta -1", "Ta +1", "wc -0.05", "wc +0.05"] # Versiones de la prueba de tolerancia
pd.set_option("display.width", 250)

def a_bool(serie):
    "Funcion que convierte a booleano una columna leida del CSV"
    return serie.astype(str).str.strip().str.lower().eq("true")

t = pd.read_csv(CARPETA / "tolerancia.csv", sep=";", dtype=str)
t = t[t["variante"].isin(VARIANTES)]
for columna in ("zeta", "v_700ms", "pico_corriente", "despeje", "tamano"):
    t[columna] = pd.to_numeric(t[columna].str.replace(",", "."), errors="coerce")
t["terminado"] = a_bool(t["terminado"])
t["normal"] = t["despeje"] <= NORMAL_MAX
t["ok"] = ~t["terminado"]
t.loc[t["normal"], "ok"] &= (t["zeta"].notna() & (t["zeta"] >= cfg.ZETA_MINIMA) & (t["v_700ms"] >= cfg.LIMITE_V_POSFALLA)
                             & (t["pico_corriente"].isna() | (t["pico_corriente"] <= cfg.LIMITE_CORRIENTE)))

#Una variacion cumple si cumplen todas sus simulaciones.
por_var = t.groupby(["metodo", "tamano", "variante"])["ok"].all().reset_index()
variaciones = por_var[por_var["variante"] != "base"]
conteo = variaciones.groupby(["metodo", "tamano"]).agg(cumplen=("ok", "sum"), total=("ok", "size"),
                                                       fallan=("variante", lambda v: ",".join(sorted(v[~variaciones.loc[v.index, "ok"]])) or "-")).reset_index()

#Cruce con la evaluacion principal, donde se revisa el ajuste exacto en los 24 escenarios.
res = pd.read_csv(CARPETA / "resumen_metodos.csv", sep=";", decimal=",")
res["cumple"] = a_bool(res["cumple"])
tabla = conteo.merge(res[["metodo", "tamano", "cumple"]], on=["metodo", "tamano"], how="left")
tabla["robusto"] = tabla["cumple"] & (tabla["cumplen"] == tabla["total"])
tabla["recomendado"] = tabla["cumple"] & (tabla["cumplen"] >= tabla["total"] - 1)
tabla["texto"] = tabla.apply(lambda f: f"{'si' if f['cumple'] else 'no'} {int(f['cumplen'])}/{int(f['total'])}", axis=1)
tabla.to_csv(CARPETA / "tolerancia_resumen.csv", index=False, sep=";", decimal=",")

print("Si el ajuste exacto cumple y cuantas variaciones cumplen")
print(tabla.pivot(index="tamano", columns="metodo", values="texto").fillna("").to_string())

print("\nVariaciones que fallan donde el ajuste exacto cumple")
print(tabla[tabla["cumple"]][["metodo", "tamano", "cumplen", "total", "fallan"]].to_string(index=False))

print("\nTamanos robustos (6 de 6) y recomendados (al menos 5 de 6)")
for metodo, g in tabla.groupby("metodo"):
    robustos = sorted(g.loc[g["robusto"], "tamano"].astype(int))
    recomendados = sorted(g.loc[g["recomendado"], "tamano"].astype(int))
    texto_rob = f"el menor robusto es {robustos[0]} MVA" if robustos else "ninguno es robusto"
    texto_rec = f"el menor recomendado es {recomendados[0]} MVA" if recomendados else "ninguno es recomendado"
    print(f"   {metodo}: robustos {robustos or 'ninguno'} y recomendados {recomendados or 'ninguno'}, {texto_rob} y {texto_rec}")

base = por_var[por_var["variante"] == "base"].merge(res[["metodo", "tamano", "cumple"]], on=["metodo", "tamano"])
print(f"\nLa version base de la tolerancia coincide con la evaluacion en {int((base['ok'] == base['cumple']).sum())} de {len(base)} casos, "
      f"aunque la tolerancia solo usa 90 y 150 ms")