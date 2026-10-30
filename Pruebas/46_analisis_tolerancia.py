"""
46_analisis_tolerancia.py
Tolerancia del enfoque fijo (rango nuevo): cuantas de las 6 variaciones cumplen por metodo y tamano,
y el tamano robusto (exacto y 6/6) y recomendado (exacto y >= 5/6). No usa PowerFactory.
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg

CARPETA = cfg.CARPETA_RESULTADOS / "evaluacion_fijo"
NORMAL_MAX = 0.100 + 1e-9
pd.set_option("display.width", 250)


def a_bool(serie):
    return serie.astype(str).str.strip().str.lower().eq("true")


t = pd.read_csv(CARPETA / "tolerancia.csv", sep=";", dtype=str)
VARIANTES = ["base", "Dp -5%", "Dp +5%", "Ta -1", "Ta +1", "wc -0.05", "wc +0.05"]
t = t[t["variante"].isin(VARIANTES)]                 # se ignoran las filas viejas de wc +-0.1

for columna in ("zeta", "v_700ms", "pico_corriente", "despeje", "tamano"):
    t[columna] = pd.to_numeric(t[columna].str.replace(",", "."), errors="coerce")
t["terminado"] = a_bool(t["terminado"])
t["normal"] = t["despeje"] <= NORMAL_MAX
t["ok"] = ~t["terminado"]
t.loc[t["normal"], "ok"] &= (t["zeta"].notna() & (t["zeta"] >= cfg.ZETA_MINIMA)
                             & (t["v_700ms"] >= cfg.LIMITE_V_POSFALLA)
                             & (t["pico_corriente"].isna() | (t["pico_corriente"] <= cfg.LIMITE_CORRIENTE)))

print("Variaciones encontradas:", sorted(t["variante"].unique()), "\n")

# Cumplimiento de cada variacion (todas sus simulaciones deben cumplir)
por_var = t.groupby(["metodo", "tamano", "variante"])["ok"].all().reset_index()
variaciones = por_var[por_var["variante"] != "base"]
conteo = variaciones.groupby(["metodo", "tamano"]).agg(
    cumplen=("ok", "sum"), total=("ok", "size"),
    fallan=("variante", lambda v: ",".join(sorted(v[~variaciones.loc[v.index, "ok"]])) or "-")).reset_index()

# Cruce con la evaluacion principal (el ajuste exacto en los 24 escenarios)
res = pd.read_csv(CARPETA / "resumen_metodos.csv", sep=";", decimal=",")
res["cumple"] = a_bool(res["cumple"])
tabla = conteo.merge(res[["metodo", "tamano", "cumple"]], on=["metodo", "tamano"], how="left")
tabla["robusto"] = tabla["cumple"] & (tabla["cumplen"] == tabla["total"])
tabla["recomendado"] = tabla["cumple"] & (tabla["cumplen"] >= tabla["total"] - 1)
tabla["texto"] = tabla.apply(lambda f: f"{'S' if f['cumple'] else '.'} {int(f['cumplen'])}/{int(f['total'])}", axis=1)
tabla.to_csv(CARPETA / "tolerancia_resumen.csv", index=False, sep=";", decimal=",")

print("=== 1) Exacto (S/.) y variaciones que cumplen ===")
print(tabla.pivot(index="tamano", columns="metodo", values="texto").fillna("").to_string())

print("\n=== 2) Variaciones que fallan (solo donde el ajuste exacto cumple) ===")
print(tabla[tabla["cumple"]][["metodo", "tamano", "cumplen", "total", "fallan"]].to_string(index=False))

print("\n=== 3) Tamano robusto (exacto y 6/6) y recomendado (exacto y >= 5/6) ===")
for metodo, g in tabla.groupby("metodo"):
    robustos = sorted(g.loc[g["robusto"], "tamano"].astype(int))
    recomendados = sorted(g.loc[g["recomendado"], "tamano"].astype(int))
    print(f"   {metodo:15s}: robustos = {robustos or 'ninguno'} | recomendados = {recomendados or 'ninguno'}")
    print(f"   {'':15s}  -> menor robusto = {robustos[0] if robustos else '--'} | "
          f"menor recomendado = {recomendados[0] if recomendados else '--'}")

if "base" in set(t["variante"]):
    base = por_var[por_var["variante"] == "base"].merge(res[["metodo", "tamano", "cumple"]], on=["metodo", "tamano"])
    print(f"\nComprobacion: la version 'base' de la tolerancia coincide con la evaluacion en "
          f"{int((base['ok'] == base['cumple']).sum())} de {len(base)} casos "
          f"(puede diferir: la tolerancia usa solo 90 y 150 ms).")