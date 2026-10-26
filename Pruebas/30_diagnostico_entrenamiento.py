"""
30_diagnostico_entrenamiento.py
Diagnostico del entrenamiento fijo con los episodios ya registrados (no usa PowerFactory).
Pregunta: con BESS grandes, Line5 con 150 ms termina SIEMPRE, sin importar el ajuste?
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg

archivo = cfg.CARPETA_RESULTADOS / "agente_fijo" / "semilla_0" / "episodios.csv"
ep = pd.read_csv(archivo, sep=";", decimal=",")
ep["robustez"] = ep["despeje"] > 0.100 + 1e-9
ep["bloque"] = (ep["episodio"] - 1) // 500 + 1
pd.set_option("display.width", 200)
print(f"Episodios registrados: {len(ep)}\n")

# 1) Terminaciones por tamano, separadas en despejes normales y de robustez
print("=== 1) Terminaciones por tamano ===")
t1 = ep.groupby("tamano").agg(episodios=("R", "size"),
                              normales=("robustez", lambda s: int((~s).sum())),
                              term_normales=("terminado", lambda s: int(s[~ep.loc[s.index, "robustez"]].sum())),
                              robustez=("robustez", "sum"),
                              term_robustez=("terminado", lambda s: int(s[ep.loc[s.index, "robustez"]].sum())))
print(t1.to_string(), "\n")

# 2) Line5 con 150 ms: termina siempre? (y que ajustes sobrevivieron, si alguno)
print("=== 2) Line5 con 150 ms, por tamano ===")
l5 = ep[(ep["linea"] == "Line5") & ep["robustez"]]
for tamano, g in l5.groupby("tamano"):
    sobreviven = g[~g["terminado"]]
    texto = (f"sobreviven {len(sobreviven)}: Ta {sobreviven['Ta'].min():.1f}-{sobreviven['Ta'].max():.1f}, "
             f"Dp {sobreviven['Dp'].min():.1f}-{sobreviven['Dp'].max():.1f}, "
             f"wc {sobreviven['wc'].min():.2f}-{sobreviven['wc'].max():.2f}" if len(sobreviven) else "ninguno sobrevive")
    print(f"   {tamano:4d} MVA | episodios: {len(g):3d} | terminan: {int(g['terminado'].sum()):3d} | {texto}")

# 3) Recompensa promedio en los episodios normales que NO terminaron, por tamano y por bloque
print("\n=== 3) Recompensa promedio (despejes normales, sin terminaciones), por tamano y bloque ===")
normales = ep[~ep["robustez"] & ~ep["terminado"]]
t3 = normales.pivot_table(index="tamano", columns="bloque", values="R", aggfunc="mean")
print(t3.round(3).to_string())