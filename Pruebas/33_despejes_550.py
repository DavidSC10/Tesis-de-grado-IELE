"""
33_despejes_550.py
Hipotesis: el ajuste de Optuna para 550 MVA (zeta min = 8,08 % con 80, 90 y 100 ms) cae por debajo
de 7,95 % con despejes intermedios, y por eso el agente prefiere un ajuste con mas margen.
Compara ambos ajustes con despejes de 80 a 100 ms cada 2 ms, en las 4 lineas de entrenamiento.
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from stable_baselines3 import SAC
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from entorno import EntornoBESS
from entorno_fijo import estado_tamano, C_DIV_INICIAL
from barrido import cumple_zeta

TAMANO = 550
DESPEJES = [round(0.080 + 0.002 * i, 3) for i in range(11)]          # 80, 82, ..., 100 ms

with open(cfg.carpeta_tamano(TAMANO) / "ajuste_fijo_optuna.json", encoding="utf-8") as f:
    ajuste_optuna = json.load(f)["parametros"]
ultimo = sorted((cfg.CARPETA_RESULTADOS / "agente_fijo" / "semilla_0").glob("agente_bloque_*.zip"))[-1]
accion, _ = SAC.load(ultimo, device="cpu").predict(estado_tamano(TAMANO), deterministic=True)
ajuste_agente = EntornoBESS.accion_fisica(accion)
ajustes = {"Optuna": ajuste_optuna, f"Agente ({ultimo.stem})": ajuste_agente}

referencias = cargar_normalizacion(TAMANO)["referencias_M"]
cfg.C_DIV = C_DIV_INICIAL
filas = []
interfaz = InterfazPF()
try:
    for nombre, parametros in ajustes.items():
        print(f"Simulando {nombre}: {parametros}")
        for linea in cfg.LINEAS_ENTRENAMIENTO:
            for despeje in DESPEJES:
                r = ejecutar_episodio_fijo(interfaz, TAMANO, linea, despeje, parametros, referencias)
                zeta = r.get("terminos", {}).get("zeta")
                filas.append({"ajuste": nombre, "linea": linea, "despeje_ms": round(despeje * 1000),
                              "R": -cfg.C_DIV if r["error"] else r["R"], "zeta": zeta,
                              "cumple": cumple_zeta(zeta), "terminado": bool(r.get("detalle", {}).get("terminado"))})
finally:
    interfaz.restaurar_base()
    print("Proyecto restaurado.\n")

tabla = pd.DataFrame(filas)
tabla.to_csv(cfg.carpeta_tamano(TAMANO) / "prueba_despejes_550.csv", index=False, sep=";", decimal=",")
pd.set_option("display.width", 200)

print("=== Resumen por ajuste (44 escenarios cada uno) ===")
for nombre, g in tabla.groupby("ajuste"):
    print(f"   {nombre:28s} | R promedio = {g['R'].mean():7.4f} | zeta min = {100 * g['zeta'].min():5.2f} % | "
          f"escenarios con zeta < 7,95 %: {int((~g['cumple']).sum())} de {len(g)} | terminados: {int(g['terminado'].sum())}")

print("\n=== zeta [%] por linea y despeje ===")
print((100 * tabla.pivot_table(index=["ajuste", "linea"], columns="despeje_ms", values="zeta")).round(2).to_string())