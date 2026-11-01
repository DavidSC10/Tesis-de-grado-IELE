"""
51_potencia_energia.py
Potencia y energia del BESS por falla: el agente con 200 y 300 MVA y Optuna directo con 200 MVA,
en los 24 escenarios (6 lineas x 80, 90, 100 y 150 ms). La fuente DC es ideal, asi que la energia
se calcula integrando la potencia medida (Pmeas, en pu de la potencia nominal del convertidor).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from entorno_fijo import C_DIV_INICIAL
from evaluar_fijo import ajustes_por_metodo, LINEAS, DESPEJES, CARPETA

ajustes = ajustes_por_metodo()
agente = next(v for k, v in ajustes.items() if k.startswith("agente"))
CASOS = [("agente", 200, agente[200]), ("agente", 300, agente[300]), ("optuna_directo", 200, ajustes["optuna_directo"][200])]


def energias(t, p_pu, s_mva):
    """Potencia y energia a partir de P(t) en pu de S. Devuelve MW y MWh."""
    t_u, p = sn.quitar_repetidos(t, p_pu)
    p_mw = p * s_mva
    dt = np.diff(t_u)
    media = (p_mw[1:] + p_mw[:-1]) / 2
    acumulada = np.concatenate(([0.0], np.cumsum(media * dt))) / 3600          # MWh en el tiempo
    positiva = float(np.sum(np.maximum(media, 0) * dt)) / 3600
    negativa = float(np.sum(np.minimum(media, 0) * dt)) / 3600
    return {"P_max_MW": float(np.max(np.abs(p_mw))), "P_mas_MW": float(p_mw.max()), "P_menos_MW": float(p_mw.min()),
            "E_positiva_MWh": positiva, "E_negativa_MWh": negativa, "E_neta_MWh": float(acumulada[-1]),
            "E_desviacion_max_MWh": float(np.max(np.abs(acumulada)))}


interfaz = InterfazPF()
filas = []
try:
    cfg.C_DIV = C_DIV_INICIAL
    for metodo, tamano, ajuste in CASOS:
        referencias = cargar_normalizacion(tamano)["referencias_M"]
        for linea in LINEAS:
            for despeje in DESPEJES:
                r = ejecutar_episodio_fijo(interfaz, tamano, linea, despeje, ajuste, referencias, guardar_senales=True)
                snom = interfaz.convertidor.GetAttribute("Snom")                  # comprobacion de la base
                if r.get("senales") is None or "pmeas" not in r["senales"][1]:
                    print(f"   {metodo} {tamano} MVA {linea} {int(1000 * despeje)} ms: sin senal de potencia")
                    continue
                t, datos = r["senales"]
                filas.append({"metodo": metodo, "tamano": tamano, "linea": linea, "despeje_ms": int(round(1000 * despeje)),
                              "Snom_convertidor": snom, "terminado": bool(r.get("terminacion", {}).get("terminado")),
                              **energias(t, datos["pmeas"], tamano)})
        print(f"   {metodo} {tamano} MVA listo (Snom del convertidor = {snom})")
finally:
    interfaz.restaurar_base()

tabla = pd.DataFrame(filas)
tabla.to_csv(CARPETA / "potencia_energia.csv", index=False, sep=";", decimal=",")
pd.set_option("display.width", 250)
print("\n=== Peor caso de cada metodo y tamano ===")
for (metodo, tamano), g in tabla.groupby(["metodo", "tamano"]):
    p, e = g.loc[g["P_max_MW"].idxmax()], g.loc[g["E_desviacion_max_MWh"].idxmax()]
    print(f"   {metodo:15s} {tamano} MVA | P max = {p['P_max_MW']:7.1f} MW ({p['linea']}, {p['despeje_ms']} ms) | "
          f"desviacion max de energia = {1000 * e['E_desviacion_max_MWh']:7.2f} MWh x1e-3 ({e['linea']}, {e['despeje_ms']} ms)")
print("\n=== Promedios por metodo y tamano ===")
print(tabla.groupby(["metodo", "tamano"])[["P_max_MW", "E_positiva_MWh", "E_negativa_MWh", "E_neta_MWh",
                                           "E_desviacion_max_MWh"]].mean().round(4).to_string())
print(f"\nGuardado en {CARPETA / 'potencia_energia.csv'}. Proyecto restaurado.")