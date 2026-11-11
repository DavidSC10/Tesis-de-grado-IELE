"""
Nombre del Módulo: potencia_energia.py
Descripción: Archivo que calcula la potencia y la energia del BESS en cada falla con el agente en los tamanos minimo, recomendado y
    robusto, y con Optuna directo de 200 MVA, en los 24 escenarios. Como la fuente DC es ideal, la energia se calcula integrando la
    potencia medida, que esta en pu de la potencia nominal del convertidor y es positiva cuando el BESS inyecta.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from entorno_fijo import C_DIV_INICIAL
from entrenar_fijo import carpeta_semilla_fijo, ajuste_del_agente
from evaluar_fijo import ajustes_por_metodo, LINEAS, DESPEJES, CARPETA

#Agente elegido, para los tamanos del barrido fino que no estan en la evaluacion.
semilla = cfg.SEMILLAS[0]
with open(carpeta_semilla_fijo(semilla) / "resumen.json", encoding="utf-8") as f:
    elegido = json.load(f)["agente_elegido"]
modelo = SAC.load(carpeta_semilla_fijo(semilla) / elegido, device="cpu")

ajustes = ajustes_por_metodo()
agente = next(v for k, v in ajustes.items() if k.startswith("agente"))
CASOS = [("agente", 190, ajuste_del_agente(modelo, 190)), ("agente", 300, agente[300])]

def energias(t, p_pu, s_mva):
    "Funcion que calcula la potencia en MW y la energia en MWh a partir de la potencia en pu de S"
    t_u, p = sn.quitar_repetidos(t, p_pu)
    p_mw = p*s_mva
    dt = np.diff(t_u)
    media = (p_mw[1:] + p_mw[:-1])/2
    acumulada = np.concatenate(([0], np.cumsum(media*dt)))/3600 # Energia acumulada en el tiempo
    descarga = float(np.sum(np.maximum(media, 0)*dt))/3600
    carga = float(np.sum(np.minimum(media, 0)*dt))/3600
    return {"P_max_MW": float(np.max(np.abs(p_mw))), "P_max_pu": float(np.max(np.abs(p))),
            "P_inyectada_max_MW": float(p_mw.max()), "P_absorbida_max_MW": float(p_mw.min()),
            "E_descarga_MWh": descarga, "E_carga_MWh": carga, "E_neta_MWh": float(acumulada[-1]),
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
                snom = interfaz.convertidor.GetAttribute("Snom") # Para comprobar la base de la potencia
                if r.get("senales") is None or "pmeas" not in r["senales"][1]:
                    print(f"   {metodo} con {tamano} MVA en {linea} con {int(1000*despeje)} ms no tiene senal de potencia")
                    continue
                t, datos = r["senales"]
                filas.append({"metodo": metodo, "tamano": tamano, "linea": linea, "despeje_ms": int(round(1000*despeje)),
                              "Snom_convertidor": snom, "terminado": bool(r.get("terminacion", {}).get("terminado")),
                              **energias(t, datos["pmeas"], tamano)})
        print(f"{metodo} con {tamano} MVA listo, con Snom del convertidor de {snom} MVA")
finally:
    interfaz.restaurar_base()

tabla = pd.DataFrame(filas)
tabla.to_csv(CARPETA / "potencia_energia.csv", index=False, sep=";", decimal=",")
pd.set_option("display.width", 250)

print("\nPeor caso de cada metodo y tamano")
for (metodo, tamano), g in tabla.groupby(["metodo", "tamano"]):
    p, e = g.loc[g["P_max_MW"].idxmax()], g.loc[g["E_desviacion_max_MWh"].idxmax()]
    print(f"   {metodo} con {tamano} MVA: potencia maxima de {p['P_max_MW']:.1f} MW ({p['P_max_pu']:.2f} pu) en {p['linea']} con "
          f"{p['despeje_ms']} ms, y desviacion maxima de energia de {1000*e['E_desviacion_max_MWh']:.1f} kWh en {e['linea']} con "
          f"{e['despeje_ms']} ms")

print("\nPromedios por metodo y tamano, con la potencia en MW y la energia en kWh")
promedios = tabla.groupby(["metodo", "tamano"])[["P_max_MW", "E_descarga_MWh", "E_carga_MWh", "E_neta_MWh", "E_desviacion_max_MWh"]].mean()
promedios[["E_descarga_MWh", "E_carga_MWh", "E_neta_MWh", "E_desviacion_max_MWh"]] *= 1000
print(promedios.rename(columns=lambda c: c.replace("_MWh", "_kWh")).round(1).to_string())