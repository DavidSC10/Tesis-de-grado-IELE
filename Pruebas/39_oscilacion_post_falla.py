"""
39_oscilacion_post_falla.py
Forma de la separacion angular entre areas despues de Line5 con 150 ms, con los ajustes del agente
para 400, 450 y 500 MVA: la oscilacion crece (inestable) o decrece (estable)?
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
import senales as sn
from stable_baselines3 import SAC
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from entorno_fijo import C_DIV_INICIAL
from entrenar_fijo import carpeta_semilla_fijo, ajuste_del_agente

with open(carpeta_semilla_fijo(0) / "resumen.json", encoding="utf-8") as f:
    modelo = SAC.load(carpeta_semilla_fijo(0) / json.load(f)["agente_elegido"], device="cpu")

INSTANTES = np.round(np.arange(1.0, 5.01, 0.25), 2)
cfg.C_DIV = C_DIV_INICIAL
columnas = {}
interfaz = InterfazPF()
try:
    for tamano in (400, 450, 500):
        ajuste = ajuste_del_agente(modelo, tamano)
        r = ejecutar_episodio_fijo(interfaz, tamano, "Line5", cfg.DESPEJE_ROBUSTEZ_FIJO, ajuste,
                                   cargar_normalizacion(tamano)["referencias_M"], guardar_senales=True)
        t, datos = r["senales"]
        t_u = sn.quitar_repetidos(t, datos["ang_Gen1"])[0]
        ang = {g: sn.quitar_repetidos(t, datos[f"ang_{g}"])[1] for g in cfg.GENERADORES}
        separacion = (ang["Gen1"] + ang["Gen2"]) / 2 - (ang["Gen3"] + ang["Gen4"]) / 2
        columnas[f"{tamano} MVA"] = np.interp(INSTANTES, t_u, separacion)
finally:
    interfaz.restaurar_base()
    print("Proyecto restaurado.\n")

pd.set_option("display.width", 200)
tabla = pd.DataFrame(columnas, index=pd.Index(INSTANTES, name="t [s]"))
print("Separacion angular entre areas [grados] (Line5, 150 ms; falla en t = 1 s, despeje en t = 1,15 s)")
print(tabla.round(1).to_string())