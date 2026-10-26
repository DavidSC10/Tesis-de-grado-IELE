"""
38_margen_estabilidad.py
Margen de estabilidad del agente ante las fallas mas severas con 150 ms:
Line5 con 400, 450 y 500 MVA (el hueco de 450), y Line1 con 550 y 600 MVA (el limite superior).
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from stable_baselines3 import SAC
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from entorno_fijo import C_DIV_INICIAL
from entrenar_fijo import carpeta_semilla_fijo, ajuste_del_agente

with open(carpeta_semilla_fijo(0) / "resumen.json", encoding="utf-8") as f:
    modelo = SAC.load(carpeta_semilla_fijo(0) / json.load(f)["agente_elegido"], device="cpu")

CASOS = [("Line5", 400), ("Line5", 450), ("Line5", 500), ("Line1", 550), ("Line1", 600)]
cfg.C_DIV = C_DIV_INICIAL
interfaz = InterfazPF()
try:
    for linea, tamano in CASOS:
        ajuste = ajuste_del_agente(modelo, tamano)
        r = ejecutar_episodio_fijo(interfaz, tamano, linea, cfg.DESPEJE_ROBUSTEZ_FIJO, ajuste,
                                   cargar_normalizacion(tamano)["referencias_M"])
        if r["error"] or r["divergio"]:
            print(f"{linea} {tamano} MVA | error: {r['error'] or 'divergencia'}")
            continue
        term = r["terminacion"]
        estado = (f"TERMINA por {term['causa']} en t = {term['instante']:.2f} s" if term["terminado"]
                  else "sobrevive")
        print(f"{linea} 150 ms | {tamano} MVA | ajuste ({ajuste['Ta']:.2f}; {ajuste['Dp']:.2f}; {ajuste['wc']:.2f}) | "
              f"{estado:34s} | angulo max = {term['dif_angulo_max']:6.1f} grados | "
              f"f = {term['f_min']:.3f} a {term['f_max']:.3f} Hz")
finally:
    interfaz.restaurar_base()
    print("Proyecto restaurado.")