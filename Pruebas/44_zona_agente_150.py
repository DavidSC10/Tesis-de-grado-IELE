"""
44_zona_agente_150.py
Hay ajustes que cumplan con 150 MVA CERCA de donde esta el agente (Dp alto, wc bajo, Ta alto)?
Se simulan en Line3 con 90 ms (la falla que limita el zeta), junto al ajuste actual del agente y el de Optuna.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from entorno_fijo import C_DIV_INICIAL

TAMANO = 150
AJUSTES = [("Agente (bloque 8)", 16.49, 80.0, 0.20),
           ("Optuna",            19.49, 39.59, 0.26),
           ("Ta 18",             18.0, 80.0, 0.20),
           ("Ta 20",             20.0, 80.0, 0.20),
           ("Ta 20, Dp 70",      20.0, 70.0, 0.20),
           ("Ta 20, Dp 60",      20.0, 60.0, 0.20),
           ("Ta 20, wc 0,25",    20.0, 80.0, 0.25),
           ("Ta 20, Dp 50, wc 0,25", 20.0, 50.0, 0.25)]

cfg.C_DIV = C_DIV_INICIAL
referencias = cargar_normalizacion(TAMANO)["referencias_M"]
interfaz = InterfazPF()
try:
    print(f"{TAMANO} MVA, Line3 con 90 ms\n")
    for nombre, ta, dp, wc in AJUSTES:
        r = ejecutar_episodio_fijo(interfaz, TAMANO, "Line3", 0.090, {"Ta": ta, "Dp": dp, "wc": wc}, referencias)
        zeta = r.get("terminos", {}).get("zeta")
        texto = f"{100 * zeta:5.2f} %" if zeta is not None else "  --  "
        print(f"   {nombre:24s} | Ta = {ta:5.2f}, Dp = {dp:5.2f}, wc = {wc:4.2f} | zeta = {texto} | R = {r['R']:8.3f}")
finally:
    interfaz.restaurar_base()
    print("\nProyecto restaurado.")