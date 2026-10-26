"""
28_prueba_examen_fijo.py
Prueba del examen del enfoque fijo con un agente SIN entrenar (solo 550 MVA, 8 episodios).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from stable_baselines3 import SAC
from interfaz_pf import InterfazPF
from entorno_fijo import EntornoFijo
from entrenar_fijo import examen_fijo

interfaz = InterfazPF()
try:
    entorno = EntornoFijo(interfaz, semilla=0)
    modelo = SAC("MlpPolicy", entorno, seed=0, device="cpu", **cfg.HIPERPARAMETROS_SAC)
    nota, detalle, resumen = examen_fijo(modelo, interfaz, tamanos=[550])
    print("\nDetalle de los 8 episodios:")
    print(detalle.round(4).to_string(index=False))
finally:
    interfaz.restaurar_base()
    print("\nProyecto restaurado.")