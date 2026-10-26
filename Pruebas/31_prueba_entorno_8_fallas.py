"""
31_prueba_entorno_8_fallas.py
Un episodio del entorno de 8 fallas con el ajuste de Optuna para 550 MVA (despejes de 90 ms).
La recompensa debe parecerse a la nota de ese ajuste en Optuna (-1,67).
"""
import sys
import json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
import entorno_fijo
from interfaz_pf import InterfazPF

with open(cfg.carpeta_tamano(550) / "ajuste_fijo_optuna.json", encoding="utf-8") as f:
    AJUSTE = json.load(f)["parametros"]

# Solo para esta prueba: que el entorno use el ajuste de Optuna, sin importar la accion
entorno_fijo.EntornoBESS.accion_fisica = staticmethod(lambda accion: dict(AJUSTE))

interfaz = InterfazPF()
try:
    entorno = entorno_fijo.EntornoFijo(interfaz, semilla=0, verificar_cada=1)
    escenario = {"tamano": 550, "despejes": {linea: 0.090 for linea in cfg.LINEAS_ENTRENAMIENTO}}
    estado, _ = entorno.reset(options=escenario)
    _, R, terminado, truncado, info = entorno.step(np.zeros(3, dtype=np.float32))
    print(f"Ajuste: {AJUSTE}")
    print(f"R del episodio = {R:.4f}  (referencia de Optuna: -1.67)")
    print(f"   R normales = {info['R_normales']:.4f} | R 150 ms = {info['R_robustez']:.4f}")
    print(f"   comprobacion: 0,75 x normales + 0,25 x 150 ms = "
          f"{0.75 * info['R_normales'] + 0.25 * info['R_robustez']:.4f}")
    print(f"   terminaciones: normales = {info['term_normales']}, 150 ms = {info['term_robustez']}")
    print(f"   zeta min (normales) = {info['zeta_min']:.4f} | verificada = {info['verificada']}")
    print(f"   terminated = {terminado}, truncated = {truncado}, errores = {info['errores']}")
finally:
    interfaz.restaurar_base()
    print("Proyecto restaurado.")