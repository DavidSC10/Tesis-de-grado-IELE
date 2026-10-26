"""
35_prueba_evaluar_fijo.py
Prueba corta de evaluar_fijo: solo 550 MVA, 1 linea, 2 despejes, en una carpeta aparte.
Al terminar, BORRAR resultados/evaluacion_fijo_prueba.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from interfaz_pf import InterfazPF
from evaluar_fijo import evaluar_fijo

interfaz = InterfazPF()
try:
    carpeta = cfg.CARPETA_RESULTADOS / "evaluacion_fijo_prueba"
    tabla = evaluar_fijo(interfaz, tamanos=[450, 550], lineas=["Line3"], despejes=(0.090, 0.150), carpeta=carpeta)
    print(tabla[["metodo", "tamano", "linea", "despeje", "Ta", "Dp", "wc", "R", "zeta", "terminado",
                 "tamano_visto", "linea_vista"]].round(4).to_string(index=False))
    print("\n=== Segunda llamada: debe saltar todo ===")
    evaluar_fijo(interfaz, tamanos=[450, 550], lineas=["Line3"], despejes=(0.090, 0.150), carpeta=carpeta)
finally:
    interfaz.restaurar_base()
    print("Proyecto restaurado.")