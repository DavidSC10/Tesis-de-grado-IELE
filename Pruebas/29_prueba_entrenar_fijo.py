"""
29_prueba_entrenar_fijo.py
Prueba corta del entrenamiento fijo: 20 episodios, examen cada 10 (solo 550 MVA), y luego CONTINUAR
hasta 30, para comprobar la reanudacion. Al terminar, BORRAR resultados/agente_fijo/semilla_99.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
from interfaz_pf import InterfazPF
from entrenar_fijo import entrenar_semilla_fijo

interfaz = InterfazPF()
try:
    print("=== Primera parte: 20 episodios ===")
    r = entrenar_semilla_fijo(interfaz, semilla=99, episodios=4, examen_cada=2, iniciales=2, tamanos_examen=[550])
    print(r)
    print("\n=== Segunda parte: continuar hasta 30 episodios ===")
    r = entrenar_semilla_fijo(interfaz, semilla=99, episodios=6, examen_cada=2, iniciales=2, tamanos_examen=[550])
    print(r)
finally:
    interfaz.restaurar_base()
    print("Proyecto restaurado.")