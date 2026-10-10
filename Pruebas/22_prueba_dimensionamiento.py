"""
22_prueba_dimensionamiento.py
Prueba corta de todas las etapas del dimensionamiento con un tamano de prueba (751 MVA).
Al terminar, BORRAR la carpeta resultados/751MVA.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica"))
import configuracion as cfg
import barrido
import dimensionamiento as dim
from interfaz_pf import InterfazPF
from normalizacion import normalizar, guardar, cargar_normalizacion
from entrenar import entrenar_semilla
from evaluar import evaluar, resumen

TAMANO = 751
interfaz = InterfazPF()


def revisar_tamano(etapa):
    print(f"   -> tamano en PowerFactory despues de '{etapa}': {interfaz.leer_tamano()}")


try:
    # 1) Normalizacion reducida
    filas, norm = normalizar(interfaz, TAMANO, lineas=["Line13", "Line3"], despejes=[0.080, 0.100])
    guardar(filas, norm)
    revisar_tamano("normalizacion")

    # 2) Mejor conjunto fijo con solo 3 intentos
    barrido.N_INTENTOS = 3
    dim.etapa_mejor_fijo(interfaz, TAMANO)
    revisar_tamano("mejor conjunto fijo")

    # 3) C_div
    dim.etapa_c_div(TAMANO)

    # 4) Entrenamiento corto
    r = entrenar_semilla(interfaz, cargar_normalizacion(TAMANO), TAMANO, 0,
                         episodios=20, validar_cada=10, iniciales=10)
    print(f"   entrenamiento: mejor nota = {r['mejor_nota']:.4f} | tamano en el resumen = {r['tamano_mva']}")
    revisar_tamano("entrenamiento")

    # 5) Evaluacion de un solo escenario
    tabla = evaluar(interfaz, cargar_normalizacion(TAMANO), TAMANO,
                    escenarios=[("prueba", "Line8", 0.100)], semillas=[0])
    print(resumen(tabla).round(4).to_string())
    revisar_tamano("evaluacion")
finally:
    interfaz.restaurar_base()
    print("\nProyecto restaurado. Tamano final:", interfaz.leer_tamano())