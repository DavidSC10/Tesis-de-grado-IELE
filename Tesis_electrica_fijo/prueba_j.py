"""
Nombre del Módulo: prueba_j.py
Descripción: Script temporal para comprobar que la J ordena bien los ajustes del estudio de sensibilidad y calcular C_DIV.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import json
import numpy as np
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF
from episodio import simular_falla
from normalizacion import ARCHIVO_NORMALIZACION

CASOS = {"Linea base": {}, "Ta = 20": {"Ta": 20}, "Dp = 1": {"Dp": 1}, "Dp = 40": {"Dp": 40}, "wc = 0.2": {"wc": 0.2},
         "wc = 1": {"wc": 1}, "Ki = 2": {"Ki": 2}, "Ki = 4": {"Ki": 4}, "Kq = 0.06": {"Kq": 0.06}, "Kq = 0.21": {"Kq": 0.21}}

with open(ARCHIVO_NORMALIZACION, encoding="utf-8") as archivo:
    referencias = json.load(archivo)["referencias_M"]

interfaz = InterfazPF()
resultados = {}
try:
    for nombre, parametros in CASOS.items():
        resultados[nombre] = [simular_falla(interfaz, linea, despeje, parametros)
                              for linea in cfg.LINEAS_ENTRENAMIENTO for despeje in (0.08, 0.1)]
        print(f"{nombre} listo")
finally:
    interfaz.restaurar_base()

def termino(r):
    "Funcion que dice si la falla termino antes de tiempo o no se pudo evaluar"
    return bool(r["error"] or r["divergio"] or r["metricas"]["terminado"])

#C_DIV como el doble del peor costo de una simulacion completa, igual que en la electronica.
completas = [sn.costo_falla(r, referencias)[0] for lista in resultados.values() for r in lista if not termino(r)]
cfg.C_DIV = 2*max(completas)
print(f"El peor costo de una simulacion completa fue {max(completas):.2f}, asi que C_DIV queda en {cfg.C_DIV:.2f}")

#Orden de los ajustes de mejor a peor.
filas = []
for nombre, lista in resultados.items():
    detalles = [sn.costo_falla(r, referencias)[1] for r in lista]
    validos = [d for d in detalles if not d["terminado"]]
    filas.append((sn.costo_paso(lista, referencias), nombre, len(lista) - len(validos), validos))
print("Ajustes ordenados de mejor a peor:")
for J, nombre, terminadas, validos in sorted(filas):
    desempeno = f"{np.mean([d['desempeno'] for d in validos]):.3f}" if validos else "sin datos"
    zeta_mal = sum(d["p_zeta"] > 0 for d in validos)
    print(f"  {nombre}: J de {J:.3f}, desempeno promedio de {desempeno}, {zeta_mal} fallas con zeta bajo el 8 % "
          f"y {terminadas} de 8 que terminan antes")