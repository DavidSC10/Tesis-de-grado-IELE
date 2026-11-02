"""
Nombre del Módulo: normalizacion.py
Descripción: Archivo donde se van a correr las 44 simulaciones de la linea base, para obtener los valores M con los que se
    normalizan los indicadores y una tabla con los registros de cada simulacion.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import csv
import json
import numpy as np
import configuracion as cfg
from interfaz_pf import InterfazPF
from episodio import simular_falla, PARAMETROS_BASE

ARCHIVO_NORMALIZACION = cfg.CARPETA_RESULTADOS / "normalizacion.json"
ARCHIVO_TABLA = cfg.CARPETA_RESULTADOS / "normalizacion_registros.csv"

def correr_linea_base(interfaz):
    "Funcion que simula la linea base en las 44 fallas de la normalizacion y devuelve los resultados"
    resultados = []
    for linea in cfg.LINEAS_ENTRENAMIENTO:
        for despeje in cfg.DESPEJES_NORMALIZACION:
            r = simular_falla(interfaz, linea, despeje)
            resultados.append(r)
            if r["error"] or r["divergio"] or r["metricas"]["terminado"]:
                print(f"{linea} con {1000*despeje:.0f} ms no termino bien: {r['error'] or 'diverge' if r['error'] or r['divergio'] else r['metricas']['causa']}")
            else:
                print(f"{linea} con {1000*despeje:.0f} ms lista, zeta de {100*r['metricas']['zeta']:.2f} %")
    return resultados

def valores_m(resultados):
    "Funcion que calcula el promedio de cada indicador con la linea base, que son los valores M"
    return {nombre: float(np.mean([r["metricas"][nombre] for r in resultados])) for nombre in cfg.ORDEN_INDICADORES}

def guardar_tabla(resultados):
    "Funcion que guarda en un csv los indicadores y el cumplimiento de cada simulacion"
    columnas = ["linea", "despeje"] + cfg.ORDEN_INDICADORES + ["zeta", "f_modo", "pico_rocof", "v_min_despues_700ms", "cumple_todo"]
    with open(ARCHIVO_TABLA, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(columnas)
        for r in resultados:
            escritor.writerow([r["linea"], r["despeje"]] + [r["metricas"][c] for c in columnas[2:]])

if __name__ == "__main__":
    cfg.CARPETA_RESULTADOS.mkdir(exist_ok=True)
    interfaz = InterfazPF()
    try:
        resultados = correr_linea_base(interfaz)
    finally:
        interfaz.restaurar_base()

    #La linea base debe sobrevivir a todas las fallas, si no los valores M no sirven.
    malas = [r for r in resultados if r["error"] or r["divergio"] or r["metricas"]["terminado"]]
    if malas:
        raise RuntimeError(f"La linea base no termino bien en {len(malas)} de las {len(resultados)} fallas, no se guardo nada")

    m = valores_m(resultados)
    with open(ARCHIVO_NORMALIZACION, "w", encoding="utf-8") as archivo:
        json.dump({"linea_base": PARAMETROS_BASE, "despejes": cfg.DESPEJES_NORMALIZACION, "lineas": cfg.LINEAS_ENTRENAMIENTO,
                   "referencias_M": m}, archivo, indent=2)
    guardar_tabla(resultados)
    print("Valores M de la linea base:")
    for nombre, valor in m.items():
        print(f"  {nombre}: {valor:.6g}")
    zetas = [r["metricas"]["zeta"] for r in resultados if r["metricas"]["zeta"] is not None]
    print(f"Cumplen todo {sum(r['metricas']['cumple_todo'] for r in resultados)} de {len(resultados)} fallas, con zeta entre "
          f"{100*min(zetas):.2f} y {100*max(zetas):.2f} %")