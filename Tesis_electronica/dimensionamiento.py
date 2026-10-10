"""
Nombre del Módulo: dimensionamiento.py
Descripción: Archivo donde se van a ejecutar las distintas etapas de episodio pero para diferentes tamanos de la BESS, desde 
    950 MVA hasta 150 MVA en pasos de 200 MVA
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""

import json
import pandas as pd
import configuracion as cfg
from interfaz_pf import InterfazPF
from normalizacion import normalizar, guardar, revisar, cargar_normalizacion
from barrido import mejor_fijo, guardar_mejor_fijo
from entrenar import entrenar_semilla
from evaluar import evaluar, resumen

C_DIV_INICIAL = cfg.C_DIV       


def etapa_normalizacion(interfaz, tamano):
    " Funcion que hace una normalizacion y cribado de la linea base (44 simulaciones)."
    if (cfg.carpeta_tamano(tamano) / "normalizacion.json").exists():
        print("   1) normalizacion: ya existe, se salta")
        return
    filas, norm = normalizar(interfaz, tamano)
    revisar(filas)
    guardar(filas, norm)
    print("   1) normalizacion: lista")


def etapa_mejor_fijo(interfaz, tamano):
    "Funcion que elige el mejor conjunto fijo con Optuna (60 intentos, el ajuste a mano como primero)."
    carpeta = cfg.carpeta_tamano(tamano)
    if (carpeta / "mejor_fijo.json").exists():
        print("   2) mejor conjunto fijo: ya existe, se salta")
        return
    interfaz.fijar_tamano(tamano)
    mejor_fijo(interfaz, cargar_normalizacion(tamano), carpeta)
    datos = guardar_mejor_fijo(tamano)
    print(f"   2) mejor conjunto fijo: {datos['parametros']} -> R = {datos['R_promedio']:.4f} "
          f"(a mano: {datos['R_promedio_base']:.4f})")


def etapa_c_div(tamano):
    "Funcion que elige el C_div de este tamano: el inicial si es al menos 1,5 x el peor costo valido; si no, 2 x el peor."
    carpeta = cfg.carpeta_tamano(tamano)
    archivo = carpeta / "c_div.json"
    if not archivo.exists():
        tabla = pd.read_csv(carpeta / "optuna_mejor_fijo.csv", sep=";", decimal=",")
        peor = float(tabla["user_attrs_peor_costo_valido"].max())
        c_div = C_DIV_INICIAL if C_DIV_INICIAL >= 1.5 * peor else round(2 * peor, 2)
        with open(archivo, "w", encoding="utf-8") as f:
            json.dump({"c_div": c_div, "peor_costo_valido": peor}, f, indent=2)
    with open(archivo, encoding="utf-8") as f:
        cfg.C_DIV = json.load(f)["c_div"]
    print(f"   3) C_div de este tamano: {cfg.C_DIV}")


def etapa_entrenamiento(interfaz, tamano):
    "Funcion que hace el entrenamiento con las semillas del dimensionamiento (salta las ya terminadas)."
    norm = cargar_normalizacion(tamano)
    for semilla in cfg.SEMILLAS_DIMENSIONAMIENTO:
        r = entrenar_semilla(interfaz, norm, tamano, semilla)
        print(f"   4) semilla {semilla}: mejor bloque = {r['mejor_bloque']}, mejor nota = {r['mejor_nota']:.4f}")


def etapa_evaluacion(interfaz, tamano):
    "Funcion que hace la evaluacion de los metodos en los 30 escenarios."
    carpeta = cfg.carpeta_tamano(tamano) / "evaluacion"
    marca = carpeta / "terminada.txt"
    if marca.exists():
        print("   5) evaluacion: ya existe, se salta")
        return
    tabla = evaluar(interfaz, cargar_normalizacion(tamano), tamano, semillas=cfg.SEMILLAS_DIMENSIONAMIENTO)
    marca.write_text("evaluacion completa", encoding="utf-8")
    print("   5) evaluacion lista:")
    print(resumen(tabla).round(4).to_string())


def dimensionar(interfaz, tamano):
    "Funcion que evidencia todas las etapas para un tamano."
    print(f"\n================ {tamano} MVA ================")
    cfg.C_DIV = C_DIV_INICIAL          # cada tamano parte del C_div inicial
    etapa_normalizacion(interfaz, tamano)
    etapa_mejor_fijo(interfaz, tamano)
    etapa_c_div(tamano)
    etapa_entrenamiento(interfaz, tamano)
    etapa_evaluacion(interfaz, tamano)


if __name__ == "__main__":
    interfaz = InterfazPF()
    try:
        for tamano in cfg.TAMANOS_DIMENSIONAMIENTO:
            dimensionar(interfaz, tamano)
    finally:
        interfaz.restaurar_base()
        print("Proyecto restaurado.")