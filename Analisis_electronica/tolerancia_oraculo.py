"""
Nombre del Módulo: tolerancia_oraculo.py
Descripción: Archivo que hace la prueba de tolerancia al ajuste del oraculo de 150 MVA (Optuna con las 6 lineas), con las mismas 7
    versiones en las 6 lineas con 90 y 150 ms. Es solo una referencia y se guarda en evaluacion_fijo/tolerancia_oraculo.csv.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
import json
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from interfaz_pf import InterfazPF
from entorno_fijo import C_DIV_INICIAL
from evaluar_fijo import simular, variar, VARIACIONES, LINEAS, DESPEJES_TOLERANCIA, CARPETA

TAMANO = 150
with open(cfg.carpeta_tamano(TAMANO) / "optuna_oraculo" / "ajuste_fijo_optuna.json", encoding="utf-8") as f:
    AJUSTE = json.load(f)["parametros"]
print(f"Ajuste del oraculo para {TAMANO} MVA: {AJUSTE}\n")

def cumple(fila):
    "Funcion que revisa si un escenario cumple: con 150 ms basta sobrevivir y con 90 ms ademas zeta, tension y corriente"
    if fila["terminado"]:
        return False
    if fila["robustez"]:
        return True
    return (fila["zeta"] is not None and fila["zeta"] >= cfg.ZETA_MINIMA and fila["v_700ms"] >= cfg.LIMITE_V_POSFALLA
            and (fila["pico_corriente"] is None or fila["pico_corriente"] <= cfg.LIMITE_CORRIENTE))

interfaz = InterfazPF()
todas = []
try:
    cfg.C_DIV = C_DIV_INICIAL
    for nombre, parametro, valor, tipo in VARIACIONES:
        filas = simular(interfaz, "oraculo", TAMANO, variar(AJUSTE, parametro, valor, tipo), LINEAS, DESPEJES_TOLERANCIA)
        for fila in filas:
            fila["variante"] = nombre
        todas += filas
        normales = [f for f in filas if not f["robustez"] and not f["terminado"] and f["zeta"] is not None]
        peor = min(normales, key=lambda f: f["zeta"]) if normales else None
        perdidas = [f["linea"] for f in filas if f["robustez"] and f["terminado"]]
        texto_peor = f"{100*peor['zeta']:.2f} % en {peor['linea']}" if peor else "sin zeta"
        print(f"   {nombre}: cumple {all(cumple(f) for f in filas)}, zeta min con 90 ms de {texto_peor}, "
              f"perdidas con 150 ms {perdidas or 'ninguna'}")
finally:
    interfaz.restaurar_base()
    pd.DataFrame(todas).to_csv(CARPETA / "tolerancia_oraculo.csv", index=False, sep=";", decimal=",")