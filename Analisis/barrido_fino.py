"""
Nombre del Módulo: barrido_fino.py
Descripción: Archivo que hace el barrido fino del agente entre 150 y 200 MVA con tamanos que no vio (160, 170, 180 y 190 MVA): la
    normalizacion si falta, el ajuste del agente, la evaluacion en los 24 escenarios y la prueba de tolerancia. Guarda en
    evaluacion_fijo/barrido_fino.csv y tolerancia_barrido_fino.csv, y salta los tamanos que ya estan.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
import json
from pathlib import Path
import pandas as pd
from stable_baselines3 import SAC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from interfaz_pf import InterfazPF
from normalizacion import normalizar, revisar, guardar
from entorno_fijo import C_DIV_INICIAL
from entrenar_fijo import carpeta_semilla_fijo, ajuste_del_agente
from evaluar_fijo import simular, variar, VARIACIONES, LINEAS, DESPEJES, DESPEJES_TOLERANCIA, CARPETA

TAMANOS_FINOS = [160, 170, 180, 190]
ARCHIVO_EVAL = CARPETA / "barrido_fino.csv"
ARCHIVO_TOL = CARPETA / "tolerancia_barrido_fino.csv"

#Agente elegido, el mismo de la evaluacion.
semilla = cfg.SEMILLAS[0]
with open(carpeta_semilla_fijo(semilla) / "resumen.json", encoding="utf-8") as f:
    elegido = json.load(f)["agente_elegido"]
modelo = SAC.load(carpeta_semilla_fijo(semilla) / elegido, device="cpu")
print(f"Agente de la semilla {semilla}, {elegido}\n")

#Tamanos que ya estan en el archivo, para no repetirlos.
hechos = set()
if ARCHIVO_EVAL.exists():
    hechos = set(pd.read_csv(ARCHIVO_EVAL, sep=";", decimal=",")["tamano"].astype(int))

def cumple(fila):
    "Funcion que revisa si un escenario cumple: con 150 ms basta sobrevivir y los normales ademas zeta, tension y corriente"
    if fila["terminado"]:
        return False
    if fila["robustez"]:
        return True
    z = fila.get("zeta")
    return (z is not None and z == z and z >= cfg.ZETA_MINIMA and fila["v_700ms"] >= cfg.LIMITE_V_POSFALLA
            and (fila["pico_corriente"] is None or fila["pico_corriente"] <= cfg.LIMITE_CORRIENTE))

def peor_zeta(filas):
    "Funcion que devuelve el menor zeta de las fallas normales con su linea y su despeje"
    normales = [f for f in filas if not f["robustez"] and not f["terminado"] and f.get("zeta") is not None]
    peor = min(normales, key=lambda f: f["zeta"]) if normales else None
    return f"{100*peor['zeta']:.2f} % en {peor['linea']} con {int(round(1000*peor['despeje']))} ms" if peor else "sin zeta"

interfaz = InterfazPF()
resumen = []
try:
    for tamano in TAMANOS_FINOS:
        if tamano in hechos:
            print(f"{tamano} MVA ya esta en el barrido fino")
            continue
        print(f"\nBarrido fino con {tamano} MVA")
        if not (cfg.carpeta_tamano(tamano) / "normalizacion.json").exists(): # Normalizacion solo si falta
            filas_norm, norm = normalizar(interfaz, tamano)
            revisar(filas_norm)
            guardar(filas_norm, norm)

        ajuste = ajuste_del_agente(modelo, tamano) # Al instante, sin buscar
        print(f"Ajuste del agente con Ta = {ajuste['Ta']:.2f}, Dp = {ajuste['Dp']:.2f} y wc = {ajuste['wc']:.3f}")

        #Evaluacion en los 24 escenarios.
        cfg.C_DIV = C_DIV_INICIAL
        evaluacion = simular(interfaz, "agente_fino", tamano, ajuste, LINEAS, DESPEJES)
        pd.DataFrame(evaluacion).to_csv(ARCHIVO_EVAL, mode="a", header=not ARCHIVO_EVAL.exists(), index=False, sep=";", decimal=",")
        ok = all(cumple(f) for f in evaluacion)
        perdidas = [f["linea"] for f in evaluacion if f["robustez"] and f["terminado"]]
        print(f"Evaluacion: cumple {ok}, zeta min de {peor_zeta(evaluacion)}, perdidas con 150 ms {perdidas or 'ninguna'}")

        #Tolerancia con las 7 versiones.
        resisten, fallan = 0, []
        for nombre, parametro, valor, tipo in VARIACIONES:
            filas = simular(interfaz, "agente_fino", tamano, variar(ajuste, parametro, valor, tipo), LINEAS, DESPEJES_TOLERANCIA)
            for fila in filas:
                fila["variante"] = nombre
            pd.DataFrame(filas).to_csv(ARCHIVO_TOL, mode="a", header=not ARCHIVO_TOL.exists(), index=False, sep=";", decimal=",")
            ok_v = all(cumple(f) for f in filas)
            if nombre != "base":
                resisten += int(ok_v)
                if not ok_v:
                    fallan.append(nombre)
            print(f"   {nombre}: cumple {ok_v}, zeta min de {peor_zeta(filas)}")
        print(f"Resiste {resisten} de las 6 variaciones" + (f", fallan {', '.join(fallan)}" if fallan else ""))
        resumen.append({"tamano": tamano, **ajuste, "cumple": ok, "zeta_min": peor_zeta(evaluacion), "variaciones": f"{resisten}/6",
                        "recomendado": ok and resisten >= 5, "robusto": ok and resisten == 6})
finally:
    interfaz.restaurar_base()

if resumen:
    print("\nResumen del barrido fino")
    print(pd.DataFrame(resumen).to_string(index=False))