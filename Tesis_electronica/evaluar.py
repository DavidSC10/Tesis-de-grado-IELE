"""
Nombre del Módulo: evaluar.py
Descripción: Archivo donde podremos evaluar los diferentes metodos utilizados para optimizar la BESS (Sin BESS, a mano, mejor
    fijo, y el agente de cada semilla)
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""

import json
import numpy as np
import pandas as pd
from stable_baselines3 import SAC
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from barrido import cargar_mejor_fijo
from entrenar import carpeta_semilla
from entorno import EntornoBESS
from episodio import iniciar_episodio, terminar_episodio


def escenarios_evaluacion():
    "Funcion que carga una lista de la evaluaciones a tratar."
    escenarios = [("prueba", l, d) for l in cfg.LINEAS_PRUEBA for d in cfg.DESPEJES_PRUEBA]
    escenarios += [("robustez", l, d) for l in cfg.LINEAS_ENTRENAMIENTO + cfg.LINEAS_PRUEBA
                   for d in cfg.DESPEJES_ROBUSTEZ]
    escenarios += [("referencia", l, d) for l in cfg.LINEAS_ENTRENAMIENTO for d in cfg.DESPEJES_VALIDACION]
    return escenarios


def cargar_agentes(tamano, semillas = None):
    " Funcion que carga la mejor version del agente de cada semilla (segun su resumen.json)."
    agentes = {}
    for semilla in (semillas or cfg.SEMILLAS):
        carpeta = carpeta_semilla(tamano, semilla)
        with open(carpeta / "resumen.json", encoding="utf-8") as archivo:
            resumen = json.load(archivo)
        agentes[f"agente_s{semilla}"] = SAC.load(carpeta / resumen["agente_elegido"], device="cpu")
    return agentes


def episodio_sin_bess(interfaz, linea, despeje):
    "Funcion que simula un episodio con el BESS desconectado. Solo metricas fisicas."
    interfaz.limpiar()
    interfaz.conectar_bess(False)
    try:
        interfaz.preparar_escenario(linea, despeje)
        if not (interfaz.iniciar() and interfaz.simular_hasta(cfg.T_FIN)):
            return {"error": "simulacion"}, None
        t, datos = interfaz.leer_resultados(interfaz.senales_episodio())
    finally:
        interfaz.conectar_bess(True)
    det = sn.detectar_falla(t, datos["v_barra"])
    if not det["valida"]:
        return {"error": "deteccion"}, None
    t_d = det["t_despeje"] + cfg.RETARDO_DECISION
    metricas = sn.metricas_fisicas(t, datos, det["t_despeje"], t_d, con_bess=False)
    return {**metricas, "R": None, "t_d": t_d, "error": ""}, (t, datos)


def episodio_con_bess(interfaz, linea, despeje, norm, decidir):
    "Funcion que simula un episodio con el BESS. 'decidir' recibe el estado y devuelve la accion (o None = a mano)."
    estado, contexto = iniciar_episodio(interfaz, linea, despeje, norm["escalas_estado"])
    if estado is None:
        return {"error": contexto["error"]}, None
    accion = decidir(estado)
    r = terminar_episodio(interfaz, contexto, accion, norm["referencias_M"],
                          guardar_senales=True, verificar=accion is not None)
    if r["divergio"]:
        return {"R": r["R"], "terminado": True, "causa": "divergencia", "error": ""}, None
    t, datos = r["senales"]
    metricas = sn.metricas_fisicas(t, datos, contexto["deteccion"]["t_despeje"], contexto["t_d"])
    fila = {**metricas, **r["detalle"], "R": r["R"], "t_d": contexto["t_d"],
            **(accion or cfg.PARAMETROS_BASE), "verificada": r.get("accion_verificada"),
            "estado_recortado": bool(np.any(np.abs(estado) >= cfg.RECORTE_ESTADO - 1e-6)), "error": ""}
    return fila, (t, datos)


def evaluar(interfaz, norm, tamano, escenarios=None, semillas = None):
    "Funcion que recorre los escenarios con todos los metodos. Devuelve la tabla de metricas."
    escenarios = escenarios or escenarios_evaluacion()
    interfaz.fijar_tamano(tamano)       
    carpeta = cfg.carpeta_tamano(tamano) / "evaluacion"
    (carpeta / "senales").mkdir(parents=True, exist_ok=True)

    mejor = cargar_mejor_fijo(tamano)["parametros"]
    metodos = {"a_mano": lambda estado: None,
               "mejor_fijo": lambda estado: dict(mejor)}
    for nombre, modelo in cargar_agentes(tamano, semillas).items():
        metodos[nombre] = lambda estado, m=modelo: EntornoBESS.accion_fisica(m.predict(estado, deterministic=True)[0])

    filas = []
    for n, (grupo, linea, despeje) in enumerate(escenarios, start=1):
        resultados = [("sin_bess", *episodio_sin_bess(interfaz, linea, despeje))]
        for nombre, decidir in metodos.items():
            resultados.append((nombre, *episodio_con_bess(interfaz, linea, despeje, norm, decidir)))
        for metodo, fila, senales in resultados:
            filas.append({"grupo": grupo, "linea": linea, "despeje": despeje, "metodo": metodo, **fila})
            if senales is not None:
                t, datos = senales
                np.savez_compressed(carpeta / "senales" / f"{metodo}_{linea}_{round(despeje * 1000)}ms.npz",
                                    t=t, **datos)
        pd.DataFrame(filas).to_csv(carpeta / "metricas.csv", index=False, sep=";", decimal=",")
        print(f"   [{n:2d}/{len(escenarios)}] {grupo:10s} {linea:6s} {despeje * 1000:4.0f} ms listo")
    return pd.DataFrame(filas)


def resumen(tabla):
    "Funcion que devuelve los promedios por grupo de escenarios y metodo."
    return tabla.groupby(["grupo", "metodo"]).agg(
        R=("R", "mean"), zeta=("zeta", "mean"), zeta_min=("zeta", "min"),
        cumple_todo=("cumple_todo", "mean"), rocof_max=("pico_rocof_gen", "max"),
        v_700_min=("v_700ms", "min"), fuera_banda_s=("tiempo_fuera_banda_f", "mean"),
        perdidas_sincronismo=("sincronismo", lambda s: int((~s.astype(bool)).sum())))


# Evaluacion. Con PRUEBA = True: solo 2 escenarios, para comprobar que todo funciona.
if __name__ == "__main__":
    PRUEBA = False

    interfaz = InterfazPF()
    try:
        norm = cargar_normalizacion(cfg.TAMANO_REFERENCIA)
        escenarios = [("prueba", "Line8", 0.100), ("robustez", "Line13", 0.150)] if PRUEBA else None
        tabla = evaluar(interfaz, norm, cfg.TAMANO_REFERENCIA, escenarios)
        pd.set_option("display.width", 200)
        print("\n" + resumen(tabla).round(4).to_string())
    finally:
        interfaz.restaurar_base()
        print("Proyecto restaurado. BESS conectado:", interfaz.bess_conectado())