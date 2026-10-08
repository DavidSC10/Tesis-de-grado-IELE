"""
Nombre del Módulo: episodio.py
Descripción: Archivo donde podemos evidenciar como influye cada parametro, fija C_div y encuentra el mejor conjunto fijo
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import numpy as np
import pandas as pd
import configuracion as cfg
import optuna
import json
import datetime
from episodio import ejecutar_episodio
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion

PUNTOS_SENSIBILIDAD = 7
N_INTENTOS = 60  
N_INTENTOS_LINEA = 30   
SEMILLA = 117   

def escenarios_barrido():
    "Funcion que contiene las 12 combinaciones (linea, despeje) del barrido."
    return [(linea, despeje) for linea in cfg.LINEAS_ENTRENAMIENTO for despeje in cfg.DESPEJES_BARRIDO]


def evaluar_conjunto(interfaz, accion, norm, etiqueta=None, escenarios=None):
    "Funcion que evalua una accion fija en los 12 escenarios. Devuelve una lista de filas (una por episodio)."
    filas = []
    for linea, despeje in (escenarios or escenarios_barrido()):
        r = ejecutar_episodio(interfaz, linea, despeje, accion, norm, verificar=True)
        fila = {**(etiqueta or {}), **accion, "linea": linea, "despeje": despeje,
                "R": r["R"], "error": r["error"], "divergio": r.get("divergio", False),
                "verificada": r.get("accion_verificada")}
        fila.update(r.get("detalle", {}))
        if "terminos" in r:
            for nombre in ("p_banda_f", "p_banda_v", "pico_rocof_gen", "pico_corriente", "v_700ms"):
                fila[nombre] = r["terminos"][nombre]
        filas.append(fila)
    return filas


def sensibilidad(interfaz, norm):
    "Funcion que varia cada parametro en su rango, con los demas en su valor base."
    filas = evaluar_conjunto(interfaz, dict(cfg.PARAMETROS_BASE), norm, {"variado": "base"})
    print("   base evaluada")
    for parametro in cfg.ORDEN_ACCION:
        minimo, maximo = cfg.RANGOS_ACCION[parametro]
        for valor in np.linspace(minimo, maximo, PUNTOS_SENSIBILIDAD):
            accion = {**cfg.PARAMETROS_BASE, parametro: round(float(valor), 4)}
            filas += evaluar_conjunto(interfaz, accion, norm, {"variado": parametro})
            print(f"   {parametro} = {valor:.3f} evaluado")
    return pd.DataFrame(filas)

def calcular_c_div(tabla, factor=2.0):
    "Funcion que calcula C_div, el cual es un factor por el peor costo de un episodio valido (no terminado)."
    validos = tabla[tabla["terminado"] == False]
    peor = validos.loc[validos["costo"].idxmax()]
    return round(factor * float(peor["costo"]), 2), peor

def objetivo(intento, interfaz, norm, escenarios=None):
    "Funcion que calcula la recompensa promedio de una accion fija en los 12 escenarios (Optuna la maximiza)."
    accion = {p: intento.suggest_float(p, *cfg.RANGOS_ACCION[p]) for p in cfg.ORDEN_ACCION}
    filas = evaluar_conjunto(interfaz, accion, norm, escenarios=escenarios)
    recompensas = [f["R"] for f in filas]
    intento.set_user_attr("terminados", int(sum(bool(f.get("terminado")) for f in filas)))
    intento.set_user_attr("verificadas", all(f["verificada"] for f in filas if not f.get("terminado")))
    intento.set_user_attr("peor_costo_valido",
                          max((f["costo"] for f in filas if "costo" in f), default=float("nan")))
    return float(np.mean(recompensas))

def mejor_fijo(interfaz, norm, carpeta):
    " Funcion que busca con Optuna el conjunto fijo con mayor recompensa promedio."
    almacen = f"sqlite:///{(carpeta / 'optuna_mejor_fijo.db').as_posix()}"
    estudio = optuna.create_study(study_name="mejor_fijo", storage=almacen, load_if_exists=True,
                                  direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEMILLA))
    if len(estudio.trials) == 0:
        estudio.enqueue_trial(dict(cfg.PARAMETROS_BASE))     # primer intento: la linea base
    faltan = N_INTENTOS - len(estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE]))
    if faltan > 0:
        estudio.optimize(lambda intento: objetivo(intento, interfaz, norm), n_trials=faltan)
    estudio.trials_dataframe().to_csv(carpeta / "optuna_mejor_fijo.csv", index=False, sep=";", decimal=",")
    return estudio

def potencial_adaptacion(interfaz, norm, carpeta, mejor_global):
    "Para cada linea de entrenamiento, busca el mejor conjunto fijo SOLO para esa linea."
    almacen = f"sqlite:///{(carpeta / 'optuna_por_linea.db').as_posix()}"
    completo = [optuna.trial.TrialState.COMPLETE]
    filas = []
    for linea in cfg.LINEAS_ENTRENAMIENTO:
        escenarios = [(linea, despeje) for despeje in cfg.DESPEJES_BARRIDO]
        estudio = optuna.create_study(study_name=f"linea_{linea}", storage=almacen, load_if_exists=True,
                                      direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEMILLA))
        if len(estudio.trials) == 0:
            estudio.enqueue_trial(dict(cfg.PARAMETROS_BASE))   # intento 0: linea base
            estudio.enqueue_trial(dict(mejor_global))          # intento 1: mejor conjunto global
        faltan = N_INTENTOS_LINEA - len(estudio.get_trials(states=completo))
        if faltan > 0:
            estudio.optimize(lambda intento: objetivo(intento, interfaz, norm, escenarios), n_trials=faltan)

        mejor = estudio.best_trial
        filas.append({"linea": linea, "R_base": estudio.trials[0].value, "R_fijo": estudio.trials[1].value,
                      "R_linea": mejor.value, **{f"{p}_linea": v for p, v in mejor.params.items()}})
        print(f"   {linea} listo")
    return pd.DataFrame(filas)

def guardar_mejor_fijo(tamano):
    "Funcion que lee el estudio de Optuna del tamano indicado y guarda el mejor conjunto en mejor_fijo.json."
    carpeta = cfg.carpeta_tamano(tamano)
    almacen = f"sqlite:///{(carpeta / 'optuna_mejor_fijo.db').as_posix()}"
    estudio = optuna.load_study(study_name="mejor_fijo", storage=almacen)
    mejor = estudio.best_trial
    datos = {"tamano_mva": tamano,"parametros": mejor.params,"R_promedio": mejor.value,"R_promedio_base": estudio.trials[0].value,
        "intento": mejor.number,"n_intentos": len(estudio.trials),"lineas": cfg.LINEAS_ENTRENAMIENTO, "despejes": cfg.DESPEJES_BARRIDO,
        "semilla": SEMILLA, "fecha": datetime.datetime.now().isoformat(timespec="seconds"),}
    with open(carpeta / "mejor_fijo.json", "w", encoding="utf-8") as archivo:
        json.dump(datos, archivo, indent=2, ensure_ascii=False)
    return datos

def cargar_mejor_fijo(tamano):
    " Funcion que lee mejor_fijo.json del tamano indicado (para la evaluacion)."
    with open(cfg.carpeta_tamano(tamano) / "mejor_fijo.json", encoding="utf-8") as archivo:
        return json.load(archivo)


# Nuevo mejor conjunto fijo con la recompensa actual, y revision de C_div (usa PowerFactory, ~30 min)
if __name__ == "__main__":
    norm = cargar_normalizacion(cfg.TAMANO_REFERENCIA)
    carpeta = cfg.carpeta_tamano(cfg.TAMANO_REFERENCIA)
    interfaz = InterfazPF()
    try:
        estudio = mejor_fijo(interfaz, norm, carpeta)
        base, mejor = estudio.trials[0], estudio.best_trial
        print(f"\nLinea base:     {base.params} -> R promedio = {base.value:.4f}")
        print(f"Mejor conjunto: {mejor.params} -> R promedio = {mejor.value:.4f}")
        print(f"Mejora frente a la base: {100 * (mejor.value - base.value) / abs(base.value):+.1f} %")

        tabla = estudio.trials_dataframe()
        peor = tabla["user_attrs_peor_costo_valido"].max()
        print(f"\nIntentos: {len(tabla)} | con terminaciones: {int((tabla['user_attrs_terminados'] > 0).sum())} | "
              f"acciones verificadas: {bool(tabla['user_attrs_verificadas'].all())}")
        print(f"Peor costo valido: {peor:.4f} | C_div actual = {cfg.C_DIV} | "
              f"2 x peor = {2 * peor:.2f} -> {'C_div SUFICIENTE' if cfg.C_DIV >= 1.5 * peor else 'HAY QUE SUBIR C_div'}")
        print("\nLos 5 mejores intentos:")
        print(tabla.sort_values("value", ascending=False).head(5)[
            ["number", "params_Ta", "params_Dp", "params_wc", "value"]].to_string(index=False))

        datos = guardar_mejor_fijo(cfg.TAMANO_REFERENCIA)
        print("\nGuardado mejor_fijo.json:", datos["parametros"])
    finally:
        interfaz.restaurar_base()
        print("Proyecto restaurado.")