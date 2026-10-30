"""
Nombre del Módulo: episodio.py
Descripción: Archivo donde podemos evidenciar como influye cada parametro, fija C_div y encuentra el mejor conjunto fijo
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import json
from episodio import ejecutar_episodio_fijo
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
N_INTENTOS_FIJO = 200   # intentos de Optuna por tamano en el enfoque fijo (rango ampliado)
C_DIV_INICIAL = cfg.C_DIV        # el C_div de la configuracion, antes de cualquier cambio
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

def mejor_fijo(interfaz, norm, carpeta, nombre="mejor_fijo", semilla=SEMILLA, incluir_base=True):
    " Funcion que busca con Optuna el conjunto fijo con mayor recompensa promedio a traves de Optuna."
    almacen = f"sqlite:///{(carpeta / f'optuna_{nombre}.db').as_posix()}"
    estudio = optuna.create_study(study_name=nombre, storage=almacen, load_if_exists=True,
                                  direction="maximize", sampler=optuna.samplers.TPESampler(seed=semilla))
    if incluir_base and len(estudio.trials) == 0:
        estudio.enqueue_trial(dict(cfg.PARAMETROS_BASE))     # primer intento: la linea base
    faltan = N_INTENTOS - len(estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE]))
    if faltan > 0:
        estudio.optimize(lambda intento: objetivo(intento, interfaz, norm), n_trials=faltan)
    estudio.trials_dataframe().to_csv(carpeta / f"optuna_{nombre}.csv", index=False, sep=";", decimal=",")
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

# ------------------------- Enfoque de ajuste fijo -------------------------

# Escenarios de cada intento: las 4 lineas de entrenamiento con despejes normales y de robustez
ESCENARIOS_OPTUNA_FIJO = [(linea, despeje) for linea in cfg.LINEAS_ENTRENAMIENTO
                          for despeje in (0.080, 0.090, 0.100, cfg.DESPEJE_ROBUSTEZ_FIJO)]

# Escenarios del ORACULO: las 6 lineas (incluidas las de prueba). Solo como referencia, no entra en la comparacion
ESCENARIOS_OPTUNA_ORACULO = [(linea, despeje) for linea in cfg.LINEAS_ENTRENAMIENTO + ["Line8", "Line1"]
                             for despeje in (0.080, 0.090, 0.100, cfg.DESPEJE_ROBUSTEZ_FIJO)]


def carpeta_busqueda(tamano, oraculo=False):
    """Carpeta de la busqueda: la del tamano (comparacion) o su subcarpeta optuna_oraculo."""
    carpeta = cfg.carpeta_tamano(tamano) / "optuna_oraculo" if oraculo else cfg.carpeta_tamano(tamano)
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta


def resumen_ajuste(filas):
    """Resume los episodios de un ajuste: recompensa promedio, zeta minimo (despejes normales),
    perdidas de sincronismo (150 ms), peor costo valido y verificacion."""
    R, zetas, perdidas_150, costos_validos = [], [], 0, []
    for r in filas:
        terminado = r["error"] != "" or r.get("divergio") or r.get("detalle", {}).get("terminado")
        R.append(-cfg.C_DIV if r["error"] else r["R"])
        if r["despeje"] > 0.100 + 1e-9:                       # robustez (150 ms)
            perdidas_150 += int(bool(terminado))
        elif not terminado and r["terminos"].get("zeta") is not None:
            zetas.append(r["terminos"]["zeta"])
        if not terminado:
            costos_validos.append(-r["R"])
    verificadas = [r["accion_verificada"] for r in filas if "accion_verificada" in r]
    return {"R_promedio": float(np.mean(R)),
            "zeta_min_normal": float(min(zetas)) if zetas else None,
            "perdidas_150": perdidas_150,
            "peor_costo_valido": float(max(costos_validos)) if costos_validos else None,
            "verificadas": all(verificadas) if verificadas else None}


def cumple_zeta(zeta_min):
    """Criterio de zeta estricto: cumple solo si zeta >= 8,00 % (sin redondear)."""
    return zeta_min is not None and zeta_min >= cfg.ZETA_MINIMA


def objetivo_fijo(intento, interfaz, tamano, referencias, oraculo=False):
    """Un intento de Optuna: el ajuste propuesto, fijo desde el inicio, en los 16 escenarios (24 en el oraculo)."""
    parametros = {p: intento.suggest_float(p, *cfg.RANGOS_ACCION[p]) for p in cfg.ORDEN_ACCION}
    escenarios = ESCENARIOS_OPTUNA_ORACULO if oraculo else ESCENARIOS_OPTUNA_FIJO
    filas = [ejecutar_episodio_fijo(interfaz, tamano, linea, despeje, parametros, referencias, verificar=True)
             for linea, despeje in escenarios]
    res = resumen_ajuste(filas)
    for nombre, valor in res.items():
        intento.set_user_attr(nombre, valor)
    if res["verificadas"] is False:
        raise RuntimeError(f"Accion NO aplicada en el intento {intento.number}: {parametros}")
    return res["R_promedio"]


def ajuste_fijo_optuna(interfaz, tamano, n_intentos=N_INTENTOS_FIJO, semilla=SEMILLA, max_nuevos=None, oraculo=False):
    """Busca con Optuna el mejor ajuste fijo para un tamano (el ajuste a mano como primer intento)."""
    carpeta = carpeta_busqueda(tamano, oraculo)
    referencias = cargar_normalizacion(tamano)["referencias_M"]
    cfg.C_DIV = C_DIV_INICIAL
    almacen = f"sqlite:///{(carpeta / 'optuna_fijo.db').as_posix()}"
    estudio = optuna.create_study(study_name="ajuste_fijo", storage=almacen, load_if_exists=True,
                                  direction="maximize", sampler=optuna.samplers.TPESampler(seed=semilla))
    completos = len(estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE]))
    # Semilla derivada: cada trozo continua con una secuencia aleatoria distinta (y reproducible)
    estudio.sampler = optuna.samplers.TPESampler(seed=semilla + completos)
    if len(estudio.trials) == 0:
        estudio.enqueue_trial(dict(cfg.PARAMETROS_BASE))
    faltan = n_intentos - completos
    if max_nuevos is not None:
        faltan = min(faltan, max_nuevos)
    if faltan > 0:
        estudio.optimize(lambda intento: objetivo_fijo(intento, interfaz, tamano, referencias, oraculo), n_trials=faltan)
    estudio.trials_dataframe().to_csv(carpeta / "optuna_fijo.csv", index=False, sep=";", decimal=",")
    return estudio


def guardar_ajuste_fijo(tamano, estudio, oraculo=False):
    """Guarda el mejor ajuste (ajuste_fijo_optuna.json) y el C_div del tamano (c_div_fijo.json)."""
    carpeta = carpeta_busqueda(tamano, oraculo)
    completos = estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE])
    mejor, base = estudio.best_trial, completos[0]
    cumplen = [i for i in completos if cumple_zeta(i.user_attrs["zeta_min_normal"])
               and i.user_attrs["perdidas_150"] == 0]
    mejor_que_cumple = max(cumplen, key=lambda i: i.value) if cumplen else None

    datos = {"tamano_mva": tamano, "parametros": mejor.params, "R_promedio": mejor.value,
             **{f"mejor_{k}": v for k, v in mejor.user_attrs.items()},
             "parametros_base": base.params, "R_promedio_base": base.value,
             **{f"base_{k}": v for k, v in base.user_attrs.items()},
             "mejor_que_cumple": ({"numero": mejor_que_cumple.number, "parametros": mejor_que_cumple.params,
                                   "R_promedio": mejor_que_cumple.value, **mejor_que_cumple.user_attrs}
                                  if mejor_que_cumple else None),
             "n_intentos": len(completos), "lambda_zeta": cfg.LAMBDA_ZETA,
             "version_recompensa": cfg.VERSION_RECOMPENSA}
    with open(carpeta / "ajuste_fijo_optuna.json", "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2)

    peor = max(i.user_attrs["peor_costo_valido"] or 0.0 for i in completos)
    c_div = C_DIV_INICIAL if C_DIV_INICIAL >= 1.5 * peor else round(2 * peor, 2)
    with open(carpeta / "c_div_fijo.json", "w", encoding="utf-8") as f:
        json.dump({"c_div": c_div, "peor_costo_valido": peor}, f, indent=2)
    return datos, c_div

def imprimir_resumen(tamano, datos, c_div):
    """El informe final de un tamano (el mismo de siempre)."""
    print(f"\n=== Ajuste fijo con Optuna, {tamano} MVA ===")
    print(f"Ajuste a mano: R = {datos['R_promedio_base']:.4f} | zeta min = {datos['base_zeta_min_normal']} | "
          f"perdidas a 150 ms = {datos['base_perdidas_150']}")
    print(f"Mejor ajuste:  {datos['parametros']}")
    print(f"               R = {datos['R_promedio']:.4f} | zeta min = {datos['mejor_zeta_min_normal']} | "
          f"perdidas a 150 ms = {datos['mejor_perdidas_150']}")
    print(f"Mejor que CUMPLE: {datos['mejor_que_cumple']}")
    print(f"C_div de este tamano: {c_div}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        # Modo trozo (lo usa el lanzador): python barrido.py <tamano> <intentos_nuevos> [oraculo]
        tamano, max_nuevos = int(sys.argv[1]), int(sys.argv[2])
        oraculo = len(sys.argv) >= 4 and sys.argv[3] == "oraculo"
        interfaz = InterfazPF()
        try:
            estudio = ajuste_fijo_optuna(interfaz, tamano, max_nuevos=max_nuevos, oraculo=oraculo)
            completos = len(estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE]))
            if completos >= N_INTENTOS_FIJO:          # el tamano termino: informe final
                datos, c_div = guardar_ajuste_fijo(tamano, estudio, oraculo)
                if oraculo:
                    print("\n*** ORACULO (6 lineas): referencia, no entra en la comparacion ***")
                imprimir_resumen(tamano, datos, c_div)
        finally:
            interfaz.restaurar_base()
    else:
        # Modo normal (como antes): todos los tamanos de la lista en un solo proceso
        TAMANOS = [150, 350, 450, 550, 650, 750, 950]
        interfaz = InterfazPF()
        try:
            for tamano in TAMANOS:
                if (cfg.carpeta_tamano(tamano) / "ajuste_fijo_optuna.json").exists():
                    print(f"\n{tamano} MVA: ya tiene su ajuste fijo, se salta")
                    continue
                estudio = ajuste_fijo_optuna(interfaz, tamano)
                datos, c_div = guardar_ajuste_fijo(tamano, estudio)
                imprimir_resumen(tamano, datos, c_div)
        finally:
            interfaz.restaurar_base()
            print("\nProyecto restaurado.")