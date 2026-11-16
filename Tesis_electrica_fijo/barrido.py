"""
Nombre del Módulo: barrido.py
Descripción: Archivo donde se busca con Optuna el mejor ajuste fijo de la VSM y del control de planta, con las 12 fallas del
    conjunto de seleccion. Se corre por trozos con el lanzador para que la memoria de PowerFactory se libere.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import json
import optuna
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF
from episodio import simular_falla
from normalizacion import ARCHIVO_NORMALIZACION

N_INTENTOS = 2050 # El mismo presupuesto del agente en sus 500 episodios con los examenes, fijado antes de ver su resultado
SEMILLA = 80 # Sorteada al azar entre 1 y 100
CARPETA_OPTUNA = cfg.CARPETA_RESULTADOS / "optuna"
ARCHIVO_AJUSTE = CARPETA_OPTUNA / "ajuste_optuna.json"

def cargar_referencias():
    "Funcion que lee los valores M de la normalizacion"
    with open(ARCHIVO_NORMALIZACION, encoding="utf-8") as archivo:
        return json.load(archivo)["referencias_M"]

def resumen_ajuste(resultados, referencias):
    "Funcion que resume las fallas de un ajuste: la J, el zeta minimo, los incumplimientos, el peor costo y la verificacion"
    completas = [r for r in resultados if not (r["error"] or r["divergio"] or r["metricas"]["terminado"])]
    zetas = [r["metricas"]["zeta"] for r in completas if r["metricas"]["zeta"] is not None]
    costos = [sn.costo_falla(r, referencias)[0] for r in completas]
    verificadas = [r["verificada"] for r in resultados if "verificada" in r]
    return {"J": sn.costo_paso(resultados, referencias), "zeta_min": min(zetas) if zetas else None,
            "fallas_zeta_bajo": sum(z < cfg.ZETA_MINIMA for z in zetas), "terminadas": len(resultados) - len(completas),
            "cumple_todo": len(completas) == len(resultados) and all(r["metricas"]["cumple_todo"] for r in completas),
            "peor_costo_completo": max(costos) if costos else None, "verificadas": all(verificadas) if verificadas else None}

def objetivo(intento, interfaz, referencias):
    "Funcion que evalua un intento de Optuna en las 12 fallas del conjunto de seleccion"
    parametros = {p: intento.suggest_float(p, *cfg.RANGOS_ACCION[p]) for p in cfg.ORDEN_ACCION}
    resultados = [simular_falla(interfaz, linea, despeje, parametros, verificar=True) for linea, despeje in cfg.ESCENARIOS_SELECCION]
    res = resumen_ajuste(resultados, referencias)
    for nombre, valor in res.items():
        intento.set_user_attr(nombre, valor)
    if res["verificadas"] is False:
        raise RuntimeError(f"Los parametros no se aplicaron en el intento {intento.number}: {parametros}")
    return res["J"]

def buscar_ajuste(interfaz, max_nuevos=None):
    "Funcion que busca con Optuna el mejor ajuste fijo, con la linea base como primer intento"
    CARPETA_OPTUNA.mkdir(parents=True, exist_ok=True)
    referencias = cargar_referencias()
    almacen = f"sqlite:///{(CARPETA_OPTUNA / 'optuna.db').as_posix()}"
    estudio = optuna.create_study(study_name="ajuste_fijo", storage=almacen, load_if_exists=True, direction="minimize",
                                  sampler=optuna.samplers.TPESampler(seed=SEMILLA))
    completos = len(estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE]))
    estudio.sampler = optuna.samplers.TPESampler(seed=SEMILLA + completos) # Cada trozo sigue con otra secuencia aleatoria
    if len(estudio.trials) == 0:
        estudio.enqueue_trial({**cfg.BASE_VSM, **cfg.BASE_PLANTA})
    faltan = N_INTENTOS - completos
    if max_nuevos is not None:
        faltan = min(faltan, max_nuevos)
    if faltan > 0:
        estudio.optimize(lambda intento: objetivo(intento, interfaz, referencias), n_trials=faltan)
    estudio.trials_dataframe().to_csv(CARPETA_OPTUNA / "intentos.csv", index=False, sep=";", decimal=",")
    return estudio

def guardar_ajuste(estudio):
    "Funcion que guarda el mejor ajuste, el de la linea base y el mejor que cumple todo en ajuste_optuna.json"
    completos = estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE])
    mejor, base = estudio.best_trial, completos[0]
    cumplen = [i for i in completos if i.user_attrs["cumple_todo"]]
    mejor_que_cumple = min(cumplen, key=lambda i: i.value) if cumplen else None

    def datos_intento(i):
        return {"numero": i.number, "parametros": i.params, "J": i.value, **i.user_attrs}

    datos = {"mejor": datos_intento(mejor), "linea_base": datos_intento(base),
             "mejor_que_cumple": datos_intento(mejor_que_cumple) if mejor_que_cumple else None,
             "n_intentos": len(completos), "semilla": SEMILLA, "c_div": cfg.C_DIV}
    with open(ARCHIVO_AJUSTE, "w", encoding="utf-8") as archivo:
        json.dump(datos, archivo, indent=2)
    return datos, completos

def imprimir_resumen(datos, completos):
    "Funcion que muestra el resultado de la busqueda"
    def frase(d):
        zeta = "sin zeta" if d["zeta_min"] is None else f"zeta minimo de {100*d['zeta_min']:.2f} %"
        return (f"J de {d['J']:.3f}, {zeta}, {d['fallas_zeta_bajo']} fallas con zeta bajo el {100*cfg.ZETA_MINIMA:.0f} % y "
                f"{d['terminadas']} que terminan antes")
    print(f"\nLa linea base tiene {frase(datos['linea_base'])}")
    print(f"El mejor ajuste fue el intento {datos['mejor']['numero']}, con {datos['mejor']['parametros']}")
    print(f"y tiene {frase(datos['mejor'])}")
    if datos["mejor_que_cumple"]:
        print(f"El mejor que cumple todo fue el intento {datos['mejor_que_cumple']['numero']}, con J de {datos['mejor_que_cumple']['J']:.3f}")
    else:
        print("Ningun intento cumplio todos los criterios en las 12 fallas")
    peor = max(i.user_attrs["peor_costo_completo"] or 0 for i in completos)
    if peor > cfg.C_DIV/2:
        print(f"Ojo, el peor costo de una simulacion completa fue {peor:.2f}, mas de la mitad de C_DIV, hay que revisar C_DIV")

if __name__ == "__main__":
    import sys
    max_nuevos = int(sys.argv[1]) if len(sys.argv) >= 2 else None # Con un numero corre solo ese trozo, como lo hace el lanzador
    interfaz = InterfazPF()
    try:
        estudio = buscar_ajuste(interfaz, max_nuevos)
        if len(estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE])) >= N_INTENTOS:
            imprimir_resumen(*guardar_ajuste(estudio))
    finally:
        interfaz.restaurar_base()