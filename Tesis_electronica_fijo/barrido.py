"""
Nombre del Módulo: barrido.py
Descripción: Archivo donde se busca con Optuna el mejor ajuste fijo de la VSM para cada tamano del BESS, con las 4 lineas de
    entrenamiento (o con las 6 lineas en el caso del oraculo). Se corre por trozos con el lanzador.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import json
import numpy as np
import optuna
import configuracion as cfg
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo

N_INTENTOS_FIJO = 200 # Intentos de Optuna por tamano
C_DIV_INICIAL = cfg.C_DIV # El C_div de la configuracion, antes de cualquier cambio
SEMILLA = 117

#Escenarios de cada intento: las 4 lineas de entrenamiento con los despejes normales y el de robustez.
ESCENARIOS_OPTUNA_FIJO = [(linea, despeje) for linea in cfg.LINEAS_ENTRENAMIENTO for despeje in (0.08, 0.09, 0.1, cfg.DESPEJE_ROBUSTEZ_FIJO)]
#Escenarios del oraculo con las 6 lineas, solo como referencia.
ESCENARIOS_OPTUNA_ORACULO = [(linea, despeje) for linea in cfg.LINEAS_ENTRENAMIENTO + cfg.LINEAS_PRUEBA
                             for despeje in (0.08, 0.09, 0.1, cfg.DESPEJE_ROBUSTEZ_FIJO)]

def carpeta_busqueda(tamano, oraculo=False):
    "Funcion que devuelve la carpeta de la busqueda: la del tamano o su subcarpeta optuna_oraculo"
    carpeta = cfg.carpeta_tamano(tamano) / "optuna_oraculo" if oraculo else cfg.carpeta_tamano(tamano)
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta

def resumen_ajuste(filas):
    "Funcion que resume las fallas de un ajuste: la recompensa promedio, el zeta minimo, las perdidas con 150 ms y la verificacion"
    R, zetas, perdidas_150, costos_validos = [], [], 0, []
    for r in filas:
        terminado = r["error"] != "" or r.get("divergio") or r.get("detalle", {}).get("terminado")
        R.append(-cfg.C_DIV if r["error"] else r["R"])
        if r["despeje"] > 0.1 + 1e-9: # Robustez
            perdidas_150 += int(bool(terminado))
        elif not terminado and r["terminos"].get("zeta") is not None:
            zetas.append(r["terminos"]["zeta"])
        if not terminado:
            costos_validos.append(-r["R"])
    verificadas = [r["accion_verificada"] for r in filas if "accion_verificada" in r]
    return {"R_promedio": float(np.mean(R)), "zeta_min_normal": float(min(zetas)) if zetas else None, "perdidas_150": perdidas_150,
            "peor_costo_valido": float(max(costos_validos)) if costos_validos else None,
            "verificadas": all(verificadas) if verificadas else None}

def cumple_zeta(zeta_min):
    "Funcion que revisa el criterio del zeta, que cumple solo si es mayor o igual al 8 % sin redondear"
    return zeta_min is not None and zeta_min >= cfg.ZETA_MINIMA

def objetivo_fijo(intento, interfaz, tamano, referencias, oraculo=False):
    "Funcion que evalua un intento de Optuna, con el ajuste fijo desde el inicio en los 16 escenarios (24 en el oraculo)"
    parametros = {p: intento.suggest_float(p, *cfg.RANGOS_ACCION[p]) for p in cfg.ORDEN_ACCION}
    escenarios = ESCENARIOS_OPTUNA_ORACULO if oraculo else ESCENARIOS_OPTUNA_FIJO
    filas = [ejecutar_episodio_fijo(interfaz, tamano, linea, despeje, parametros, referencias, verificar=True) for linea, despeje in escenarios]
    res = resumen_ajuste(filas)
    for nombre, valor in res.items():
        intento.set_user_attr(nombre, valor)
    if res["verificadas"] is False:
        raise RuntimeError(f"Accion no aplicada en el intento {intento.number}: {parametros}")
    return res["R_promedio"]

def ajuste_fijo_optuna(interfaz, tamano, n_intentos=N_INTENTOS_FIJO, semilla=SEMILLA, max_nuevos=None, oraculo=False):
    "Funcion que busca con Optuna el mejor ajuste fijo para un tamano, con el ajuste a mano como primer intento"
    carpeta = carpeta_busqueda(tamano, oraculo)
    referencias = cargar_normalizacion(tamano)["referencias_M"]
    cfg.C_DIV = C_DIV_INICIAL
    almacen = f"sqlite:///{(carpeta / 'optuna_fijo.db').as_posix()}"
    estudio = optuna.create_study(study_name="ajuste_fijo", storage=almacen, load_if_exists=True, direction="maximize",
                                  sampler=optuna.samplers.TPESampler(seed=semilla))
    completos = len(estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE]))
    estudio.sampler = optuna.samplers.TPESampler(seed=semilla + completos) # Cada trozo sigue con otra secuencia aleatoria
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
    "Funcion que guarda el mejor ajuste en ajuste_fijo_optuna.json y el C_div del tamano en c_div_fijo.json"
    carpeta = carpeta_busqueda(tamano, oraculo)
    completos = estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE])
    mejor, base = estudio.best_trial, completos[0]
    cumplen = [i for i in completos if cumple_zeta(i.user_attrs["zeta_min_normal"]) and i.user_attrs["perdidas_150"] == 0]
    mejor_que_cumple = max(cumplen, key=lambda i: i.value) if cumplen else None

    datos = {"tamano_mva": tamano, "parametros": mejor.params, "R_promedio": mejor.value,
             **{f"mejor_{k}": v for k, v in mejor.user_attrs.items()},
             "parametros_base": base.params, "R_promedio_base": base.value, **{f"base_{k}": v for k, v in base.user_attrs.items()},
             "mejor_que_cumple": ({"numero": mejor_que_cumple.number, "parametros": mejor_que_cumple.params,
                                   "R_promedio": mejor_que_cumple.value, **mejor_que_cumple.user_attrs} if mejor_que_cumple else None),
             "n_intentos": len(completos), "lambda_zeta": cfg.LAMBDA_ZETA, "version_recompensa": cfg.VERSION_RECOMPENSA}
    with open(carpeta / "ajuste_fijo_optuna.json", "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2)

    peor = max(i.user_attrs["peor_costo_valido"] or 0 for i in completos)
    c_div = C_DIV_INICIAL if C_DIV_INICIAL >= 1.5*peor else round(2*peor, 2)
    with open(carpeta / "c_div_fijo.json", "w", encoding="utf-8") as f:
        json.dump({"c_div": c_div, "peor_costo_valido": peor}, f, indent=2)
    return datos, c_div

def imprimir_resumen(tamano, datos, c_div):
    "Funcion que muestra el resultado de la busqueda de un tamano"
    print(f"\nAjuste fijo con Optuna para {tamano} MVA")
    print(f"Ajuste a mano con R = {datos['R_promedio_base']:.4f}, zeta min {datos['base_zeta_min_normal']} "
          f"y {datos['base_perdidas_150']} perdidas con 150 ms")
    print(f"Mejor ajuste {datos['parametros']}")
    print(f"con R = {datos['R_promedio']:.4f}, zeta min {datos['mejor_zeta_min_normal']} y {datos['mejor_perdidas_150']} perdidas con 150 ms")
    print(f"Mejor que cumple: {datos['mejor_que_cumple']}")
    print(f"C_div de este tamano: {c_div}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        #Modo trozo que usa el lanzador: barrido.py tamano intentos_nuevos [oraculo]
        tamano, max_nuevos = int(sys.argv[1]), int(sys.argv[2])
        oraculo = len(sys.argv) >= 4 and sys.argv[3] == "oraculo"
        interfaz = InterfazPF()
        try:
            estudio = ajuste_fijo_optuna(interfaz, tamano, max_nuevos=max_nuevos, oraculo=oraculo)
            completos = len(estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE]))
            if completos >= N_INTENTOS_FIJO: # El tamano termino
                datos, c_div = guardar_ajuste_fijo(tamano, estudio, oraculo)
                if oraculo:
                    print("\nBusqueda del oraculo con las 6 lineas, solo como referencia")
                imprimir_resumen(tamano, datos, c_div)
        finally:
            interfaz.restaurar_base()
    else:
        #Modo normal con todos los tamanos de la lista en un solo proceso.
        TAMANOS = [150, 350, 450, 550, 650, 750, 950]
        interfaz = InterfazPF()
        try:
            for tamano in TAMANOS:
                if (cfg.carpeta_tamano(tamano) / "ajuste_fijo_optuna.json").exists():
                    print(f"{tamano} MVA ya tiene su ajuste fijo")
                    continue
                estudio = ajuste_fijo_optuna(interfaz, tamano)
                datos, c_div = guardar_ajuste_fijo(tamano, estudio)
                imprimir_resumen(tamano, datos, c_div)
        finally:
            interfaz.restaurar_base()