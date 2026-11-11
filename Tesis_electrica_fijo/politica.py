"""
Nombre del Módulo: politica.py
Descripción: Archivo de la prueba de la politica, donde la lista de contingencias crece a las 6 lineas y se compara el agente
    ya entrenado, que re-ajusta en 10 pasos sin volver a entrenar, contra Optuna buscando desde cero. Se corre por modos:
    agente, lanzar (Optuna por trozos), validar y resumen.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import sys
import math
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
from stable_baselines3 import SAC
import configuracion as cfg
from episodio import simular_falla
from barrido import cargar_referencias, resumen_ajuste, SEMILLA
from evaluar import ajustes_por_metodo, fila_falla, tolerancia, creg
from entrenar import examen, carpeta_semilla

CARPETA_POLITICA = cfg.CARPETA_RESULTADOS / "politica"
CARPETA_OPTUNA_POLITICA = CARPETA_POLITICA / "optuna"
ARCHIVO_REFERENCIA = CARPETA_POLITICA / "referencia.csv" # El ajuste elegido sin re-ajustar, en las 18 fallas nuevas
ARCHIVO_REAJUSTE = CARPETA_POLITICA / "agente.json" # El ajuste que encontro el agente al re-ajustar
ARCHIVO_OPTUNA = CARPETA_OPTUNA_POLITICA / "ajuste_optuna.json"
INTENTOS_POR_TROZO = 40

def agente(interfaz, referencias):
    "Funcion que evalua el ajuste elegido sin re-ajustar y despues lo re-ajusta con el agente, en las 18 fallas nuevas"
    CARPETA_POLITICA.mkdir(parents=True, exist_ok=True)
    if not ARCHIVO_REFERENCIA.exists():
        elegido = ajustes_por_metodo()["agente"]
        filas = [fila_falla(simular_falla(interfaz, linea, despeje, elegido), referencias) for linea, despeje in cfg.ESCENARIOS_POLITICA]
        pd.DataFrame(filas).to_csv(ARCHIVO_REFERENCIA, index=False, sep=";", decimal=",")
        print("Termino la referencia del ajuste elegido sin re-ajustar")
    if ARCHIVO_REAJUSTE.exists():
        print("El re-ajuste del agente ya estaba hecho")
        return

    #El agente del bloque elegido, sin volver a entrenar, hace el mismo examen pero con las 18 fallas.
    carpeta = carpeta_semilla(cfg.SEMILLA_AGENTE)
    with open(carpeta / "resumen.json", encoding="utf-8") as f:
        nombre = json.load(f)["agente_elegido"]
    modelo = SAC.load(carpeta / nombre, device="cpu")
    nota, mejor, tabla = examen(modelo, interfaz, mostrar=False, escenarios=cfg.ESCENARIOS_POLITICA)
    tabla.to_csv(CARPETA_POLITICA / "agente.csv", index=False, sep=";", decimal=",")
    with open(ARCHIVO_REAJUSTE, "w", encoding="utf-8") as f:
        json.dump({"agente": nombre, "paso": int(mejor["paso"]), "J": nota, "parametros": {p: float(mejor[p]) for p in cfg.ORDEN_ACCION}}, f, indent=2)
    print(f"El agente re-ajusto con J de {nota:.3f} en el paso {int(mejor['paso'])}")

def objetivo(intento, interfaz, referencias):
    "Funcion que evalua un intento de Optuna en las 18 fallas nuevas"
    parametros = {p: intento.suggest_float(p, *cfg.RANGOS_ACCION[p]) for p in cfg.ORDEN_ACCION}
    resultados = [simular_falla(interfaz, linea, despeje, parametros, verificar=True) for linea, despeje in cfg.ESCENARIOS_POLITICA]
    res = resumen_ajuste(resultados, referencias)
    for nombre, valor in res.items():
        intento.set_user_attr(nombre, valor)
    if res["verificadas"] is False:
        raise RuntimeError(f"Los parametros no se aplicaron en el intento {intento.number}: {parametros}")
    return res["J"]

def optuna_trozo(interfaz, referencias, max_nuevos):
    "Funcion que corre un trozo de la busqueda de Optuna desde cero, con la linea base como primer intento"
    CARPETA_OPTUNA_POLITICA.mkdir(parents=True, exist_ok=True)
    almacen = f"sqlite:///{(CARPETA_OPTUNA_POLITICA / 'optuna.db').as_posix()}"
    estudio = optuna.create_study(study_name="politica", storage=almacen, load_if_exists=True, direction="minimize",
                                  sampler=optuna.samplers.TPESampler(seed=SEMILLA))
    completos = len(estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE]))
    estudio.sampler = optuna.samplers.TPESampler(seed=SEMILLA + completos) # Igual que en barrido, cada trozo con otra secuencia
    if len(estudio.trials) == 0:
        estudio.enqueue_trial({**cfg.BASE_VSM, **cfg.BASE_PLANTA})
    faltan = min(cfg.INTENTOS_POLITICA - completos, max_nuevos)
    if faltan > 0:
        estudio.optimize(lambda intento: objetivo(intento, interfaz, referencias), n_trials=faltan)
    estudio.trials_dataframe().to_csv(CARPETA_OPTUNA_POLITICA / "intentos.csv", index=False, sep=";", decimal=",")
    if len(estudio.get_trials(states=[optuna.trial.TrialState.COMPLETE])) >= cfg.INTENTOS_POLITICA:
        mejor = estudio.best_trial
        with open(ARCHIVO_OPTUNA, "w", encoding="utf-8") as f:
            json.dump({"numero": mejor.number, "J": mejor.value, "parametros": mejor.params, **mejor.user_attrs}, f, indent=2)
        print(f"Optuna termino, el mejor fue el intento {mejor.number} con J de {mejor.value:.3f}")

def lanzar():
    "Funcion que corre los trozos de Optuna, cada uno en un proceso nuevo para que PowerFactory libere la memoria"
    for _ in range(math.ceil(cfg.INTENTOS_POLITICA/INTENTOS_POR_TROZO) + 3): # Limite de seguridad
        if ARCHIVO_OPTUNA.exists():
            print("\nLa busqueda de Optuna termino")
            return
        proceso = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "optuna"], cwd=cfg.CARPETA_TESIS)
        if proceso.returncode != 0:
            sys.exit(f"\nEl trozo termino con el codigo {proceso.returncode}, lo hecho queda guardado y se puede relanzar")
    sys.exit("\nLa busqueda no termino despues del limite de trozos")

def validacion(interfaz, ajuste, referencias):
    "Funcion que simula un ajuste en las 18 fallas de validacion, 12 con despejes normales y 6 con 150 ms"
    return pd.DataFrame([fila_falla(simular_falla(interfaz, linea, despeje, ajuste), referencias)
                         for linea, despeje in cfg.ESCENARIOS_VALIDACION_POLITICA])

def ajustes_politica():
    "Funcion que devuelve los cuatro ajustes de la prueba de la politica"
    with open(ARCHIVO_REAJUSTE, encoding="utf-8") as f:
        reajustado = json.load(f)["parametros"]
    with open(ARCHIVO_OPTUNA, encoding="utf-8") as f:
        de_optuna = json.load(f)["parametros"]
    v1 = ajustes_por_metodo()
    return {"reajustado": reajustado, "optuna": de_optuna, "elegido_sin_reajustar": v1["agente"], "linea_base": v1["linea_base"]}

def validar(interfaz, referencias):
    "Funcion que valida los cuatro ajustes, y hace la tolerancia y la CREG de los dos ajustes nuevos"
    for metodo, ajuste in ajustes_politica().items():
        pruebas = [("validacion", validacion)]
        if metodo in ("reajustado", "optuna"): # Los otros dos ya tienen su tolerancia y su CREG en la evaluacion
            pruebas += [("tolerancia", tolerancia), ("creg", creg)]
        for nombre, funcion in pruebas:
            archivo = CARPETA_POLITICA / f"{nombre}_{metodo}.csv"
            if archivo.exists():
                print(f"La {nombre} con {metodo} ya estaba hecha")
                continue
            funcion(interfaz, ajuste, referencias).to_csv(archivo, index=False, sep=";", decimal=",")
            print(f"Termino la {nombre} con {metodo}")

def distancia(a, b):
    "Funcion que mide que tan lejos estan dos ajustes, con cada parametro dividido por su rango"
    return float(np.sqrt(sum(((a[p] - b[p])/(cfg.RANGOS_ACCION[p][1] - cfg.RANGOS_ACCION[p][0]))**2 for p in cfg.ORDEN_ACCION)))

def resumen():
    "Funcion que muestra en frases la rapidez, la adaptacion y la validacion de la prueba de la politica"
    ajustes = ajustes_politica()
    with open(ARCHIVO_REAJUSTE, encoding="utf-8") as f:
        J_agente = json.load(f)["J"]
    with open(ARCHIVO_OPTUNA, encoding="utf-8") as f:
        J_optuna = json.load(f)["J"]
    J_sin = pd.read_csv(ARCHIVO_REFERENCIA, sep=";", decimal=",")["costo"].mean()
    n_fallas = len(cfg.ESCENARIOS_POLITICA)
    print(f"En las {n_fallas} fallas nuevas, el ajuste elegido sin re-ajustar tiene J de {J_sin:.3f}, el re-ajustado {J_agente:.3f} con "
          f"{(cfg.PASOS_EPISODIO + 1)*n_fallas} simulaciones, y el mejor de Optuna {J_optuna:.3f} con {cfg.INTENTOS_POLITICA*n_fallas}")

    #Rapidez, cuantas simulaciones necesita Optuna para igualar al agente.
    intentos = pd.read_csv(CARPETA_OPTUNA_POLITICA / "intentos.csv", sep=";", decimal=",")
    intentos = intentos[intentos["state"] == "COMPLETE"].sort_values("number")
    alcanza = intentos[intentos["value"].cummin() <= J_agente]
    if len(alcanza):
        n = int(alcanza["number"].iloc[0]) + 1
        print(f"Optuna iguala al agente en el intento {n}, es decir con {n*n_fallas} simulaciones")
    else:
        print(f"Optuna no iguala al agente en sus {cfg.INTENTOS_POLITICA} intentos")

    #Adaptacion, con el criterio fijado antes de correr.
    cambios = {p: 100*(ajustes["reajustado"][p] - ajustes["elegido_sin_reajustar"][p])/(cfg.RANGOS_ACCION[p][1] - cfg.RANGOS_ACCION[p][0])
               for p in cfg.ORDEN_ACCION}
    print("El cambio de cada parametro frente al ajuste elegido, en % de su rango: " + ", ".join(f"{p} {c:+.1f}" for p, c in cambios.items()))
    cambia = any(abs(c) > 100*cfg.TOLERANCIA for c in cambios.values())
    se_acerca = distancia(ajustes["reajustado"], ajustes["optuna"]) < distancia(ajustes["elegido_sin_reajustar"], ajustes["optuna"])
    mejora = J_agente < J_sin
    adapta = cambia and se_acerca and mejora
    print(f"El ajuste {'cambia' if cambia else 'no cambia'} mas del 5 % del rango, {'se acerca' if se_acerca else 'no se acerca'} al de "
          f"Optuna y {'mejora' if mejora else 'no mejora'} la J sin re-ajustar, asi que se reporta como {'adaptacion' if adapta else 'reutilizacion'}")

    #Validacion, y tolerancia y CREG de los ajustes nuevos.
    for metodo in ajustes:
        v = pd.read_csv(CARPETA_POLITICA / f"validacion_{metodo}.csv", sep=";", decimal=",")
        normales, robustez = v[v["despeje"] <= cfg.RANGO_DESPEJE[1]], v[v["despeje"] > cfg.RANGO_DESPEJE[1]]
        print(f"\nCon {metodo} cumple todo en {int(normales['cumple'].sum())} de {len(normales)} fallas de validacion, con J de "
              f"{normales['costo'].mean():.3f}, y sobrevive {int(robustez['cumple'].sum())} de {len(robustez)} con 150 ms")
        if metodo not in ("reajustado", "optuna"):
            continue
        t = pd.read_csv(CARPETA_POLITICA / f"tolerancia_{metodo}.csv", sep=";", decimal=",")
        nominal = t[t["variacion"] == "sin variar"].set_index(["linea", "despeje"])["cumple"]
        no_resiste = [n for n, g in t[t["variacion"] != "sin variar"].groupby("variacion") if (nominal & ~g.set_index(["linea", "despeje"])["cumple"]).any()]
        total = t["variacion"].nunique() - 1
        print(f"   En la tolerancia resiste {total - len(no_resiste)} de {total} variaciones" + (f", no resiste {', '.join(no_resiste)}" if no_resiste else ""))
        for _, f in pd.read_csv(CARPETA_POLITICA / f"creg_{metodo}.csv", sep=";", decimal=",").iterrows():
            if pd.notna(f["error"]) and f["error"]: # Un error vacio se lee como nan
                print(f"   El escalon de {f['escalon']} no se pudo simular")
            else:
                print(f"   Con el escalon de {f['escalon']} la reactiva responde en {f['q_tr']:.2f} s y se establece en {f['q_te']:.2f} s")

if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) >= 2 else "resumen"
    if modo == "lanzar":
        lanzar()
    elif modo == "resumen":
        resumen()
    else:
        from interfaz_pf import InterfazPF
        interfaz, referencias = InterfazPF(), cargar_referencias()
        try:
            if modo == "agente":
                agente(interfaz, referencias)
            elif modo == "optuna":
                optuna_trozo(interfaz, referencias, INTENTOS_POR_TROZO)
            elif modo == "validar":
                validar(interfaz, referencias)
        finally:
            interfaz.restaurar_base()