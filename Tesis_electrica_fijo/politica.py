"""
Nombre del Módulo: politica.py
Descripción: Archivo de la prueba del agente, donde el agente ya entrenado actua sin aprender en el escenario con las 6 lineas y
    se compara con Optuna buscando desde cero. Ademas se evaluan los 5 ajustes en el escenario, en la robustez con 150 ms, en la
    tolerancia y en la CREG 060. Se corre por modos: agente, lanzar, probar y resumen.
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
ARCHIVO_REAJUSTE = CARPETA_POLITICA / "agente.json" # El ajuste que encontro el agente actuando en el escenario de prueba
ARCHIVO_OPTUNA = CARPETA_OPTUNA_POLITICA / "ajuste_optuna.json"
INTENTOS_POR_TROZO = 40
UMBRAL_MEJORA = 0.01 # Mejora minima de J frente al ajuste sin actuar para hablar de adaptacion
METODOS = ["agente_4_lineas", "agente_actuando", "optuna_4_lineas", "optuna_6_lineas", "linea_base"]

def agente(interfaz):
    "Funcion que pone a actuar al agente elegido, sin aprender, en las 18 fallas del escenario de prueba"
    CARPETA_POLITICA.mkdir(parents=True, exist_ok=True)
    if ARCHIVO_REAJUSTE.exists():
        print("El agente ya actuo en el escenario de prueba")
        return
    carpeta = carpeta_semilla(cfg.SEMILLA_AGENTE)
    with open(carpeta / "resumen.json", encoding="utf-8") as f:
        nombre = json.load(f)["agente_elegido"]
    modelo = SAC.load(carpeta / nombre, device="cpu")
    nota, mejor, tabla = examen(modelo, interfaz, mostrar=False, escenarios=cfg.ESCENARIOS_POLITICA)
    tabla.to_csv(CARPETA_POLITICA / "agente.csv", index=False, sep=";", decimal=",")
    with open(ARCHIVO_REAJUSTE, "w", encoding="utf-8") as f:
        json.dump({"agente": nombre, "paso": int(mejor["paso"]), "J": nota, "parametros": {p: float(mejor[p]) for p in cfg.ORDEN_ACCION}}, f, indent=2)
    print(f"El agente actuo y llego a J de {nota:.3f} en el paso {int(mejor['paso'])}")

def objetivo(intento, interfaz, referencias):
    "Funcion que evalua un intento de Optuna en las 18 fallas del escenario de prueba"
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

def ajustes_prueba():
    "Funcion que devuelve los 5 ajustes que se comparan en la prueba"
    v1 = ajustes_por_metodo()
    with open(ARCHIVO_REAJUSTE, encoding="utf-8") as f:
        actuando = json.load(f)["parametros"]
    with open(ARCHIVO_OPTUNA, encoding="utf-8") as f:
        de_optuna = json.load(f)["parametros"]
    return {"agente_4_lineas": v1["agente"], "agente_actuando": actuando, "optuna_4_lineas": v1["optuna"],
            "optuna_6_lineas": de_optuna, "linea_base": v1["linea_base"]}

def conjunto(escenarios):
    "Funcion que devuelve una prueba que simula un ajuste en las fallas dadas, con una fila por falla"
    def prueba(interfaz, ajuste, referencias):
        return pd.DataFrame([fila_falla(simular_falla(interfaz, linea, despeje, ajuste), referencias) for linea, despeje in escenarios])
    return prueba

def probar(interfaz, referencias):
    "Funcion que evalua los 5 ajustes en el escenario, la robustez, la tolerancia y la CREG, y guarda un csv por prueba"
    pruebas = {"escenario": conjunto(cfg.ESCENARIOS_POLITICA), "robustez": conjunto(cfg.ESCENARIOS_ROBUSTEZ),
               "tolerancia": tolerancia, "creg": creg}
    for metodo, ajuste in ajustes_prueba().items():
        for nombre, funcion in pruebas.items():
            archivo = CARPETA_POLITICA / f"{nombre}_{metodo}.csv"
            if archivo.exists():
                print(f"La prueba de {nombre} con {metodo} ya estaba hecha")
                continue
            funcion(interfaz, ajuste, referencias).to_csv(archivo, index=False, sep=";", decimal=",")
            print(f"Termino la prueba de {nombre} con {metodo}")

def leer(nombre, metodo):
    "Funcion que lee el csv de una prueba de un metodo"
    return pd.read_csv(CARPETA_POLITICA / f"{nombre}_{metodo}.csv", sep=";", decimal=",")

def resiste(t, despeje):
    "Funcion que cuenta cuantas variaciones resiste un ajuste con un despeje, y dice cuales no resiste"
    t = t[(t["despeje"] - despeje).abs() < 1e-9]
    nominal = t[t["variacion"] == "sin variar"].set_index("linea")["cumple"]
    no_resiste = [n for n, g in t[t["variacion"] != "sin variar"].groupby("variacion") if (nominal & ~g.set_index("linea")["cumple"]).any()]
    return t["variacion"].nunique() - 1, no_resiste

def distancia(a, b):
    "Funcion que mide que tan lejos estan dos ajustes, con cada parametro dividido por su rango"
    return float(np.sqrt(sum(((a[p] - b[p])/(cfg.RANGOS_ACCION[p][1] - cfg.RANGOS_ACCION[p][0]))**2 for p in cfg.ORDEN_ACCION)))

def resumen():
    "Funcion que muestra en frases los resultados de la prueba"
    ajustes = ajustes_prueba()
    for metodo in METODOS:
        e, r, t, c = leer("escenario", metodo), leer("robustez", metodo), leer("tolerancia", metodo), leer("creg", metodo)
        print(f"\nCon {metodo}, en el escenario la J es {e['costo'].mean():.3f}, cumple todo en {int(e['cumple'].sum())} de {len(e)} fallas "
              f"y el zeta minimo es {100*e['zeta'].min():.2f} %")
        print(f"   Con 150 ms sobrevive en {int(r['cumple'].sum())} de {len(r)} fallas y cumple todos los criterios en "
              f"{int(r['cumple_todo'].fillna(False).astype(bool).sum())}")
        for despeje in cfg.DESPEJES_TOLERANCIA:
            total, malas = resiste(t, despeje)
            print(f"   En la tolerancia con {round(despeje*1000)} ms resiste {total - len(malas)} de {total} variaciones"
                  + (f", no resiste {', '.join(malas)}" if malas else ""))
        for _, f in c.iterrows():
            if pd.notna(f["error"]) and f["error"]: # Un error vacio se lee como nan
                print(f"   El escalon de {f['escalon']} no se pudo simular")
            else:
                print(f"   Con el escalon de {f['escalon']} la reactiva responde en {f['q_tr']:.2f} s y se establece en {f['q_te']:.2f} s")

    #Rapidez, cuantas simulaciones necesita Optuna para igualar al agente actuando.
    n_fallas = len(cfg.ESCENARIOS_POLITICA)
    J_actuando = leer("escenario", "agente_actuando")["costo"].mean()
    intentos = pd.read_csv(CARPETA_OPTUNA_POLITICA / "intentos.csv", sep=";", decimal=",")
    intentos = intentos[intentos["state"] == "COMPLETE"].sort_values("number")
    alcanza = intentos[intentos["value"].cummin() <= J_actuando]
    print(f"\nEl agente actuo con {(cfg.PASOS_EPISODIO + 1)*n_fallas} simulaciones y llego a J de {J_actuando:.3f}")
    if len(alcanza):
        n = int(alcanza["number"].iloc[0]) + 1
        print(f"Optuna lo iguala en el intento {n}, es decir con {n*n_fallas} simulaciones")
    else:
        print(f"Optuna no lo iguala en sus {cfg.INTENTOS_POLITICA} intentos")

    #Adaptacion, con el criterio fijado antes de correr.
    J_sin = leer("escenario", "agente_4_lineas")["costo"].mean()
    antes, despues, optimo = ajustes["agente_4_lineas"], ajustes["agente_actuando"], ajustes["optuna_6_lineas"]
    cambios = {p: 100*(despues[p] - antes[p])/(cfg.RANGOS_ACCION[p][1] - cfg.RANGOS_ACCION[p][0]) for p in cfg.ORDEN_ACCION}
    print("El cambio de cada parametro al actuar, en % de su rango: " + ", ".join(f"{p} {x:+.1f}" for p, x in cambios.items()))
    cambia = any(abs(x) > 100*cfg.TOLERANCIA for x in cambios.values())
    se_acerca = distancia(despues, optimo) < distancia(antes, optimo)
    mejora = J_actuando <= (1 - UMBRAL_MEJORA)*J_sin
    print(f"El ajuste {'cambia' if cambia else 'no cambia'} mas del 5 % del rango, {'se acerca' if se_acerca else 'no se acerca'} al de "
          f"Optuna con 6 lineas y {'mejora' if mejora else 'no mejora'} al menos un 1 % la J sin actuar ({J_sin:.3f}), asi que se reporta "
          f"como {'adaptacion' if cambia and se_acerca and mejora else 'reutilizacion'}")

if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) >= 2 else "resumen"
    if modo == "lanzar":
        lanzar()
    elif modo == "resumen":
        resumen()
    else:
        from interfaz_pf import InterfazPF
        interfaz = InterfazPF()
        try:
            if modo == "agente":
                agente(interfaz)
            elif modo == "optuna":
                optuna_trozo(interfaz, cargar_referencias(), INTENTOS_POR_TROZO)
            elif modo == "probar":
                probar(interfaz, cargar_referencias())
        finally:
            interfaz.restaurar_base()