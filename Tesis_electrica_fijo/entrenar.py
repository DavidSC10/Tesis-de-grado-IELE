"""
Nombre del Módulo: entrenar.py
Descripción: Archivo donde se entrena el agente con SAC por bloques. Al final de cada bloque se guarda el agente y su memoria,
    y se le hace un examen: partir de la linea base y evaluar cada paso con las 12 fallas del conjunto de seleccion.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import json
import copy
import datetime
import numpy as np
import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
import configuracion as cfg
from interfaz_pf import InterfazPF
from entorno import EntornoElectrica
from barrido import resumen_ajuste, ARCHIVO_AJUSTE

def carpeta_semilla(semilla):
    "Funcion que devuelve la carpeta de una semilla del agente"
    return cfg.CARPETA_RESULTADOS / "agente" / f"semilla_{semilla}"

def examen(modelo, interfaz, mostrar=True, escenarios=cfg.ESCENARIOS_SELECCION):
    "Funcion que hace un episodio desde la linea base sin explorar, evaluando cada paso con las fallas dadas, por defecto las de seleccion"
    entorno = EntornoElectrica(interfaz, verificar_cada=10**9)
    estado, info = entorno.reset(options={"escenarios": escenarios, "inicio": {**cfg.BASE_VSM, **cfg.BASE_PLANTA}})
    filas = [{"paso": 0, **info["parametros"], **resumen_ajuste(entorno.resultados, entorno.referencias)}]
    for _ in range(cfg.PASOS_EPISODIO):
        accion, _ = modelo.predict(estado, deterministic=True)
        estado, _, _, _, info = entorno.step(accion)
        filas.append({"paso": info["paso"], **info["parametros"], **resumen_ajuste(entorno.resultados, entorno.referencias)})
    tabla = pd.DataFrame(filas)
    mejor = tabla.loc[tabla["J"].idxmin()].to_dict()

    if mostrar:
        zeta = "sin zeta" if mejor["zeta_min"] is None else f"{100*mejor['zeta_min']:.2f} %"
        p = ", ".join(f"{n} {mejor[n]:.3f}" for n in cfg.ORDEN_ACCION)
        print(f"   Nota del examen: J de {mejor['J']:.3f} en el paso {int(mejor['paso'])}, con {p}, zeta minimo de {zeta}, "
              f"{int(mejor['fallas_zeta_bajo'])} fallas con zeta bajo el {100*cfg.ZETA_MINIMA:.0f} % y {int(mejor['terminadas'])} que terminan antes")
        if escenarios == cfg.ESCENARIOS_SELECCION and ARCHIVO_AJUSTE.exists(): # La referencia de Optuna solo vale con las fallas de seleccion
            with open(ARCHIVO_AJUSTE, encoding="utf-8") as f:
                print(f"   Como referencia, el mejor de Optuna tiene J de {json.load(f)['mejor']['J']:.3f}")
    return float(mejor["J"]), mejor, tabla

class Registro(BaseCallback):
    "Guarda una fila por paso con el episodio, las fallas sorteadas, los parametros, la J y la recompensa"
    def __init__(self, archivo):
        super().__init__()
        self.archivo = archivo
        self.filas = []

    def _on_step(self):
        for info, recompensa in zip(self.locals["infos"], self.locals["rewards"]):
            self.filas.append({"episodio": info["episodio"], "paso": info["paso"],
                               **{f"despeje_{linea}": d for linea, d in info["escenarios"]}, **info["parametros"],
                               "J": info["J"], "recompensa": float(recompensa), "mejora": info["mejora"],
                               "fallas_terminadas": info["fallas_terminadas"], "verificada": info["verificada"]})
        return True

    def guardar(self):
        "Funcion que agrega al archivo las filas acumuladas y vacia la lista"
        if self.filas:
            pd.DataFrame(self.filas).to_csv(self.archivo, mode="a", header=not self.archivo.exists(), index=False, sep=";", decimal=",")
            self.filas = []

def configuracion_entrenamiento(por_bloque, iniciales):
    "Funcion que devuelve la configuracion que define el entrenamiento, para no mezclar entrenamientos distintos"
    config = {"episodios_por_bloque": por_bloque, "episodios_iniciales": iniciales, "pasos_episodio": cfg.PASOS_EPISODIO,
              "hiperparametros": cfg.HIPERPARAMETROS_SAC, "variacion_max": cfg.VARIACION_MAX, "ganancia_accion": cfg.GANANCIA_ACCION,
              "prob_inicio_base": cfg.PROB_INICIO_BASE, "vecindad_inicio": cfg.VECINDAD_INICIO, "recorte_recompensa": cfg.RECORTE_RECOMPENSA, 
              "rangos_accion": cfg.RANGOS_ACCION, "linea_base": {**cfg.BASE_VSM, **cfg.BASE_PLANTA}, "lineas": cfg.LINEAS_ENTRENAMIENTO, 
              "rango_despeje": cfg.RANGO_DESPEJE, "pesos": cfg.PESOS, "lambda_fuerte": cfg.LAMBDA_FUERTE, "c_div": cfg.C_DIV}
    return json.loads(json.dumps(config))

def entrenar_semilla(interfaz, semilla, episodios=cfg.EPISODIOS, por_bloque=cfg.EPISODIOS_POR_BLOQUE,
                     iniciales=cfg.EPISODIOS_INICIALES, bloques_max=None):
    "Funcion que entrena una semilla por bloques, guarda el agente y su memoria en cada bloque, y continua desde el ultimo si ya hay bloques"
    assert episodios % por_bloque == 0, "los episodios deben ser multiplo de por_bloque"
    carpeta = carpeta_semilla(semilla)
    carpeta.mkdir(parents=True, exist_ok=True)

    #Proteccion para no mezclar entrenamientos con configuraciones distintas.
    config = configuracion_entrenamiento(por_bloque, iniciales)
    archivo_config = carpeta / "configuracion.json"
    if archivo_config.exists():
        with open(archivo_config, encoding="utf-8") as f:
            if json.load(f) != config:
                raise RuntimeError(f"La semilla {semilla} se entreno con otra configuracion, renombra la carpeta {carpeta}")
    else:
        with open(archivo_config, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    entorno = EntornoElectrica(interfaz, semilla=semilla)
    archivo_examenes = carpeta / "examenes.csv"
    hechos = sorted(carpeta.glob("agente_bloque_*.zip"))
    if hechos: # Continua desde el ultimo bloque
        ultimo = int(hechos[-1].stem.split("_")[-1])
        modelo = SAC.load(hechos[-1], env=entorno, device="cpu")
        modelo.load_replay_buffer(carpeta / "memoria.pkl")
        examenes = pd.read_csv(archivo_examenes, sep=";", decimal=",").to_dict("records")
    else:
        ultimo = 0
        modelo = SAC("MlpPolicy", entorno, seed=semilla, device="cpu", learning_starts=iniciales*cfg.PASOS_EPISODIO,
                     **copy.deepcopy(cfg.HIPERPARAMETROS_SAC))
        examenes = []

    registro = Registro(carpeta / "pasos.csv")
    hechos_ahora = 0
    for bloque in range(ultimo + 1, episodios//por_bloque + 1):
        if bloques_max is not None and hechos_ahora >= bloques_max:
            return None # El lanzador abre un proceso nuevo
        semilla_bloque = semilla*1000 + bloque # Cada bloque con su propia secuencia aleatoria
        modelo.set_random_seed(semilla_bloque)
        entorno.azar = np.random.default_rng(semilla_bloque)

        modelo.learn(total_timesteps=por_bloque*cfg.PASOS_EPISODIO, reset_num_timesteps=False, callback=registro)
        registro.guardar()
        modelo.save(carpeta / f"agente_bloque_{bloque:02d}.zip")
        modelo.save_replay_buffer(carpeta / "memoria.pkl")

        print(f"Semilla {semilla}, bloque {bloque} con {modelo.num_timesteps//cfg.PASOS_EPISODIO} episodios")
        nota, mejor, tabla = examen(modelo, interfaz)
        tabla.to_csv(carpeta / f"examen_bloque_{bloque:02d}.csv", index=False, sep=";", decimal=",")
        examenes.append({"bloque": bloque, "episodios": modelo.num_timesteps//cfg.PASOS_EPISODIO, "nota": nota,
                         "paso": int(mejor["paso"]), **{n: mejor[n] for n in cfg.ORDEN_ACCION}, "zeta_min": mejor["zeta_min"],
                         "fallas_zeta_bajo": int(mejor["fallas_zeta_bajo"]), "terminadas": int(mejor["terminadas"])})
        pd.DataFrame(examenes).to_csv(archivo_examenes, index=False, sep=";", decimal=",")
        hechos_ahora += 1

    mejor = min(examenes, key=lambda e: e["nota"])
    resumen_final = {"semilla": semilla, "episodios": int(modelo.num_timesteps//cfg.PASOS_EPISODIO), "mejor_bloque": int(mejor["bloque"]),
                     "mejor_nota": float(mejor["nota"]), "agente_elegido": f"agente_bloque_{int(mejor['bloque']):02d}.zip",
                     "configuracion": config, "fecha": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(carpeta / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen_final, f, indent=2)
    return resumen_final

if __name__ == "__main__":
    import sys
    #Modo bloque que usa el lanzador: entrenar.py semilla bloques [episodios] [por_bloque] [iniciales]
    semilla = int(sys.argv[1]) if len(sys.argv) >= 2 else cfg.SEMILLA_AGENTE
    bloques = int(sys.argv[2]) if len(sys.argv) >= 3 else None
    episodios = int(sys.argv[3]) if len(sys.argv) >= 4 else cfg.EPISODIOS
    por_bloque = int(sys.argv[4]) if len(sys.argv) >= 5 else cfg.EPISODIOS_POR_BLOQUE
    iniciales = int(sys.argv[5]) if len(sys.argv) >= 6 else cfg.EPISODIOS_INICIALES
    interfaz = InterfazPF()
    try:
        r = entrenar_semilla(interfaz, semilla, episodios, por_bloque, iniciales, bloques_max=bloques)
        if r is not None: # Se completaron todos los bloques
            print(f"\nSemilla {semilla} terminada, mejor bloque {r['mejor_bloque']} con nota {r['mejor_nota']:.4f}")
    finally:
        interfaz.restaurar_base()