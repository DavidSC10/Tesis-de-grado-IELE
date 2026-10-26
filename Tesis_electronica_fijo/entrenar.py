"""
Nombre del Módulo: episodio.py
Descripción: Archivo donde se entrena por bloques para validar cada 250 episodios si el algoritmo esta funcionando bien, en vez de hacerlo
    cada episodio, asi como las acciones, que se verificaran cada 50 episodios.
Fecha: Octubre 2026
"""
import numpy as np
import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
import configuracion as cfg
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from entorno import EntornoBESS
import json
import datetime
import copy

def carpeta_semilla(tamano, semilla):
    "Funcion que crea una carpeta de una semilla dada, en este caso se elige semilla 0, 1 ,2 (editable)"
    return cfg.carpeta_tamano(tamano) / "entrenamiento" / f"semilla_{semilla}"

class Registro(BaseCallback):
    "Clase que se ejecuta despues de cada episodio y almacena no sucedido"

    def __init__(self):
        super().__init__()
        self.filas = []

    def _on_step(self):
        info = self.locals["infos"][0]
        self.filas.append({"episodio": self.num_timesteps, "linea": info["linea"], "despeje": info["despeje"],
                                       **{f"s_{nombre}": valor for nombre, valor in info["estado_crudo"].items()}, 
                                       **info["accion"], "R": float(self.locals["rewards"][0]), "divergio": info["divergio"],
                                       "verificada": info["verificada"], **info["detalle"],})
        return True

def validar(modelo, entorno_val):
    "Funcion que almacena la mejor accion que eligio el agente en los 12 escenarios dados."
    filas = []
    for linea in cfg.LINEAS_ENTRENAMIENTO:
        for despeje in cfg.DESPEJES_VALIDACION:
            estado, _ = entorno_val.reset(options={"linea": linea, "despeje": despeje})
            accion, _ = modelo.predict(estado, deterministic=True)
            _, R, _, _, info = entorno_val.step(accion)
            filas.append({"linea": linea, "despeje": despeje, **info["accion"], "R": R,
                          "verificada": info["verificada"], **info["detalle"]})
    return pd.DataFrame(filas)

def entrenar_semilla(interfaz, norm, tamano, semilla, episodios = cfg.EPISODIOS, validar_cada=cfg.VALIDAR_CADA, iniciales = cfg.EPISODIOS_INICIALES):
    "Funcion que entrena el agente con una semilla dada por bloques, asi mismo por seguridad se almacena cada resultado por semilla (final de cada bloque)"
    
    carpeta = carpeta_semilla(tamano, semilla)
    archivo_resumen = carpeta / "resumen.json"
    if archivo_resumen.exists(): #Semilla ya terminada, si se repite con exactamente los mismos valores la salta, de lo contarrio vuelve a hacerla
        with open(archivo_resumen, encoding="utf-8") as archivo:
            anterior = json.load(archivo)
        if (anterior["hiperparametros"] != cfg.HIPERPARAMETROS_SAC or anterior["episodios"] != episodios
                or anterior["validar_cada"] != validar_cada or anterior["episodios_iniciales"] != iniciales
                or anterior.get("margen_accion") != cfg.MARGEN_ACCION
                or anterior.get("version_recompensa") != cfg.VERSION_RECOMPENSA):
            raise RuntimeError(f"La semilla {semilla} se entreno con OTRA configuracion. "
                               f"Borra la carpeta {carpeta} para volver a entrenarla.")
        print(f"Semilla {semilla}: ya estaba terminada con esta misma configuracion, se salta.")
        return anterior
    carpeta.mkdir(parents=True, exist_ok=True)
    interfaz.fijar_tamano(tamano)    

    #Se introduce el entorno BESS y el modelo que se va a utilizar.
    entorno = EntornoBESS(interfaz, norm, verificar_cada=cfg.VERIFICAR_CADA)
    entorno_val = EntornoBESS(interfaz, norm, verificar_cada=1)
    modelo = SAC("MlpPolicy", entorno, learning_starts=iniciales, seed=semilla, verbose=0, **copy.deepcopy(cfg.HIPERPARAMETROS_SAC))

    #Se realiza un registro de los resultados, asi como un examen que nos permite evidenciar como esta actuando el modelo.
    registro = Registro()
    examenes = []
    for bloque in range(1, episodios // validar_cada + 1):
        #Entrenar un bloque (el agente sigue aprendiendo desde donde quedo)
        modelo.learn(total_timesteps=validar_cada, callback=registro, reset_num_timesteps=False)

        #Descartar el episodio a medio hacer, para que el examen no lo pise al momento de validar (problema en PF, se queda esperando la orden)
        modelo._last_obs = None

        #Examen con los 12 escenarios de entrenamiento para ver como va el modelo.
        examen = validar(modelo, entorno_val)
        nota = float(examen["R"].mean())

        #Guardar el agente, el examen y el registro
        modelo.save(carpeta / f"agente_bloque_{bloque:02d}")
        examen.to_csv(carpeta / f"examen_bloque_{bloque:02d}.csv", index=False, sep=";", decimal=",")
        examenes.append({"bloque": bloque, "episodios": bloque * validar_cada, "nota": nota,
                         "verificadas": bool(examen["verificada"].all())})
        pd.DataFrame(examenes).to_csv(carpeta / "examenes.csv", index=False, sep=";", decimal=",")
        pd.DataFrame(registro.filas).to_csv(carpeta / "registro_entrenamiento.csv",
                                            index=False, sep=";", decimal=",")
        print(f"   Semilla {semilla} | bloque {bloque:2d} | episodios {bloque * validar_cada:5d} | "
              f"nota = {nota:.4f}")

    #Se elige la mejor version segun los examenes y guardar el resumen
    mejor = max(examenes, key=lambda e: e["nota"])
    resumen = {"semilla": semilla, "tamano_mva": tamano, "mejor_bloque": mejor["bloque"], "mejor_nota": mejor["nota"],
               "agente_elegido": f"agente_bloque_{mejor['bloque']:02d}.zip", "episodios": episodios, "validar_cada": validar_cada, 
               "episodios_iniciales": iniciales,  "margen_accion": cfg.MARGEN_ACCION, "hiperparametros": cfg.HIPERPARAMETROS_SAC, "fecha": datetime.datetime.now().isoformat(timespec="seconds"), "version_recompensa": cfg.VERSION_RECOMPENSA,}
    with open(archivo_resumen, "w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, indent=2, ensure_ascii=False)
    return resumen

# Entrenamiento real.
if __name__ == "__main__":
    interfaz = InterfazPF()
    try:
        norm = cargar_normalizacion(cfg.TAMANO_REFERENCIA)
        for semilla in cfg.SEMILLAS:
            r = entrenar_semilla(interfaz, norm, cfg.TAMANO_REFERENCIA, semilla)
            print(f"Semilla {semilla} terminada: mejor bloque = {r['mejor_bloque']}, "
                  f"mejor nota = {r['mejor_nota']:.4f}")
    finally:
        interfaz.restaurar_base()
        print("Proyecto restaurado.")