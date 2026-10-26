"""
Nombre del Módulo: entrenar_fijo.py
Descripción: Archivo donde se hara el entrenamiento del agente del enfoque fijo: UN solo agente que, dado el tamano del BESS,
entrega un ajuste (Ta, Dp, wc) fijo para todas las fallas.
Fecha: Octubre 2026
"""
import json
import datetime
import numpy as np
import pandas as pd
from stable_baselines3 import SAC
import configuracion as cfg
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from entorno import EntornoBESS
from entorno_fijo import EntornoFijo, estado_tamano, c_div_de
from barrido import cumple_zeta
from stable_baselines3.common.callbacks import BaseCallback
from entorno_fijo import EntornoFijo, estado_tamano, c_div_de, C_DIV_INICIAL
import copy

DESPEJES_EXAMEN = (0.090, cfg.DESPEJE_ROBUSTEZ_FIJO)    # un despeje normal y uno de robustez


def carpeta_semilla_fijo(semilla):
    """Carpeta de una semilla del agente fijo (uno solo para todos los tamanos)."""
    return cfg.CARPETA_RESULTADOS / "agente_fijo" / f"semilla_{semilla}"


def ajuste_optuna(tamano):
    """El mejor ajuste fijo de Optuna para un tamano (None si todavia no existe)."""
    archivo = cfg.carpeta_tamano(tamano) / "ajuste_fijo_optuna.json"
    if not archivo.exists():
        return None
    with open(archivo, encoding="utf-8") as f:
        return json.load(f)["parametros"]


def ajuste_del_agente(modelo, tamano):
    """El ajuste que da el agente para un tamano, sin explorar."""
    accion, _ = modelo.predict(estado_tamano(tamano), deterministic=True)
    return EntornoBESS.accion_fisica(accion)


def examen_fijo(modelo, interfaz, tamanos=None, mostrar=True):
    """Examen del agente: su ajuste para cada tamano de referencia, en las 4 lineas de
    entrenamiento con 90 ms y 150 ms. Devuelve la nota, el detalle y el resumen por tamano."""
    tamanos = tamanos or cfg.TAMANOS_FIJO_REFERENCIA
    filas, resumen = [], []
    for tamano in tamanos:
        parametros = ajuste_del_agente(modelo, tamano)
        referencias = cargar_normalizacion(tamano)["referencias_M"]
        cfg.C_DIV = c_div_de(tamano)
        R, zetas, terminaciones = [], [], 0
        for linea in cfg.LINEAS_ENTRENAMIENTO:
            for despeje in DESPEJES_EXAMEN:
                r = ejecutar_episodio_fijo(interfaz, tamano, linea, despeje, parametros, referencias)
                valor = -cfg.C_DIV if r["error"] else r["R"]
                terminado = bool(r["error"] or r.get("divergio") or r.get("detalle", {}).get("terminado"))
                zeta = r.get("terminos", {}).get("zeta")
                R.append(valor)
                if despeje > cfg.RANGO_DESPEJE_FIJO[1] + 1e-9:
                    terminaciones += int(terminado)
                elif not terminado and zeta is not None:
                    zetas.append(zeta)
                filas.append({"tamano": tamano, "linea": linea, "despeje": despeje, **parametros,
                              "R": valor, "terminado": terminado, "zeta": zeta})
        zeta_min = min(zetas) if zetas else None
        R_normales = [f["R"] for f in filas if f["tamano"] == tamano and f["despeje"] <= cfg.RANGO_DESPEJE_FIJO[1] + 1e-9]
        R_robustez = [f["R"] for f in filas if f["tamano"] == tamano and f["despeje"] > cfg.RANGO_DESPEJE_FIJO[1] + 1e-9]
        R_tamano = (1 - cfg.PESO_ROBUSTEZ) * float(np.mean(R_normales)) + cfg.PESO_ROBUSTEZ * float(np.mean(R_robustez))
        resumen.append({"tamano": tamano, **parametros, "R": R_tamano, "zeta_min": zeta_min,
                        "terminaciones_150": terminaciones,
                        "cumple": bool(cumple_zeta(zeta_min) and terminaciones == 0)})

    nota = float(np.mean([fila["R"] for fila in resumen]))      # promedio de las notas ponderadas por tamano
    if mostrar:
        print(f"      nota del examen = {nota:.4f}")
        for fila in resumen:
            opt = ajuste_optuna(fila["tamano"])
            texto_opt = (f"Optuna ({opt['Ta']:5.2f}; {opt['Dp']:5.2f}; {opt['wc']:4.2f})" if opt else "Optuna (--)")
            texto_zeta = f"{100 * fila['zeta_min']:5.2f} %" if fila["zeta_min"] is not None else "  --   "
            print(f"      {fila['tamano']:4d} MVA | agente ({fila['Ta']:5.2f}; {fila['Dp']:5.2f}; {fila['wc']:4.2f}) | "
                  f"{texto_opt} | R = {fila['R']:7.3f} | zeta min = {texto_zeta} | "
                  f"terminaciones 150 ms = {fila['terminaciones_150']} | cumple = {fila['cumple']}")
    return nota, pd.DataFrame(filas), pd.DataFrame(resumen)

class RegistroFijo(BaseCallback):
    """Guarda una fila por episodio: el escenario sorteado, el ajuste, la recompensa y si termino."""

    def __init__(self, archivo):
        super().__init__()
        self.archivo = archivo
        self.filas = []

    def _on_step(self):
        for info, recompensa in zip(self.locals["infos"], self.locals["rewards"]):
            e, p = info["escenario"], info["parametros"]
            self.filas.append({"episodio": self.num_timesteps, "tamano": e["tamano"],
                               **{f"despeje_{linea}": d for linea, d in e["despejes"].items()},
                               "Ta": p["Ta"], "Dp": p["Dp"], "wc": p["wc"], "R": float(recompensa),
                               "R_normales": info["R_normales"], "R_robustez": info["R_robustez"],
                               "term_normales": info["term_normales"], "term_robustez": info["term_robustez"],
                               "zeta_min": info["zeta_min"], "errores": len(info["errores"]),
                               "verificada": info["verificada"]})
        return True

    def guardar(self):
        """Agrega al archivo las filas acumuladas y vacia la lista."""
        if self.filas:
            pd.DataFrame(self.filas).to_csv(self.archivo, mode="a", header=not self.archivo.exists(),
                                            index=False, sep=";", decimal=",")
            self.filas = []


def configuracion_fijo(examen_cada, iniciales):
    """La configuracion que define el entrenamiento (para la proteccion)."""
    config = {"episodios_por_bloque": examen_cada, "episodios_iniciales": iniciales,
            "hiperparametros": cfg.HIPERPARAMETROS_SAC, "margen_accion": cfg.MARGEN_ACCION,
            "version_recompensa": cfg.VERSION_RECOMPENSA, "lambda_zeta": cfg.LAMBDA_ZETA,
            "tamanos": cfg.TAMANOS_FIJO_ENTRENAMIENTO, "lineas": cfg.LINEAS_ENTRENAMIENTO,
            "peso_robustez": cfg.PESO_ROBUSTEZ, "fallas_por_episodio": 8, "c_div": C_DIV_INICIAL,
            "rangos_accion": cfg.RANGOS_ACCION}
    return json.loads(json.dumps(config))     


def entrenar_semilla_fijo(interfaz, semilla, episodios=cfg.EPISODIOS_FIJO, examen_cada=cfg.EXAMEN_CADA_FIJO,
                          iniciales=cfg.EPISODIOS_INICIALES_FIJO, tamanos_examen=None, bloques_max=None):
    """Entrena una semilla por bloques; al final de cada bloque guarda el agente y su memoria,
    y hace el examen. Si encuentra bloques hechos, CONTINUA desde el ultimo.
    Con bloques_max, hace como maximo esa cantidad de bloques en este proceso y termina
    (el lanzador abre un proceso nuevo para los siguientes)."""
    assert episodios % examen_cada == 0, "los episodios deben ser multiplo de examen_cada"
    carpeta = carpeta_semilla_fijo(semilla)
    carpeta.mkdir(parents=True, exist_ok=True)

    # Proteccion: no mezclar entrenamientos con configuraciones distintas
    config = configuracion_fijo(examen_cada, iniciales)
    archivo_config = carpeta / "configuracion.json"
    if archivo_config.exists():
        with open(archivo_config, encoding="utf-8") as f:
            if json.load(f) != config:
                raise RuntimeError(f"La semilla {semilla} se entreno con OTRA configuracion. "
                                   f"Renombra la carpeta {carpeta} para empezar de nuevo.")
    else:
        with open(archivo_config, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    entorno = EntornoFijo(interfaz, semilla=semilla)
    archivo_examenes = carpeta / "examenes.csv"
    hechos = sorted(carpeta.glob("agente_bloque_*.zip"))
    if hechos:                                                   # continuar desde el ultimo bloque
        ultimo = int(hechos[-1].stem.split("_")[-1])
        modelo = SAC.load(hechos[-1], env=entorno, device="cpu")
        modelo.load_replay_buffer(carpeta / "memoria.pkl")
        examenes = pd.read_csv(archivo_examenes, sep=";", decimal=",").to_dict("records")
        if bloques_max is None:
            print(f"Semilla {semilla}: se continua desde el bloque {ultimo} ({modelo.num_timesteps} episodios)")
    else:
        ultimo = 0
        modelo = SAC("MlpPolicy", entorno, seed=semilla, device="cpu", learning_starts=iniciales,
                     **copy.deepcopy(cfg.HIPERPARAMETROS_SAC))
        examenes = []

    registro = RegistroFijo(carpeta / "episodios.csv")
    hechos_ahora = 0
    for bloque in range(ultimo + 1, episodios // examen_cada + 1):
        if bloques_max is not None and hechos_ahora >= bloques_max:
            return None                                          # el lanzador abrira un proceso nuevo
        semilla_bloque = semilla * 1000 + bloque                 # cada bloque con su propia secuencia aleatoria
        modelo.set_random_seed(semilla_bloque)
        entorno.azar = np.random.default_rng(semilla_bloque)

        modelo.learn(total_timesteps=examen_cada, reset_num_timesteps=False, callback=registro)
        registro.guardar()
        modelo.save(carpeta / f"agente_bloque_{bloque:02d}.zip")
        modelo.save_replay_buffer(carpeta / "memoria.pkl")

        print(f"   Semilla {semilla} | bloque {bloque:2d} | episodios {modelo.num_timesteps:5d}")
        nota, detalle, resumen = examen_fijo(modelo, interfaz, tamanos=tamanos_examen)
        detalle.to_csv(carpeta / f"examen_bloque_{bloque:02d}.csv", index=False, sep=";", decimal=",")
        resumen.to_csv(carpeta / f"examen_resumen_{bloque:02d}.csv", index=False, sep=";", decimal=",")
        examenes.append({"bloque": bloque, "episodios": modelo.num_timesteps, "nota": nota,
                         "tamanos_que_cumplen": int(resumen["cumple"].sum())})
        pd.DataFrame(examenes).to_csv(archivo_examenes, index=False, sep=";", decimal=",")
        hechos_ahora += 1

    mejor = max(examenes, key=lambda e: e["nota"])
    resumen_final = {"semilla": semilla, "episodios": int(modelo.num_timesteps),
                     "mejor_bloque": int(mejor["bloque"]), "mejor_nota": float(mejor["nota"]),
                     "agente_elegido": f"agente_bloque_{int(mejor['bloque']):02d}.zip",
                     "configuracion": config, "fecha": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(carpeta / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen_final, f, indent=2)
    return resumen_final

if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        # Modo bloque (lo usa el lanzador): entrenar_fijo.py <semilla> <bloques> [episodios] [examen_cada]
        semilla, bloques = int(sys.argv[1]), int(sys.argv[2])
        episodios = int(sys.argv[3]) if len(sys.argv) >= 4 else cfg.EPISODIOS_FIJO
        examen_cada = int(sys.argv[4]) if len(sys.argv) >= 5 else cfg.EXAMEN_CADA_FIJO
        interfaz = InterfazPF()
        try:
            r = entrenar_semilla_fijo(interfaz, semilla=semilla, episodios=episodios,
                                      examen_cada=examen_cada, bloques_max=bloques)
            if r is not None:                                    # se completaron todos los bloques
                print(f"\nSemilla {semilla} terminada: mejor bloque = {r['mejor_bloque']}, "
                      f"mejor nota = {r['mejor_nota']:.4f}")
        finally:
            interfaz.restaurar_base()
    else:
        # Modo normal (un solo proceso, como antes)
        semilla = cfg.SEMILLAS[0]
        interfaz = InterfazPF()
        try:
            r = entrenar_semilla_fijo(interfaz, semilla=semilla)
            print(f"\nSemilla {semilla} terminada: mejor bloque = {r['mejor_bloque']}, "
                  f"mejor nota = {r['mejor_nota']:.4f}")
        finally:
            interfaz.restaurar_base()
            print("Proyecto restaurado.")