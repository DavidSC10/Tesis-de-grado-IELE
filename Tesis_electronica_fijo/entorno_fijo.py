"""
Nombre del Módulo: entorno_fijo.py
Descripción: Archivo con el entorno del enfoque fijo, donde el agente recibe solo el tamano del BESS y elige un ajuste
    (Ta, Dp, wc) que queda fijo desde antes de la falla. Las fallas se sortean sin que el agente las vea, y cada episodio
    es de un solo paso con 8 fallas.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import numpy as np
import gymnasium as gym
import configuracion as cfg
from episodio import ejecutar_episodio_fijo
from normalizacion import cargar_normalizacion

C_DIV_INICIAL = cfg.C_DIV # Valor de la configuracion, antes de cualquier cambio

def estado_tamano(tamano):
    "Funcion que normaliza el tamano del BESS: 50 MVA es -1, 500 MVA es 0 y 950 MVA es 1"
    return np.array([(tamano - 500)/450], dtype=np.float32)

def c_div_de(tamano):
    "Funcion que devuelve el C_div del enfoque fijo, el mismo para todos los tamanos"
    return C_DIV_INICIAL

def accion_fisica(a):
    "Funcion que convierte una accion de SAC de [-1, 1] a valores fisicos con los rangos de configuracion"
    a = np.clip(np.asarray(a, dtype=float), -0.999999, 0.999999)
    k = cfg.GANANCIA_ACCION
    u = np.tanh(k*np.arctanh(a)) if k != 1 else a # Curva empinada y suave, con k = 1 es la recta
    valores = {}
    for i, parametro in enumerate(cfg.ORDEN_ACCION):
        minimo, maximo = cfg.RANGOS_ACCION[parametro]
        margen = cfg.MARGEN_ACCION*(maximo - minimo)
        bajo, alto = minimo - margen, maximo + margen
        valor = bajo + (u[i] + 1)/2*(alto - bajo)
        valores[parametro] = float(np.clip(valor, minimo, maximo))
    return valores

class EntornoFijo(gym.Env):
    "Entorno del enfoque fijo: el estado es el tamano y la accion es el ajuste de la VSM"
    def __init__(self, interfaz, tamanos=None, semilla=None, verificar_cada=50):
        super().__init__()
        self.interfaz = interfaz
        self.tamanos = list(tamanos or cfg.TAMANOS_FIJO_ENTRENAMIENTO)
        self.referencias = {t: cargar_normalizacion(t)["referencias_M"] for t in self.tamanos}
        self.c_div = {t: c_div_de(t) for t in self.tamanos}
        self.verificar_cada = verificar_cada
        self.observation_space = gym.spaces.Box(-1, 1, (1,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (3,), np.float32)
        self.azar = np.random.default_rng(semilla)
        self.n_episodios = 0
        self.escenario = None

    def reset(self, seed=None, options=None):
        "Funcion que sortea el tamano y un despeje normal por linea (o usa el escenario indicado)"
        super().reset(seed=seed)
        if seed is not None:
            self.azar = np.random.default_rng(seed)
        if options: # Escenario indicado para pruebas
            self.escenario = dict(options)
        else:
            self.escenario = {"tamano": self.tamanos[self.azar.integers(len(self.tamanos))],
                              "despejes": {linea: round(float(self.azar.uniform(*cfg.RANGO_DESPEJE_FIJO)), 4)
                                           for linea in cfg.LINEAS_ENTRENAMIENTO}}
        return estado_tamano(self.escenario["tamano"]), {"escenario": self.escenario}

    def step(self, accion):
        "Funcion que aplica el ajuste en las 8 fallas y calcula la recompensa del episodio"
        tamano = self.escenario["tamano"]
        parametros = accion_fisica(accion)
        self.n_episodios += 1
        verificar = self.n_episodios % self.verificar_cada == 0
        cfg.C_DIV = self.c_div[tamano]

        #Cada linea con su despeje normal y con 150 ms, verificando solo la primera.
        resultados = []
        for linea in cfg.LINEAS_ENTRENAMIENTO:
            for despeje in (self.escenario["despejes"][linea], cfg.DESPEJE_ROBUSTEZ_FIJO):
                r = ejecutar_episodio_fijo(self.interfaz, tamano, linea, despeje, parametros, self.referencias[tamano],
                                           verificar=verificar and not resultados)
                resultados.append(r)

        def valor(r):
            return -cfg.C_DIV if r["error"] else r["R"]

        def termino(r):
            return bool(r["error"] or r.get("divergio") or r.get("detalle", {}).get("terminado"))

        normales = [r for r in resultados if r["despeje"] <= cfg.RANGO_DESPEJE_FIJO[1] + 1e-9]
        robustez = [r for r in resultados if r["despeje"] > cfg.RANGO_DESPEJE_FIJO[1] + 1e-9]
        R_normales = float(np.mean([valor(r) for r in normales]))
        R_robustez = float(np.mean([valor(r) for r in robustez]))
        R = (1 - cfg.PESO_ROBUSTEZ)*R_normales + cfg.PESO_ROBUSTEZ*R_robustez

        verificada = resultados[0].get("accion_verificada")
        if verificar and verificada is False:
            raise RuntimeError(f"Accion no aplicada: pedida {parametros}, efectiva {resultados[0]['parametros_efectivos']}")

        zetas = [r["terminos"]["zeta"] for r in normales if not termino(r) and r.get("terminos", {}).get("zeta") is not None]
        info = {"escenario": self.escenario, "parametros": parametros, "R_normales": R_normales, "R_robustez": R_robustez,
                "term_normales": sum(termino(r) for r in normales), "term_robustez": sum(termino(r) for r in robustez),
                "zeta_min": min(zetas) if zetas else None, "errores": [r["error"] for r in resultados if r["error"]],
                "verificada": verificada}
        return estado_tamano(tamano), float(R), True, False, info