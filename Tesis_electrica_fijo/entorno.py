"""
Nombre del Módulo: entorno.py
Descripción: Archivo con el entorno del agente, donde en cada paso el agente cambia los 5 parametros, se simulan las 4 fallas
    de entrenamiento con esos parametros fijos y la recompensa es cuanto mejoro la J. Cada episodio tiene varios pasos y
    sus fallas se sortean al inicio.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import json
import numpy as np
import gymnasium as gym
import configuracion as cfg
import senales as sn
from episodio import simular_falla

def variacion(a):
    "Funcion que convierte una accion de SAC de [-1, 1] en la variacion de cada parametro, con la curva empinada y suave"
    a = np.clip(np.asarray(a, dtype=float), -0.999999, 0.999999)
    k = cfg.GANANCIA_ACCION
    u = np.tanh(k*np.arctanh(a)) if k != 1 else a # Con k = 1 es la recta
    return {p: cfg.VARIACION_MAX*(cfg.RANGOS_ACCION[p][1] - cfg.RANGOS_ACCION[p][0])*float(u[i]) for i, p in enumerate(cfg.ORDEN_ACCION)}

def aplicar_variacion(parametros, a):
    "Funcion que suma la variacion a los parametros actuales y los recorta a sus rangos"
    cambio = variacion(a)
    return {p: float(np.clip(parametros[p] + cambio[p], *cfg.RANGOS_ACCION[p])) for p in cfg.ORDEN_ACCION}

def parametros_a_estado(parametros):
    "Funcion que lleva cada parametro a [-1, 1], donde -1 es el minimo de su rango y 1 el maximo"
    return [2*(parametros[p] - cfg.RANGOS_ACCION[p][0])/(cfg.RANGOS_ACCION[p][1] - cfg.RANGOS_ACCION[p][0]) - 1 for p in cfg.ORDEN_ACCION]

def punto_cercano(azar):
    "Funcion que devuelve unos parametros al azar alrededor de la linea base, dentro de sus rangos"
    base = {**cfg.BASE_VSM, **cfg.BASE_PLANTA}
    return {p: float(np.clip(base[p] + azar.uniform(-1, 1)*cfg.VECINDAD_INICIO*(cfg.RANGOS_ACCION[p][1] - cfg.RANGOS_ACCION[p][0]),
                             *cfg.RANGOS_ACCION[p])) for p in cfg.ORDEN_ACCION}

def indicadores_normalizados(resultados, referencias):
    "Funcion que promedia cada indicador sobre las fallas completas y lo divide por su M, 1 es igual a la linea base"
    completas = [r for r in resultados if not (r["error"] or r["divergio"] or r["metricas"]["terminado"])]
    if not completas: # Si ninguna termino bien, el estado queda en el limite
        return [cfg.RECORTE_ESTADO]*len(cfg.ORDEN_INDICADORES)
    return [min(cfg.RECORTE_ESTADO, float(np.mean([r["metricas"][n] for r in completas]))/referencias[n]) for n in cfg.ORDEN_INDICADORES]

class EntornoElectrica(gym.Env):
    "Entorno del agente: el estado es donde esta y como le va, y la accion es cuanto cambiar cada parametro"
    def __init__(self, interfaz, semilla=None, verificar_cada=cfg.VERIFICAR_CADA):
        super().__init__()
        self.interfaz = interfaz
        with open(cfg.CARPETA_RESULTADOS / "normalizacion.json", encoding="utf-8") as archivo:
            self.referencias = json.load(archivo)["referencias_M"]
        n_estado = len(cfg.ORDEN_ACCION) + len(cfg.ORDEN_INDICADORES) + 1
        self.observation_space = gym.spaces.Box(-1, cfg.RECORTE_ESTADO, (n_estado,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (len(cfg.ORDEN_ACCION),), np.float32)
        self.azar = np.random.default_rng(semilla)
        self.verificar_cada = verificar_cada
        self.n_episodios = 0

    def _evaluar(self, parametros, verificar=False):
        "Funcion que simula las fallas del episodio con unos parametros y devuelve sus resultados y la J"
        resultados = [simular_falla(self.interfaz, linea, despeje, parametros, verificar=verificar and i == 0)
                      for i, (linea, despeje) in enumerate(self.escenarios)]
        return resultados, sn.costo_paso(resultados, self.referencias)

    def _estado(self):
        "Funcion que arma el estado de 13 numeros: los parametros, los indicadores y el avance del episodio"
        return np.array(parametros_a_estado(self.parametros) + indicadores_normalizados(self.resultados, self.referencias)
                        + [self.paso/cfg.PASOS_EPISODIO], dtype=np.float32)

    def reset(self, seed=None, options=None):
        "Funcion que sortea un despeje por linea y el punto de inicio, o usa los indicados, y evalua el inicio"
        super().reset(seed=seed)
        if seed is not None:
            self.azar = np.random.default_rng(seed)
        options = options or {}
        self.escenarios = options.get("escenarios") or [(linea, round(float(self.azar.uniform(*cfg.RANGO_DESPEJE)), 4))
                                                        for linea in cfg.LINEAS_ENTRENAMIENTO]
        inicio_base = self.azar.random() < cfg.PROB_INICIO_BASE
        inicio = options.get("inicio") or ({**cfg.BASE_VSM, **cfg.BASE_PLANTA} if inicio_base else punto_cercano(self.azar))
        self.n_episodios += 1
        self.paso = 0
        self.parametros = {p: float(inicio[p]) for p in cfg.ORDEN_ACCION}
        self.resultados, self.J = self._evaluar(self.parametros)
        self.mejor = {"J": self.J, "parametros": dict(self.parametros), "paso": 0}
        return self._estado(), {"escenarios": self.escenarios, "J": self.J, "parametros": dict(self.parametros)}

    def step(self, accion):
        "Funcion que cambia los parametros, simula las fallas y da como recompensa cuanto bajo la J"
        self.paso += 1
        self.parametros = aplicar_variacion(self.parametros, accion)
        verificar = self.paso == 1 and (self.n_episodios - 1) % self.verificar_cada == 0 # Siempre en el primer episodio de cada proceso
        resultados, J = self._evaluar(self.parametros, verificar)
        if verificar and resultados[0].get("verificada") is False:
            raise RuntimeError(f"Los parametros no se aplicaron: pedidos {self.parametros}, efectivos {resultados[0]['parametros_efectivos']}")

        mejora = self.J - J
        recompensa = float(np.clip(mejora, -cfg.RECORTE_RECOMPENSA, cfg.RECORTE_RECOMPENSA))
        self.resultados, self.J = resultados, J
        if J < self.mejor["J"]:
            self.mejor = {"J": J, "parametros": dict(self.parametros), "paso": self.paso}
        terminado = self.paso >= cfg.PASOS_EPISODIO # El horizonte es fijo y el avance esta en el estado
        terminadas = sum(bool(r["error"] or r["divergio"] or r["metricas"]["terminado"]) for r in resultados)
        info = {"episodio": self.n_episodios, "escenarios": self.escenarios, "paso": self.paso, "parametros": dict(self.parametros),
                "J": J, "mejora": mejora, "fallas_terminadas": terminadas, "mejor": dict(self.mejor),
                "verificada": resultados[0].get("verificada") if verificar else None}
        return self._estado(), float(recompensa), terminado, False, info

#Prueba de un episodio corto con fallas fijas. Usa PowerFactory.
if __name__ == "__main__":
    from interfaz_pf import InterfazPF
    interfaz = InterfazPF()
    try:
        entorno = EntornoElectrica(interfaz, semilla=80, verificar_cada=1)
        escenarios = [("Line13", 0.1), ("Line11", 0.1), ("Line3", 0.08), ("Line5", 0.08)]
        estado, info = entorno.reset(options={"escenarios": escenarios, "inicio": {**cfg.BASE_VSM, **cfg.BASE_PLANTA}})
        print(f"Inicio en la linea base con J de {info['J']:.3f} y un estado de {len(estado)} numeros:", [round(float(x), 3) for x in estado])
        for nombre, accion in (("sin cambiar nada", [0]*5), ("subiendo Dp al maximo", [0, 1, 0, 0, 0])):
            estado, recompensa, terminado, _, info = entorno.step(accion)
            print(f"Paso {info['paso']} {nombre}: J de {info['J']:.3f}, recompensa de {recompensa:.4f}, parametros {info['parametros']}, "
                  f"verificacion {info['verificada']}")
        print(f"El mejor juego del episodio fue el del paso {entorno.mejor['paso']}, con J de {entorno.mejor['J']:.3f}")
    finally:
        interfaz.restaurar_base()