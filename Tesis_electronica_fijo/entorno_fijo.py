"""
Nombre del modulo: entorno_fijo.py
Descripcion: Entorno del enfoque de ajuste fijo: el agente recibe SOLO el tamano del BESS y elige
un ajuste (Ta, Dp, wc) que queda fijo desde antes de la falla. La falla (linea y despeje)
se sortea sin que el agente la vea. Cada episodio es de un solo paso.
Fecha: Octubre 2026
"""
import json
import numpy as np
import gymnasium as gym
import configuracion as cfg
from entorno import EntornoBESS
from episodio import ejecutar_episodio_fijo
from normalizacion import cargar_normalizacion

C_DIV_INICIAL = cfg.C_DIV          # valor de la configuracion, antes de cualquier cambio


def estado_tamano(tamano):
    """Tamano normalizado: 50 MVA -> -1, 500 MVA -> 0, 950 MVA -> +1."""
    return np.array([(tamano - 500.0) / 450.0], dtype=np.float32)


def c_div_de(tamano):
    """C_div del enfoque fijo: el MISMO para todos los tamanos (el de la configuracion)."""
    return C_DIV_INICIAL

def exceso_accion(accion):
    """Cuanto se pasa la accion interna del rango permitido, sumado en los 3 parametros y
    expresado como fraccion del ancho de cada rango (0 si esta dentro; maximo = margen por parametro)."""
    exceso = 0.0
    for i, nombre in enumerate(cfg.ORDEN_ACCION):
        lo, hi = cfg.RANGOS_ACCION[nombre]
        ancho = hi - lo
        lo_amp, hi_amp = lo - cfg.MARGEN_ACCION * ancho, hi + cfg.MARGEN_ACCION * ancho
        valor = lo_amp + (float(accion[i]) + 1) / 2 * (hi_amp - lo_amp)    # antes del recorte
        exceso += (max(0.0, valor - hi) + max(0.0, lo - valor)) / ancho
    return exceso

class EntornoFijo(gym.Env):

    def __init__(self, interfaz, tamanos=None, semilla=None, verificar_cada=50):
        super().__init__()
        self.interfaz = interfaz
        self.tamanos = list(tamanos or cfg.TAMANOS_FIJO_ENTRENAMIENTO)
        self.referencias = {t: cargar_normalizacion(t)["referencias_M"] for t in self.tamanos}
        self.c_div = {t: c_div_de(t) for t in self.tamanos}
        self.verificar_cada = verificar_cada
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.azar = np.random.default_rng(semilla)
        self.n_episodios = 0
        self.escenario = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.azar = np.random.default_rng(seed)
        if options:                                   # escenario indicado (pruebas y evaluacion)
            self.escenario = dict(options)
        else:                                         # sorteo: el tamano y un despeje normal por linea
            self.escenario = {
                "tamano": self.tamanos[self.azar.integers(len(self.tamanos))],
                "despejes": {linea: round(float(self.azar.uniform(*cfg.RANGO_DESPEJE_FIJO)), 4)
                             for linea in cfg.LINEAS_ENTRENAMIENTO}}
        return estado_tamano(self.escenario["tamano"]), {"escenario": self.escenario}

    def step(self, accion):
        tamano = self.escenario["tamano"]
        parametros = EntornoBESS.accion_fisica(accion)
        self.n_episodios += 1
        verificar = self.n_episodios % self.verificar_cada == 0
        cfg.C_DIV = self.c_div[tamano]

        # 8 fallas: cada linea con su despeje normal y con 150 ms
        resultados = []
        for linea in cfg.LINEAS_ENTRENAMIENTO:
            for despeje in (self.escenario["despejes"][linea], cfg.DESPEJE_ROBUSTEZ_FIJO):
                r = ejecutar_episodio_fijo(self.interfaz, tamano, linea, despeje, parametros,
                                           self.referencias[tamano],
                                           verificar=verificar and not resultados)   # verifica solo la primera
                resultados.append(r)

        def valor(r):
            return -cfg.C_DIV if r["error"] else r["R"]

        def termino(r):
            return bool(r["error"] or r.get("divergio") or r.get("detalle", {}).get("terminado"))

        normales = [r for r in resultados if r["despeje"] <= cfg.RANGO_DESPEJE_FIJO[1] + 1e-9]
        robustez = [r for r in resultados if r["despeje"] > cfg.RANGO_DESPEJE_FIJO[1] + 1e-9]
        R_normales = float(np.mean([valor(r) for r in normales]))
        R_robustez = float(np.mean([valor(r) for r in robustez]))
        R = (1 - cfg.PESO_ROBUSTEZ) * R_normales + cfg.PESO_ROBUSTEZ * R_robustez
        exceso = exceso_accion(accion)
        R_sin_exceso = R
        R = R - cfg.PENALIZACION_EXCESO * exceso          # pendiente para salir de la zona plana del margen

        verificada = resultados[0].get("accion_verificada")
        if verificar and verificada is False:
            raise RuntimeError(f"Accion NO aplicada: pedida {parametros}, "
                               f"efectiva {resultados[0]['parametros_efectivos']}")

        zetas = [r["terminos"]["zeta"] for r in normales
                 if not termino(r) and r.get("terminos", {}).get("zeta") is not None]
        info = {"escenario": self.escenario, "parametros": parametros,
                "R_normales": R_normales, "R_robustez": R_robustez,
                "term_normales": sum(termino(r) for r in normales),
                "term_robustez": sum(termino(r) for r in robustez),
                "zeta_min": min(zetas) if zetas else None,
                "errores": [r["error"] for r in resultados if r["error"]],
                "verificada": verificada, "exceso": exceso, "R_sin_exceso": R_sin_exceso,}
        return estado_tamano(tamano), float(R), True, False, info