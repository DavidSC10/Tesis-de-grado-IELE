"""
Nombre del Módulo: episodio.py
Descripción: Archivo donde se va a construir el entorno del algoritmo de RL, en este caso se utilizara el metodo de
SOFT ACTOR CRITIC (SAC), de stable baselines3
Fecha: Octubre 2026
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import configuracion as cfg
from episodio import iniciar_episodio, terminar_episodio

class EntornoBESS(gym.Env):
    "Clase del entorno del BESS con VSM para el agente de RL"
    metadata = {"render_modes": []}

    def __init__(self, interfaz, norm, verificar_cada = 50):
        super().__init__()
        self.interfaz = interfaz
        self.norm = norm
        self.verificar_cada = verificar_cada

        # La informacion que puede observar en agente:
        self.observation_space = spaces.Box(low=-cfg.RECORTE_ESTADO, high=cfg.RECORTE_ESTADO, shape=(len(cfg.ORDEN_ESTADO),), dtype=np.float32)

        #La informacion que va a entregar el agente:
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(len(cfg.ORDEN_ACCION),), dtype=np.float32)

        self.episodios = 0 #Contador de episodios
        self.contexto = None #Memoria del episodio

    def reset(self, seed=None, options=None):
        "Funcion que sortea una falla (escenario a evaluar) y simula hasta t_d"
        super().reset(seed=seed)
        options = options or {}
        for _ in range(10):        #Si algo falla antes de t_d, se sortea otra falla
            linea = options.get("linea") or str(self.np_random.choice(cfg.LINEAS_ENTRENAMIENTO))
            despeje = options.get("despeje") or float(self.np_random.uniform(cfg.DESPEJE_MIN, cfg.DESPEJE_MAX))
            estado, self.contexto = iniciar_episodio(self.interfaz, linea, despeje, self.norm["escalas_estado"])
            if estado is not None:
                return estado, {"linea": linea, "despeje": despeje, "t_d": self.contexto["t_d"]}
            if "linea" in options:   #Con escenario fijo no tiene sentido sortear otro
                break
        raise RuntimeError(f"No se pudo iniciar un episodio: {self.contexto['error']}")

    def step(self, accion):
        "Funcion que aplica la accion en t_d y simula hasta T_Fin"
        valores = self.accion_fisica(accion)
        self.episodios += 1
        verificar = self.verificar_cada > 0 and self.episodios % self.verificar_cada == 0
        r = terminar_episodio(self.interfaz, self.contexto, valores, self.norm["referencias_M"],
                              verificar=verificar)

        # Si una verificacion falla, se detiene todo.
        if verificar and not r["divergio"] and not r["accion_verificada"]:
            raise RuntimeError(f"La accion no se aplico correctamente: pedida {valores}, " f"efectiva {r['parametros_efectivos']}")

        info = {"linea": r["linea"], "despeje": r["despeje"], "accion": valores, "detalle": r["detalle"], "divergio": r["divergio"], 
                "verificada": r.get("accion_verificada"), "estado_crudo": self.contexto["estado_crudo"]}
        
        estado_final = np.zeros(self.observation_space.shape, dtype=np.float32)
        return estado_final, float(r["R"]), True, False, info


    @staticmethod
    def accion_fisica(a):
        "Funcion que convierte una accion de SAC de [-1, 1] a valores fisicos con los rangos de configuracion"
        a = np.clip(np.asarray(a, dtype=float), -0.999999, 0.999999)
        k = cfg.GANANCIA_ACCION
        u = np.tanh(k * np.arctanh(a)) if k != 1 else a          # curva empinada y suave (k = 1: la recta de siempre)
        valores = {}
        for i, parametro in enumerate(cfg.ORDEN_ACCION):
            minimo, maximo = cfg.RANGOS_ACCION[parametro]
            margen = cfg.MARGEN_ACCION * (maximo - minimo)
            bajo, alto = minimo - margen, maximo + margen
            valor = bajo + (u[i] + 1.0) / 2.0 * (alto - bajo)
            valores[parametro] = float(np.clip(valor, minimo, maximo))
        return valores
