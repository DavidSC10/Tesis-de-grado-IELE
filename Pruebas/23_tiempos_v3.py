"""
23_tiempos_v3.py
Donde se va el tiempo de un episodio (version 3) y de las actualizaciones del agente.
Parte 1: 5 episodios normales con 550 MVA, cronometrando cada funcion por separado.
Parte 2: las 4 actualizaciones de SAC, sin PowerFactory, con distinto numero de hilos.
"""
import sys
import time
import collections
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica"))
import configuracion as cfg
import senales
import episodio
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion

tiempos = collections.defaultdict(float)


def cronometrar(objeto, nombre, etiqueta):
    """Reemplaza objeto.nombre por la misma funcion, pero sumando su tiempo en tiempos[etiqueta]."""
    if not hasattr(objeto, nombre):
        return
    original = getattr(objeto, nombre)

    def envoltura(*args, **kwargs):
        inicio = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            tiempos[etiqueta] += time.perf_counter() - inicio
    setattr(objeto, nombre, envoltura)


# ---------------- Parte 1: los episodios ----------------
TAMANO = 550
ESCENARIOS = [("Line13", 0.090), ("Line11", 0.090), ("Line3", 0.090), ("Line1", 0.090), ("Line13", 0.100)]
ACCION = {"Ta": 8.0, "Dp": 25.0, "wc": 0.8}

interfaz = InterfazPF()
try:
    interfaz.fijar_tamano(TAMANO)
    norm = cargar_normalizacion(TAMANO)

    for metodo in ("limpiar", "preparar_escenario", "iniciar", "simular_hasta", "leer_resultados",
                   "aplicar_accion", "fijar_parametros"):
        cronometrar(interfaz, metodo, f"PF: {metodo}")
    for modulo in (senales, episodio):
        cronometrar(modulo, "modo_dominante", "calculo de zeta")
        cronometrar(modulo, "terminos_recompensa", "terminos de la recompensa (incluye zeta)")
        cronometrar(modulo, "estado", "calculo del estado")

    totales = []
    for linea, despeje in ESCENARIOS:
        inicio = time.perf_counter()
        _, contexto = episodio.iniciar_episodio(interfaz, linea, despeje, norm["escalas_estado"])
        episodio.terminar_episodio(interfaz, contexto, ACCION, norm["referencias_M"])
        totales.append(time.perf_counter() - inicio)
        print(f"   {linea} {despeje * 1000:.0f} ms: {totales[-1]:.2f} s")

    n = len(ESCENARIOS)
    print(f"\n=== Promedio por episodio ({n} episodios, {TAMANO} MVA) ===")
    suma = 0.0
    for etiqueta, valor in sorted(tiempos.items(), key=lambda par: -par[1]):
        print(f"   {etiqueta:45s} {valor / n:6.3f} s")
        if etiqueta != "terminos de la recompensa (incluye zeta)":
            suma += valor
    print(f"   {'TOTAL del episodio':45s} {np.mean(totales):6.3f} s")
finally:
    interfaz.restaurar_base()
    print("Proyecto restaurado.")


# ---------------- Parte 2: las actualizaciones del agente ----------------
import torch
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure


class EntornoFalso(gym.Env):
    """Solo para crear el agente con los mismos espacios; no simula nada."""
    observation_space = gym.spaces.Box(-5.0, 5.0, (8,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

    def reset(self, seed=None, options=None):
        return np.zeros(8, np.float32), {}

    def step(self, accion):
        return np.zeros(8, np.float32), -1.0, True, False, {}


print(f"\n=== Actualizaciones de SAC (4 por episodio, lotes de 256) ===")
print(f"   Nucleos que usa PyTorch por defecto: {torch.get_num_threads()}")
for hilos in (torch.get_num_threads(), 1):
    torch.set_num_threads(hilos)
    modelo = SAC("MlpPolicy", EntornoFalso(), seed=0, device="cpu", **cfg.HIPERPARAMETROS_SAC)
    modelo.set_logger(configure(None, []))
    azar = np.random.default_rng(0)
    for _ in range(1000):
        modelo.replay_buffer.add(azar.uniform(-1, 1, (1, 8)), azar.uniform(-1, 1, (1, 8)),
                                 azar.uniform(-1, 1, (1, 3)), np.array([-1.0]), np.array([True]), [{}])
    inicio = time.perf_counter()
    for _ in range(20):
        modelo.train(gradient_steps=4, batch_size=256)
    print(f"   Con {hilos:2d} hilo(s): {(time.perf_counter() - inicio) / 20:.3f} s por episodio")