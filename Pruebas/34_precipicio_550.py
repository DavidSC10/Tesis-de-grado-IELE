"""
34_precipicio_550.py
(a) Que tan amplia es la exploracion del agente en 550 MVA (sin PowerFactory).
(b) Que tan cerca esta el "precipicio" del escalon de zeta alrededor del ajuste de Optuna
    (Line3, 90 ms, pequenas variaciones del ajuste; con PowerFactory).
"""
import sys
import json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from stable_baselines3 import SAC
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from entorno import EntornoBESS
from entorno_fijo import estado_tamano, C_DIV_INICIAL

TAMANO = 550

# ---------------- (a) La exploracion del agente ----------------
ultimo = sorted((cfg.CARPETA_RESULTADOS / "agente_fijo" / "semilla_0_rango_original").glob("agente_bloque_*.zip"))[-1]
modelo = SAC.load(ultimo, device="cpu")
with torch.no_grad():
    media, log_std, _ = modelo.actor.get_action_dist_params(torch.as_tensor(estado_tamano(TAMANO)).unsqueeze(0))
media, std = media.numpy()[0], log_std.exp().numpy()[0]
muestras = np.tanh(media + std * np.random.default_rng(0).standard_normal((5000, 3)))   # como explora SAC
fisicos = np.array([[EntornoBESS.accion_fisica(a)[n] for n in cfg.ORDEN_ACCION] for a in muestras])

print(f"(a) Exploracion del agente ({ultimo.stem}) en {TAMANO} MVA")
print(f"    coeficiente de entropia (alfa) = {modelo.log_ent_coef.exp().item():.5f}")
for i, n in enumerate(cfg.ORDEN_ACCION):
    p = np.percentile(fisicos[:, i], [5, 25, 50, 75, 95])
    print(f"    {n}: accion principal = {EntornoBESS.accion_fisica(np.tanh(media))[n]:6.2f} | "
          f"desviacion interna = {std[i]:.3f} | exploraciones (5-25-50-75-95 %): "
          + " / ".join(f"{v:.2f}" for v in p))

# ---------------- (b) El precipicio alrededor del ajuste de Optuna ----------------
with open(cfg.carpeta_tamano(TAMANO) / "optuna_rango_original" / "ajuste_fijo_optuna.json", encoding="utf-8") as f:
    base = json.load(f)["parametros"]
variantes = [("Optuna", {})]
variantes += [(f"Dp x {k}", {"Dp": base["Dp"] * k}) for k in (0.85, 0.90, 0.95, 1.05)]
variantes += [(f"Ta {s:+d}", {"Ta": base["Ta"] + s}) for s in (-1, +1)]
variantes += [(f"wc {s:+.1f}", {"wc": base["wc"] + s}) for s in (-0.1, +0.1)]

referencias = cargar_normalizacion(TAMANO)["referencias_M"]
cfg.C_DIV = C_DIV_INICIAL
print(f"\n(b) Variaciones del ajuste de Optuna {base} en Line3 con 90 ms")
interfaz = InterfazPF()
try:
    for nombre, cambio in variantes:
        p = {**base, **cambio}
        r = ejecutar_episodio_fijo(interfaz, TAMANO, "Line3", 0.090, p, referencias)
        zeta = r.get("terminos", {}).get("zeta")
        print(f"    {nombre:10s} | Ta = {p['Ta']:5.2f}, Dp = {p['Dp']:5.2f}, wc = {p['wc']:4.2f} | "
              f"zeta = {100 * zeta:5.2f} % | R = {r['R']:8.4f}")
finally:
    interfaz.restaurar_base()
    print("Proyecto restaurado.")