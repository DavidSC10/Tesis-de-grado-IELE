"""
43_acciones_internas_64.py
Diagnostico del agente de la semilla 64 (rango nuevo): accion interna de cada parametro por bloque
y tamano de referencia (y si esta en la zona plana del margen), y la exploracion de Ta en 150 MVA.
No usa PowerFactory.
"""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from stable_baselines3 import SAC
from entorno import EntornoBESS
from entorno_fijo import estado_tamano

CARPETA = cfg.CARPETA_RESULTADOS / "agente_fijo" / "semilla_64"
UMBRAL = 1 / (1 + 2 * cfg.MARGEN_ACCION)          # |accion interna| > umbral -> zona plana
TAMANO_FOCO = 150

bloques = sorted(CARPETA.glob("agente_bloque_*.zip"))
print(f"Margen = {cfg.MARGEN_ACCION} -> zona plana si |accion interna| > {UMBRAL:.3f}\n")

for archivo in bloques:
    modelo = SAC.load(archivo, device="cpu")
    print(f"=== {archivo.stem} ===")
    for tamano in cfg.TAMANOS_FIJO_REFERENCIA:
        obs = torch.as_tensor(estado_tamano(tamano)).unsqueeze(0)
        with torch.no_grad():
            media, log_std, _ = modelo.actor.get_action_dist_params(obs)
        accion = np.tanh(media.numpy()[0])                       # la accion principal (sin explorar)
        aplicado = EntornoBESS.accion_fisica(accion)
        partes = [f"{n}: {accion[i]:+.3f} -> {aplicado[n]:6.2f}{' PLANA' if abs(accion[i]) > UMBRAL else '      '}"
                  for i, n in enumerate(cfg.ORDEN_ACCION)]
        print(f"   {tamano:4d} MVA | " + " | ".join(partes))
        if tamano == TAMANO_FOCO:                                # exploracion de Ta en 150 MVA
            std = log_std.exp().numpy()[0]
            muestras = np.tanh(media.numpy()[0] + std * np.random.default_rng(0).standard_normal((5000, 3)))
            ta = np.array([EntornoBESS.accion_fisica(m)["Ta"] for m in muestras])
            p5, p50, p95 = np.percentile(ta, [5, 50, 95])
            print(f"            exploracion de Ta en {tamano} MVA: 5 % = {p5:.2f} | 50 % = {p50:.2f} | 95 % = {p95:.2f} "
                  f"| fraccion con Ta >= 19: {np.mean(ta >= 19):.2f}")
    print()