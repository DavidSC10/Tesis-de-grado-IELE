"""
19_modos.py
Muestra todos los modos de dw12 en Line13 (150 ms) para los tres agentes, y el modo critico elegido.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica"))
import configuracion as cfg
import senales as sn

carpeta = cfg.carpeta_tamano(cfg.TAMANO_REFERENCIA) / "evaluacion" / "senales"
for metodo in ("agente_s0", "agente_s1", "agente_s2", "a_mano"):
    archivo = np.load(carpeta / f"{metodo}_Line13_150ms.npz")
    t = archivo["t"]
    datos = {nombre: archivo[nombre] for nombre in archivo.files if nombre != "t"}
    t_d = 1.0 + 0.150 + 0.005 + cfg.RETARDO_DECISION         # despeje real + retardo de deteccion + 0,1 s
    dw12 = sn.delta_w12(datos)
    f, zeta, energia, error, M = sn.modos(t, dw12, t_d)
    print(f"\n{metodo}: error de ajuste = {100 * error:.2f} %, modos = {M}")
    for i in np.argsort(-energia):
        if f[i] > 0.01:
            print(f"   f = {f[i]:.3f} Hz | zeta = {100 * zeta[i]:6.2f} % | energia relativa = {energia[i] / energia.max():.3f}")
    r = sn.modo_dominante(t, dw12, t_d)
    print(f"   -> modo critico: f = {r['f']:.3f} Hz, zeta = {100 * r['zeta']:.2f} %")