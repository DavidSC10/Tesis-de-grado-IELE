"""
18_zeta.py
Valida la medicion de zeta (Matrix Pencil):
1) Con senales sinteticas de frecuencia y zeta conocidos.
2) Con Line13 (100 ms), con y sin el BESS.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica"))
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF

# 1) Senales sinteticas: modo de 0,44 Hz con zeta conocido + un modo de 1,2 Hz (zeta 10 %) + ruido pequeno
print("=== 1) Senales sinteticas ===")
t = np.arange(0.0, 20.0, 0.01)
generador = np.random.default_rng(0)
for zeta_real in (0.02, 0.05, 0.08, 0.15):
    def modo(f, z, amp):
        wn = 2 * np.pi * f / np.sqrt(1 - z ** 2)
        return amp * np.exp(-z * wn * t) * np.sin(2 * np.pi * f * t)
    x = modo(0.44, zeta_real, 1e-3) + modo(1.2, 0.10, 3e-4) + generador.normal(0, 1e-6, len(t))
    r = sn.modo_dominante(t, x, 0.0)
    print(f"   zeta real = {zeta_real:.3f} -> estimado: f = {r['f']:.3f} Hz, zeta = {r['zeta']:.4f}, "
          f"error de ajuste = {r['error_ajuste']:.1e}, modos = {r['orden']}")

# 2) Line13, 100 ms, con y sin BESS
print("\n=== 2) Line13, 100 ms ===")
interfaz = InterfazPF()
try:
    senales = {f"vel_{g.loc_name}": (g, cfg.VAR_VELOCIDAD_GEN) for g in interfaz.generadores}
    for conectado in (True, False):
        interfaz.restaurar_base()
        interfaz.conectar_bess(conectado)
        interfaz.preparar_escenario("Line13", 0.100)
        interfaz.iniciar()
        interfaz.simular_hasta(cfg.T_FIN)
        t2, d2 = interfaz.leer_resultados(senales)
        r = sn.modo_dominante(t2, sn.delta_w12(d2), 1.2)
        texto = "con BESS" if conectado else "sin BESS"
        print(f"   {texto}: f = {r['f']:.3f} Hz, zeta = {100 * r['zeta']:.2f} %, "
              f"error de ajuste = {100 * r['error_ajuste']:.2f} %, modos = {r['orden']}")
finally:
    interfaz.restaurar_base()
    print("Proyecto restaurado. BESS conectado:", interfaz.bess_conectado())