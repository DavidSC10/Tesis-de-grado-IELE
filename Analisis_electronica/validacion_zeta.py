"""
Nombre del Módulo: validacion_zeta.py
Descripción: Archivo que valida la medicion del amortiguamiento con Matrix Pencil, primero con senales sinteticas de frecuencia
    y zeta conocidos, y despues con Line13 con 100 ms, con y sin el BESS.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF

def modo(t, f, z, amp):
    "Funcion que arma una oscilacion amortiguada con frecuencia f y amortiguamiento z conocidos"
    wn = 2*np.pi*f/np.sqrt(1 - z**2)
    return amp*np.exp(-z*wn*t)*np.sin(2*np.pi*f*t)

#Senales sinteticas con un modo de 0,44 Hz de zeta conocido, otro de 1,2 Hz con zeta de 10 % y un ruido pequeno.
print("Senales sinteticas")
t = np.arange(0, 20, 0.01)
generador = np.random.default_rng(0)
for zeta_real in (0.02, 0.05, 0.08, 0.15):
    x = modo(t, 0.44, zeta_real, 1e-3) + modo(t, 1.2, 0.1, 3e-4) + generador.normal(0, 1e-6, len(t))
    r = sn.modo_dominante(t, x, 0)
    print(f"   Con zeta real de {zeta_real:.3f} se estima f = {r['f']:.3f} Hz y zeta = {r['zeta']:.4f}, "
          f"con error de ajuste de {r['error_ajuste']:.1e} y {r['orden']} modos")

#Line13 con 100 ms, con y sin BESS.
print("\nLine13 con 100 ms")
interfaz = InterfazPF()
try:
    senales = {f"vel_{g.loc_name}": (g, cfg.VAR_VELOCIDAD_GEN) for g in interfaz.generadores}
    for conectado in (True, False):
        interfaz.restaurar_base()
        interfaz.conectar_bess(conectado)
        interfaz.preparar_escenario("Line13", 0.1)
        interfaz.iniciar()
        interfaz.simular_hasta(cfg.T_FIN)
        t2, d2 = interfaz.leer_resultados(senales)
        r = sn.modo_dominante(t2, sn.delta_w12(d2), 1.2)
        texto = "Con BESS" if conectado else "Sin BESS"
        print(f"   {texto}: f = {r['f']:.3f} Hz, zeta = {100*r['zeta']:.2f} %, error de ajuste de {100*r['error_ajuste']:.2f} % "
              f"y {r['orden']} modos")
finally:
    interfaz.restaurar_base()