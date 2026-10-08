"""
16_sin_bess.py
1) Registra la tension de la barra LOAD B y la compara con s:Vmeas (con el BESS conectado).
2) Desconecta el BESS, simula la falla de Line13 (100 ms) y revisa que todo funcione.
3) Vuelve a conectar el BESS y verifica.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica"))
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF

interfaz = InterfazPF()
try:
    print("Barra del punto de conexion:", interfaz.barra_poi.loc_name)
    print("Registrar m:u de LOAD B ->", interfaz.registrar_variable(interfaz.barra_poi, cfg.VAR_V_BARRA))

    senales = {"v_barra": (interfaz.barra_poi, cfg.VAR_V_BARRA)}
    senales.update({f"vel_{g.loc_name}": (g, cfg.VAR_VELOCIDAD_GEN) for g in interfaz.generadores})

    # 1) Con el BESS: comparar la tension de la barra con s:Vmeas
    interfaz.restaurar_base()
    interfaz.preparar_escenario("Line13", 0.100)
    print("\n=== 1) Con BESS ===  condiciones iniciales:", interfaz.iniciar(),
          "| simulacion:", interfaz.simular_hasta(cfg.T_FIN))
    t1, d1 = interfaz.leer_resultados({**senales, "vmeas": (interfaz.planta, cfg.VAR_VMEAS)})
    print(f"   diferencia maxima entre m:u de LOAD B y s:Vmeas: {np.max(np.abs(d1['v_barra'] - d1['vmeas'])):.2e} pu")
    print(f"   V antes de la falla: {sn.valor_en(t1, d1['v_barra'], cfg.T_PREFALLA):.4f} pu")

    # 2) Sin el BESS: ver por que fallan las condiciones iniciales
    # 2) Sin el BESS
    interfaz.limpiar()  
    interfaz.conectar_bess(False)
    interfaz.preparar_escenario("Line13", 0.100)
    print("\n=== 2) Sin BESS ===  BESS conectado:", interfaz.bess_conectado())
    print("   condiciones iniciales:", interfaz.iniciar(), "| simulacion:", interfaz.simular_hasta(cfg.T_FIN))
    t2, d2 = interfaz.leer_resultados(senales)
    antes = (t2 > 0.0) & (t2 < cfg.T_PREFALLA)
    plano = max(np.ptp(d2[f"vel_{g}"][antes]) for g in cfg.GENERADORES)
    print(f"   arranque plano: mayor variacion de velocidad antes de la falla = {plano:.2e} pu")
    print(f"   V antes de la falla: {sn.valor_en(t2, d2['v_barra'], cfg.T_PREFALLA):.4f} pu (con BESS era la de arriba)")
    det = sn.detectar_falla(t2, d2["v_barra"])
    print(f"   deteccion con la tension de la barra: valida = {det['valida']}, "
          f"inicio = {det['t_inicio']}, despeje = {det['t_despeje']}")
    f_coi = sn.frecuencia_coi(d2)
    print(f"   frecuencia del sistema: min = {f_coi.min():.3f} Hz, max = {f_coi.max():.3f} Hz")
    print(f"   RMS de dw12 desde 1,2 s: con BESS = {sn.rms(t1, sn.delta_w12(d1), 1.2):.6f} | "
          f"sin BESS = {sn.rms(t2, sn.delta_w12(d2), 1.2):.6f} pu")
finally:
    interfaz.restaurar_base()
    print("\nProyecto restaurado. BESS conectado:", interfaz.bess_conectado())