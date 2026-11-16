"""
Nombre del Módulo: diagnostico_te.py
Descripción: Script temporal que repite los escalones de la CREG 060 con el ajuste del agente, variando solo Kip o solo Kp del
    control de planta, para ver cual limita el tiempo de establecimiento de la reactiva.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import configuracion as cfg
from interfaz_pf import InterfazPF
from evaluar import ajustes_por_metodo, creg

VALORES = {"Ki": [2, 3, 4], "Kq": [0.06, 0.12, 0.21]} # El agente quedo en Ki 2 y Kq 0.21

if __name__ == "__main__":
    interfaz = InterfazPF()
    agente = ajustes_por_metodo()["agente"]
    try:
        for nombre, valores in VALORES.items():
            print(f"\nVariando {nombre}, con el ajuste del agente")
            for valor in valores:
                for _, f in creg(interfaz, {**agente, nombre: valor}).iterrows():
                    if f["error"]:
                        print(f"   Con {nombre} de {valor} el escalon de {f['escalon']} no se pudo simular ({f['error']})")
                    else:
                        print(f"   Con {nombre} de {valor} y el escalon de {f['escalon']} la reactiva responde en {f['q_tr']:.2f} s y se "
                              f"establece en {f['q_te']:.2f} s, la tension se establece en {f['v_te']:.2f} s")
    finally:
        interfaz.restaurar_base()