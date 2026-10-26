"""
25_prueba_entorno_fijo.py
Prueba del enfoque fijo: el episodio con parametros desde el inicio y el entorno EntornoFijo.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from entorno_fijo import EntornoFijo


def mostrar(titulo, R, detalle, verificada, interfaz):
    print(f"\n{titulo}")
    print(f"   R = {R:.4f} | accion verificada: {verificada} | tamano en PowerFactory: {interfaz.leer_tamano()}")
    for nombre in ("J_w", "J_rocof", "J_dw12", "penal_fuerte", "penal_moderada", "terminado"):
        if nombre in detalle:
            print(f"   {nombre:15s} = {detalle[nombre]}")


interfaz = InterfazPF()
try:
    # 1) El ajuste a mano con 950 MVA, Line13 y 100 ms (para comparar con R = -0.9447)
    r = ejecutar_episodio_fijo(interfaz, 950, "Line13", 0.100, dict(cfg.PARAMETROS_BASE),
                               cargar_normalizacion(950)["referencias_M"], verificar=True)
    mostrar("1) Ajuste a mano, 950 MVA, Line13, 100 ms (referencia: R = -0.9447)",
            r["R"], r["detalle"], r.get("accion_verificada"), interfaz)
    print(f"   despeje detectado: {r['deteccion']['t_despeje']:.3f} s | parametros efectivos: {r['parametros_efectivos']}")

    # 2) El entorno: tres escenarios sorteados (el estado debe depender solo del tamano)
    entorno = EntornoFijo(interfaz, semilla=0, verificar_cada=1)
    print("\n2) Escenarios sorteados:")
    for _ in range(3):
        estado, info = entorno.reset()
        print(f"   estado = {estado} | escenario (oculto al agente) = {info['escenario']}")

    # 3) El entorno con escenarios indicados y una accion cualquiera, verificada
    accion = np.array([0.0, 0.5, -0.5], dtype=np.float32)
    for escenario in ({"tamano": 300, "linea": "Line3", "despeje": 0.090},
                      {"tamano": 900, "linea": "Line1", "despeje": 0.150}):
        estado, _ = entorno.reset(options=escenario)
        _, R, terminado, truncado, info = entorno.step(accion)
        mostrar(f"3) {escenario} | estado = {estado} | parametros = {info['parametros']}",
                R, info["detalle"], info["verificada"], interfaz)
        print(f"   terminated = {terminado}, truncated = {truncado}, error = '{info['error']}'")
finally:
    interfaz.restaurar_base()
    print("\nProyecto restaurado. Tamano:", interfaz.leer_tamano())