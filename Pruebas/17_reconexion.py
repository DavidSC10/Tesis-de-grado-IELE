"""
17_reconexion.py
1) Desconecta el BESS (solo el transformador) y muestra los mensajes de PowerFactory al inicializar.
2) Revisa si la reconexion funciona despues de unas condiciones iniciales fallidas.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica"))
from interfaz_pf import InterfazPF

i = InterfazPF()


def estado():
    return f"convertidor = {i.convertidor.outserv} | trafo = {i.trafo_bess.outserv}"


def mensajes(ventana):
    for linea in ventana.GetContent():
        texto = str(linea)
        if any(p in texto.lower() for p in ("err", "advertencia", "warning")):
            print("      PF:", texto[:220])


print("Al iniciar:              ", estado())
i.restaurar_base()
print("Tras restaurar_base:     ", estado())

# 1) Sin BESS
i.conectar_bess(False)
i.preparar_escenario("Line13", 0.100)
print("Tras desconectar:        ", estado())
ventana = i.app.GetOutputWindow()
ventana.Clear()
print("Sin BESS -> condiciones iniciales:", i.iniciar())
mensajes(ventana)

# 2) Reconexion despues del fallo
i.conectar_bess(True)
print("Tras conectar_bess(True):", estado())
ventana.Clear()
print("Con BESS -> condiciones iniciales:", i.iniciar())
mensajes(ventana)
print("Al final:                ", estado(), "| bess_conectado():", i.bess_conectado())