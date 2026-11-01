"""
Nombre del Módulo: lanzar_evaluacion.py
Descripción: Archivo que corre la evaluacion y la tolerancia por partes, donde cada proceso hace como maximo SIMS_POR_PROCESO
    simulaciones y se cierra para liberar la memoria. Se repite hasta que exista evaluacion_completa.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
import subprocess
from pathlib import Path
import configuracion as cfg

SIMS_POR_PROCESO = 720
EVALUAR = Path(__file__).resolve().parent / "evaluar_fijo.py"
BANDERA = cfg.CARPETA_RESULTADOS / "evaluacion_fijo" / "evaluacion_completa.txt"

for _ in range(30): # Limite de seguridad
    if BANDERA.exists():
        break
    proceso = subprocess.run([sys.executable, "-u", str(EVALUAR), str(SIMS_POR_PROCESO)], cwd=EVALUAR.parent)
    if proceso.returncode != 0:
        sys.exit(f"\nLa parte termino con el codigo {proceso.returncode}, lo hecho queda guardado y se puede relanzar")
else:
    sys.exit("\nLa evaluacion no termino despues de 30 procesos")

print("\nEvaluacion terminada")