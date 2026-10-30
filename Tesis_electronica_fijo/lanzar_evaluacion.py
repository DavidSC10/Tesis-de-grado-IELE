"""
lanzar_evaluacion.py
Corre la evaluacion y la tolerancia por partes: cada proceso hace como maximo SIMS_POR_PROCESO simulaciones
y se cierra (libera la memoria). Repite hasta que exista evaluacion_completa.txt.
"""
import sys
import subprocess
from pathlib import Path
import configuracion as cfg

SIMS_POR_PROCESO = 720
EVALUAR = Path(__file__).resolve().parent / "evaluar_fijo.py"
BANDERA = cfg.CARPETA_RESULTADOS / "evaluacion_fijo" / "evaluacion_completa.txt"

for _ in range(30):                                              # limite de seguridad (harian falta ~6-7)
    if BANDERA.exists():
        break
    proceso = subprocess.run([sys.executable, "-u", str(EVALUAR), str(SIMS_POR_PROCESO)], cwd=EVALUAR.parent)
    if proceso.returncode != 0:
        sys.exit(f"\nERROR: la parte termino con codigo {proceso.returncode}. Se detiene "
                 f"(lo hecho esta guardado; se puede relanzar y continuara).")
else:
    sys.exit("\nERROR: la evaluacion no termino despues de 30 procesos. Revisar.")

print("\nEvaluacion terminada. Proyecto restaurado.")