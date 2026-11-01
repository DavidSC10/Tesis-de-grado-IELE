"""
Nombre del Módulo: lanzar_entrenamiento.py
Descripción: Archivo que entrena el agente fijo con un bloque por proceso, donde cada proceso nuevo de Python hace un bloque y se
    cierra para que la memoria que acumula PowerFactory se libere. Sin argumentos usa la configuracion, y para una prueba corta
    se corre como lanzar_entrenamiento.py semilla episodios examen_cada.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
import json
import subprocess
from pathlib import Path
import configuracion as cfg

SEMILLA = int(sys.argv[1]) if len(sys.argv) >= 2 else cfg.SEMILLAS[0]
EPISODIOS = int(sys.argv[2]) if len(sys.argv) >= 3 else cfg.EPISODIOS_FIJO
EXAMEN_CADA = int(sys.argv[3]) if len(sys.argv) >= 4 else cfg.EXAMEN_CADA_FIJO
ENTRENAR = Path(__file__).resolve().parent / "entrenar_fijo.py"
CARPETA = cfg.CARPETA_RESULTADOS / "agente_fijo" / f"semilla_{SEMILLA}"

max_procesos = EPISODIOS//EXAMEN_CADA + 3 # Limite de seguridad
for _ in range(max_procesos):
    if (CARPETA / "resumen.json").exists():
        break
    proceso = subprocess.run([sys.executable, "-u", str(ENTRENAR), str(SEMILLA), "1", str(EPISODIOS), str(EXAMEN_CADA)], cwd=ENTRENAR.parent)
    if proceso.returncode != 0:
        sys.exit(f"\nEl bloque termino con el codigo {proceso.returncode}, lo hecho queda guardado y se puede relanzar")
else:
    sys.exit(f"\nEl entrenamiento no termino despues de {max_procesos} procesos")

with open(CARPETA / "resumen.json", encoding="utf-8") as f:
    r = json.load(f)
print(f"\nEntrenamiento terminado, mejor bloque {r['mejor_bloque']} con nota {r['mejor_nota']:.4f}")