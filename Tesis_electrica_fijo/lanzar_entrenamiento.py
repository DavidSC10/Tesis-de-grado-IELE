"""
Nombre del Módulo: lanzar_entrenamiento.py
Descripción: Archivo que entrena el agente con un bloque por proceso, donde cada proceso nuevo de Python hace un bloque y se
    cierra para que la memoria que acumula PowerFactory se libere. Sin argumentos usa la configuracion, y para una prueba corta
    se corre como lanzar_entrenamiento.py semilla episodios por_bloque iniciales.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import sys
import json
import subprocess
from pathlib import Path
import configuracion as cfg

SEMILLA = int(sys.argv[1]) if len(sys.argv) >= 2 else cfg.SEMILLA_AGENTE
EPISODIOS = int(sys.argv[2]) if len(sys.argv) >= 3 else cfg.EPISODIOS
POR_BLOQUE = int(sys.argv[3]) if len(sys.argv) >= 4 else cfg.EPISODIOS_POR_BLOQUE
INICIALES = int(sys.argv[4]) if len(sys.argv) >= 5 else cfg.EPISODIOS_INICIALES
ENTRENAR = Path(__file__).resolve().parent / "entrenar.py"
CARPETA = cfg.CARPETA_RESULTADOS / "agente" / f"semilla_{SEMILLA}"

max_procesos = EPISODIOS//POR_BLOQUE + 3 # Limite de seguridad
for _ in range(max_procesos):
    if (CARPETA / "resumen.json").exists():
        break
    argumentos = [sys.executable, "-u", str(ENTRENAR), str(SEMILLA), "1", str(EPISODIOS), str(POR_BLOQUE), str(INICIALES)]
    proceso = subprocess.run(argumentos, cwd=ENTRENAR.parent)
    if proceso.returncode != 0:
        sys.exit(f"\nEl bloque termino con el codigo {proceso.returncode}, lo hecho queda guardado y se puede relanzar")
else:
    sys.exit(f"\nEl entrenamiento no termino despues de {max_procesos} procesos")

with open(CARPETA / "resumen.json", encoding="utf-8") as f:
    r = json.load(f)
print(f"\nEntrenamiento terminado, mejor bloque {r['mejor_bloque']} con nota {r['mejor_nota']:.4f}")