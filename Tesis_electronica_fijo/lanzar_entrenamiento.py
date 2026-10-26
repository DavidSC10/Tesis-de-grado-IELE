"""
lanzar_entrenamiento.py
Entrena el agente fijo un bloque por proceso: cada proceso nuevo de Python hace un bloque y se cierra,
para que la memoria que acumula PowerFactory se libere. Para el usuario se ve igual que antes.
Uso normal: sin argumentos. Prueba corta: lanzar_entrenamiento.py <semilla> <episodios> <examen_cada>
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

max_procesos = EPISODIOS // EXAMEN_CADA + 3                     # limite de seguridad
for _ in range(max_procesos):
    if (CARPETA / "resumen.json").exists():
        break
    proceso = subprocess.run([sys.executable, str(ENTRENAR), str(SEMILLA), "1", str(EPISODIOS), str(EXAMEN_CADA)],
                             cwd=ENTRENAR.parent)
    if proceso.returncode != 0:
        sys.exit(f"\nERROR: el bloque termino con codigo {proceso.returncode}. Se detiene el lanzador "
                 f"(lo hecho esta guardado; se puede relanzar y continuara).")
else:
    sys.exit(f"\nERROR: el entrenamiento no termino despues de {max_procesos} procesos. Revisar.")

with open(CARPETA / "resumen.json", encoding="utf-8") as f:
    r = json.load(f)
print(f"\nEntrenamiento terminado: mejor bloque = {r['mejor_bloque']}, mejor nota = {r['mejor_nota']:.4f}. "
      f"Proyecto restaurado.")