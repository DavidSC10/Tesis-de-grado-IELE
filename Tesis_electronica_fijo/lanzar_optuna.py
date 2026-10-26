"""
lanzar_optuna.py
Corre las busquedas de Optuna por trozos, cada uno en un proceso nuevo de Python, para que la memoria
que acumula PowerFactory se libere al cerrarse cada proceso. Para el usuario se ve igual que antes.
"""
import sys
import math
import subprocess
from pathlib import Path
import configuracion as cfg
from barrido import N_INTENTOS_FIJO

TAMANOS = [50, 100]   # los que tengan su ajuste_fijo_optuna.json se saltan
INTENTOS_POR_TROZO = 40
BARRIDO = Path(__file__).resolve().parent / "barrido.py"

for tamano in TAMANOS:
    if (cfg.carpeta_tamano(tamano) / "ajuste_fijo_optuna.json").exists():
        print(f"\n{tamano} MVA: ya tiene su ajuste fijo, se salta")
        continue
    max_trozos = math.ceil(N_INTENTOS_FIJO / INTENTOS_POR_TROZO) + 3     # limite de seguridad
    for _ in range(max_trozos):
        proceso = subprocess.run([sys.executable, str(BARRIDO), str(tamano), str(INTENTOS_POR_TROZO)],
                                 cwd=BARRIDO.parent)
        if proceso.returncode != 0:
            sys.exit(f"\nERROR: el trozo de {tamano} MVA termino con codigo {proceso.returncode}. "
                     f"Se detiene el lanzador (lo hecho esta guardado; se puede relanzar).")
        if (cfg.carpeta_tamano(tamano) / "ajuste_fijo_optuna.json").exists():
            break
    else:
        sys.exit(f"\nERROR: {tamano} MVA no termino despues de {max_trozos} trozos. Revisar.")

print("\nTodas las busquedas terminaron. Proyecto restaurado.")