"""
lanzar_optuna.py
Corre las busquedas de Optuna por trozos, cada uno en un proceso nuevo de Python, para que la memoria
que acumula PowerFactory se libere al cerrarse cada proceso. Con ORACULO = True busca con las 6 lineas
(referencia) y guarda en la subcarpeta optuna_oraculo.
"""
import sys
import math
import subprocess
from pathlib import Path
import configuracion as cfg
from barrido import N_INTENTOS_FIJO

TAMANOS = [200]          # los que tengan su ajuste_fijo_optuna.json se saltan
ORACULO = False          # True: busqueda con las 6 lineas (solo referencia)
INTENTOS_POR_TROZO = 40
BARRIDO = Path(__file__).resolve().parent / "barrido.py"


def archivo_final(tamano):
    carpeta = cfg.carpeta_tamano(tamano) / "optuna_oraculo" if ORACULO else cfg.carpeta_tamano(tamano)
    return carpeta / "ajuste_fijo_optuna.json"


for tamano in TAMANOS:
    if archivo_final(tamano).exists():
        print(f"\n{tamano} MVA: ya tiene su ajuste fijo, se salta")
        continue
    max_trozos = math.ceil(N_INTENTOS_FIJO / INTENTOS_POR_TROZO) + 3     # limite de seguridad
    argumentos = [sys.executable, "-u", str(BARRIDO), str(tamano), str(INTENTOS_POR_TROZO)]
    if ORACULO:
        argumentos.append("oraculo")
    for _ in range(max_trozos):
        proceso = subprocess.run(argumentos, cwd=BARRIDO.parent)
        if proceso.returncode != 0:
            sys.exit(f"\nERROR: el trozo de {tamano} MVA termino con codigo {proceso.returncode}. "
                     f"Se detiene el lanzador (lo hecho esta guardado; se puede relanzar).")
        if archivo_final(tamano).exists():
            break
    else:
        sys.exit(f"\nERROR: {tamano} MVA no termino despues de {max_trozos} trozos. Revisar.")

print("\nTodas las busquedas terminaron. Proyecto restaurado.")