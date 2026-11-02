"""
Nombre del Módulo: lanzar_optuna.py
Descripción: Archivo que corre la busqueda de Optuna por trozos, cada uno en un proceso nuevo de Python, para que la memoria
    que acumula PowerFactory se libere al cerrarse cada proceso.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import sys
import math
import subprocess
from pathlib import Path
from barrido import N_INTENTOS, ARCHIVO_AJUSTE

INTENTOS_POR_TROZO = 40
BARRIDO = Path(__file__).resolve().parent / "barrido.py"

if ARCHIVO_AJUSTE.exists():
    sys.exit("La busqueda de Optuna ya tiene su ajuste")
max_trozos = math.ceil(N_INTENTOS/INTENTOS_POR_TROZO) + 3 # Limite de seguridad
for _ in range(max_trozos):
    proceso = subprocess.run([sys.executable, "-u", str(BARRIDO), str(INTENTOS_POR_TROZO)], cwd=BARRIDO.parent)
    if proceso.returncode != 0:
        sys.exit(f"\nEl trozo termino con el codigo {proceso.returncode}, lo hecho queda guardado y se puede relanzar")
    if ARCHIVO_AJUSTE.exists():
        break
else:
    sys.exit(f"\nLa busqueda no termino despues de {max_trozos} trozos")
print("\nLa busqueda de Optuna termino")