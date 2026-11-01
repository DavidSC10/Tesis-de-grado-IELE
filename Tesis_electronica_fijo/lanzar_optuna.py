"""
Nombre del Módulo: lanzar_optuna.py
Descripción: Archivo que corre las busquedas de Optuna por trozos, cada uno en un proceso nuevo de Python, para que la memoria
    que acumula PowerFactory se libere al cerrarse cada proceso. Con ORACULO = True busca con las 6 lineas y guarda en la
    subcarpeta optuna_oraculo.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
import math
import subprocess
from pathlib import Path
import configuracion as cfg
from barrido import N_INTENTOS_FIJO

TAMANOS = [50, 100, 150, 200, 250, 350, 400, 450, 550, 650, 700, 750, 850, 950] # Los que ya tienen su ajuste se saltan
ORACULO = False # True para buscar con las 6 lineas, solo como referencia
INTENTOS_POR_TROZO = 40
BARRIDO = Path(__file__).resolve().parent / "barrido.py"

def archivo_final(tamano):
    "Funcion que devuelve el archivo que indica que la busqueda de un tamano termino"
    carpeta = cfg.carpeta_tamano(tamano) / "optuna_oraculo" if ORACULO else cfg.carpeta_tamano(tamano)
    return carpeta / "ajuste_fijo_optuna.json"

for tamano in TAMANOS:
    if archivo_final(tamano).exists():
        print(f"{tamano} MVA ya tiene su ajuste fijo")
        continue
    max_trozos = math.ceil(N_INTENTOS_FIJO/INTENTOS_POR_TROZO) + 3 # Limite de seguridad
    argumentos = [sys.executable, "-u", str(BARRIDO), str(tamano), str(INTENTOS_POR_TROZO)]
    if ORACULO:
        argumentos.append("oraculo")
    for _ in range(max_trozos):
        proceso = subprocess.run(argumentos, cwd=BARRIDO.parent)
        if proceso.returncode != 0:
            sys.exit(f"\nEl trozo de {tamano} MVA termino con el codigo {proceso.returncode}, lo hecho queda guardado y se puede relanzar")
        if archivo_final(tamano).exists():
            break
    else:
        sys.exit(f"\n{tamano} MVA no termino despues de {max_trozos} trozos")

print("\nTodas las busquedas terminaron")