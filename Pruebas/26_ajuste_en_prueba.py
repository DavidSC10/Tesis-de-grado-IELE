"""
26_ajuste_en_prueba.py
El mejor ajuste fijo de Optuna con 550 MVA, probado en las lineas de prueba (Line8 y Line5),
que no se usaron en la busqueda. Sirve para decidir si el umbral de 7,95 % deja margen suficiente.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from barrido import cumple_zeta

TAMANO = 950
carpeta = cfg.carpeta_tamano(TAMANO)
with open(carpeta / "ajuste_fijo_optuna.json", encoding="utf-8") as f:
    parametros = json.load(f)["parametros"]
with open(carpeta / "c_div_fijo.json", encoding="utf-8") as f:
    cfg.C_DIV = json.load(f)["c_div"]
referencias = cargar_normalizacion(TAMANO)["referencias_M"]
print(f"Ajuste probado ({TAMANO} MVA): {parametros}\n")
print(f"{'linea':6s} {'despeje':>7s} | {'R':>8s} | {'zeta':>6s} {'cumple':>6s} | {'RoCoF max':>9s} | {'V 700 ms':>8s} | sincronismo")

interfaz = InterfazPF()
try:
    for linea in cfg.LINEAS_ENTRENAMIENTO:
        r = ejecutar_episodio_fijo(interfaz, TAMANO, linea, cfg.DESPEJE_ROBUSTEZ_FIJO, parametros, referencias)
        if r["error"] or r["divergio"]:
            print(f"{linea:6s} 150 ms | error: {r['error'] or 'divergencia'}")
            continue
        term = r["terminacion"]
        estado = (f"TERMINA por {term['causa']} en t = {term['instante']:.2f} s" if term["terminado"]
                  else "sobrevive")
        print(f"{linea:6s} 150 ms | {estado} | f = {term['f_min']:.3f} a {term['f_max']:.3f} Hz | "
              f"angulo max = {term['dif_angulo_max']:.1f} grados")
finally:
    interfaz.restaurar_base()
    print("\nProyecto restaurado.")