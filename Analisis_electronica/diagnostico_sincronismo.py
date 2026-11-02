"""
Nombre del Módulo: diagnostico_sincronismo.py
Descripción: Archivo que analiza por que se pierde el sincronismo con 150 ms en Line1 y Line5. Primero compara la separacion angular
    maxima entre los generadores y la potencia del BESS sin BESS, con el agente de 400 a 550 MVA y con Optuna directo de 550 MVA, y
    despues prueba el agente de 550 MVA en Line1 cambiando solo Ta. Guarda una figura en evaluacion_fijo/diagnostico_sincronismo.png.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from entorno_fijo import C_DIV_INICIAL
from evaluar_fijo import ajustes_por_metodo, episodio_sin_bess, CARPETA

DESPEJE = cfg.DESPEJE_ROBUSTEZ_FIJO

def separacion(t, datos):
    "Funcion que calcula la separacion angular maxima entre los generadores en el tiempo, en las mismas unidades de la terminacion"
    angulos = np.array([sn.quitar_repetidos(t, datos[f"ang_{g}"])[1] for g in cfg.GENERADORES])
    t_u = sn.quitar_repetidos(t, datos[f"ang_{cfg.GENERADORES[0]}"])[0]
    return t_u, angulos.max(axis=0) - angulos.min(axis=0)

def simular_caso(interfaz, tamano, linea, ajuste):
    "Funcion que simula una falla con 150 ms. Devuelve el tiempo, la separacion, y el tiempo y la potencia del BESS"
    if ajuste is None:
        m, senales = episodio_sin_bess(interfaz, linea, DESPEJE)
        if senales is None:
            return None
        t, datos = senales
    else:
        referencias = cargar_normalizacion(tamano)["referencias_M"]
        r = ejecutar_episodio_fijo(interfaz, tamano, linea, DESPEJE, ajuste, referencias, guardar_senales=True)
        if r.get("senales") is None:
            return None
        t, datos = r["senales"]
    t_s, sep = separacion(t, datos)
    t_p, p = sn.quitar_repetidos(t, datos["pmeas"]) if (ajuste is not None and "pmeas" in datos) else (None, None)
    return t_s, sep, t_p, p

def resumen(nombre, res):
    "Funcion que muestra el pico de la primera oscilacion, el maximo y si se pierde el sincronismo"
    if res is None:
        print(f"   {nombre}: sin senales por un error en la simulacion")
        return
    t_s, sep, _, _ = res
    primera = sep[(t_s >= cfg.T_FALLA) & (t_s <= cfg.T_FALLA + 2)].max()
    cruces = t_s[sep > cfg.ANGULO_MAX]
    texto = f"pierde el sincronismo en {cruces[0]:.2f} s" if len(cruces) else "sobrevive"
    print(f"   {nombre}: primera oscilacion de {primera:.1f}, maximo de {sep.max():.1f}, {texto}")

ajustes = ajustes_por_metodo()
agente = next(v for k, v in ajustes.items() if k.startswith("agente"))
optuna = ajustes["optuna_directo"]

casos_A = ([("Sin BESS", None, None)]
           + [(f"Agente {s} MVA ({agente[s]['Ta']:.1f}; {agente[s]['Dp']:.1f}; {agente[s]['wc']:.2f})", s, agente[s]) for s in (400, 450, 500, 550)]
           + [(f"Optuna 550 MVA ({optuna[550]['Ta']:.1f}; {optuna[550]['Dp']:.1f}; {optuna[550]['wc']:.2f})", 550, optuna[550])])
casos_B = [(f"Agente 550 MVA con Ta = {ta}", 550, {**agente[550], "Ta": float(ta)}) for ta in (8, 10, 12, 14)]

interfaz = InterfazPF()
resultados = {}
try:
    cfg.C_DIV = C_DIV_INICIAL
    for linea in ("Line1", "Line5"):
        print(f"\n{linea} con {int(1000*DESPEJE)} ms")
        for nombre, tamano, ajuste in casos_A:
            res = simular_caso(interfaz, tamano, linea, ajuste)
            resultados[(linea, nombre)] = res
            resumen(nombre, res)
    print(f"\nLine1 con {int(1000*DESPEJE)} ms, agente de 550 MVA cambiando solo Ta")
    for nombre, tamano, ajuste in casos_B:
        res = simular_caso(interfaz, tamano, "Line1", ajuste)
        resultados[("Line1", nombre)] = res
        resumen(nombre, res)
finally:
    interfaz.restaurar_base()

#Separacion angular arriba y potencia del BESS abajo, con el mismo color para cada caso.
colores = plt.rcParams["axes.prop_cycle"].by_key()["color"]
fig, ejes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
for col, linea in enumerate(("Line1", "Line5")):
    for k, (nombre, _, _) in enumerate(casos_A):
        res = resultados.get((linea, nombre))
        if res is None:
            continue
        t_s, sep, t_p, p = res
        ejes[0, col].plot(t_s, sep, color=colores[k], label=nombre)
        if t_p is not None:
            ejes[1, col].plot(t_p, p, color=colores[k], label=nombre)
    ejes[0, col].axhline(cfg.ANGULO_MAX, color="k", ls="--", lw=1)
    ejes[0, col].set_title(f"{linea}, {int(1000*DESPEJE)} ms")
    ejes[0, col].set_ylabel("Separacion angular maxima [grados]")
    ejes[1, col].set_ylabel("Potencia del BESS [pu]")
    ejes[1, col].set_xlabel("Tiempo [s]")
    ejes[0, col].set_xlim(0.5, 10)
ejes[0, 0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(CARPETA / "diagnostico_sincronismo.png", dpi=150)