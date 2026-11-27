"""
Nombre del Módulo: respuesta_temporal.py
Descripción: Archivo que compara la respuesta del sistema sin BESS, con el ajuste a mano y con el ajuste del agente para el tamano
    recomendado, en las 6 lineas con despejes de 100 y 150 ms. Muestra la diferencia de velocidad entre areas, la frecuencia del
    centro de inercia, la tension en el punto de conexion y la potencia del BESS, y guarda una figura por escenario.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import sys
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import SAC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from entorno_fijo import C_DIV_INICIAL
from entrenar_fijo import carpeta_semilla_fijo, ajuste_del_agente
from evaluar_fijo import episodio_sin_bess, CARPETA

TAMANO = 190
DESPEJES = (0.1, 0.15)
NOMBRES = {"Line13": "MID POINT - LOAD B", "Line11": "LOAD A - MID POINT", "Line3": "G4 - G3", "Line5": "G2 - LOAD A",
           "Line8": "LOAD B - G4", "Line1": "G1 - G2"} # Barras que une cada linea, para que se entiendan las figuras
COLORES = {"Sin BESS": "0.45", "Ajuste a mano": "tab:orange", "Ajuste del agente": "tab:blue"}

#Agente elegido, ya que el tamano recomendado no esta en la evaluacion.
semilla = cfg.SEMILLAS[0]
with open(carpeta_semilla_fijo(semilla) / "resumen.json", encoding="utf-8") as f:
    elegido = json.load(f)["agente_elegido"]
modelo = SAC.load(carpeta_semilla_fijo(semilla) / elegido, device="cpu")
AJUSTE = ajuste_del_agente(modelo, TAMANO)
print(f"Ajuste del agente para {TAMANO} MVA: Ta = {AJUSTE['Ta']:.2f}, Dp = {AJUSTE['Dp']:.2f} y wc = {AJUSTE['wc']:.3f}\n")

def senales_caso(interfaz, linea, despeje, ajuste):
    "Funcion que simula una falla y devuelve las cuatro senales de la figura, o None si no hay datos"
    if ajuste is None:
        _, senales = episodio_sin_bess(interfaz, linea, despeje)
        if senales is None:
            return None
        t, datos = senales
        potencia = None
    else:
        referencias = cargar_normalizacion(TAMANO)["referencias_M"]
        r = ejecutar_episodio_fijo(interfaz, TAMANO, linea, despeje, ajuste, referencias, guardar_senales=True)
        if r.get("senales") is None:
            return None
        t, datos = r["senales"]
        potencia = sn.quitar_repetidos(t, datos["pmeas"]*TAMANO)
    return {"dw12": sn.quitar_repetidos(t, sn.delta_w12(datos)), "frecuencia": sn.quitar_repetidos(t, sn.frecuencia_coi(datos)),
            "tension": sn.quitar_repetidos(t, datos["v_barra"]), "potencia": potencia}

def dibujar(linea, despeje, resultados):
    "Funcion que arma la figura de cuatro paneles de un escenario y la guarda"
    fig, ejes = plt.subplots(4, 1, figsize=(7, 9), sharex=True)
    for nombre, res in resultados.items():
        if res is None:
            continue
        color = COLORES[nombre]
        ejes[0].plot(*res["dw12"], color=color, label=nombre)
        ejes[1].plot(*res["frecuencia"], color=color, label=nombre)
        ejes[2].plot(*res["tension"], color=color, label=nombre)
        if res["potencia"] is not None:
            ejes[3].plot(*res["potencia"], color=color, label=nombre)

    ejes[0].axhline(0, color="k", lw=0.6)
    ejes[0].set_ylabel("Diferencia de velocidad\nentre areas [pu]")
    ejes[1].axhline(cfg.F_NOMINAL + cfg.BANDA_F, color="k", ls="--", lw=0.8)
    ejes[1].axhline(cfg.F_NOMINAL - cfg.BANDA_F, color="k", ls="--", lw=0.8)
    ejes[1].set_ylabel("Frecuencia del centro\nde inercia [Hz]")
    ejes[2].axhline(cfg.LIMITE_V_POSFALLA, color="k", ls="--", lw=0.8)
    ejes[2].axvline(cfg.T_FALLA + despeje + cfg.T_V_POSFALLA, color="k", ls=":", lw=0.8)
    ejes[2].set_ylabel("Tension en el punto\nde conexion [pu]")
    ejes[3].axhline(0, color="k", lw=0.6)
    ejes[3].set_ylabel("Potencia del BESS [MW]")
    ejes[3].set_xlabel("Tiempo [s]")

    for eje in ejes:
        eje.axvline(cfg.T_FALLA, color="k", lw=0.6, alpha=0.4)
        eje.grid(alpha=0.3)
    ejes[0].set_xlim(0, cfg.T_FIN)
    ejes[0].legend(fontsize=8)
    ejes[0].set_title(f"Falla en {NOMBRES[linea]} despejada en {int(1000*despeje)} ms, con {TAMANO} MVA")
    fig.tight_layout()
    fig.savefig(CARPETA / f"respuesta_{linea}_{int(1000*despeje)}ms.png", dpi=200)
    plt.close(fig)

interfaz = InterfazPF()
guardadas = {}
try:
    cfg.C_DIV = C_DIV_INICIAL
    for linea in cfg.LINEAS_ENTRENAMIENTO + cfg.LINEAS_PRUEBA:
        for despeje in DESPEJES:
            print(f"{NOMBRES[linea]} con {int(1000*despeje)} ms")
            casos = {"Sin BESS": None, "Ajuste a mano": dict(cfg.PARAMETROS_BASE), "Ajuste del agente": AJUSTE}
            resultados = {}
            for nombre, ajuste in casos.items():
                res = senales_caso(interfaz, linea, despeje, ajuste)
                resultados[nombre] = res
                if res is None:
                    print(f"   {nombre} no entrego senales")
                else:
                    print(f"   {nombre}: diferencia de velocidad maxima de {np.max(np.abs(res['dw12'][1])):.5f} pu y tension minima "
                          f"de {np.min(res['tension'][1]):.3f} pu")
            guardadas[(linea, despeje)] = resultados
            dibujar(linea, despeje, resultados)
finally:
    interfaz.restaurar_base()

#Senales guardadas, para rehacer las figuras sin volver a simular.
for (linea, despeje), resultados in guardadas.items():
    datos = {}
    for nombre, res in resultados.items():
        if res is None:
            continue
        for senal, valores in res.items():
            if valores is not None:
                datos[f"{nombre}_{senal}_t"], datos[f"{nombre}_{senal}"] = valores
    np.savez_compressed(CARPETA / f"respuesta_{linea}_{int(1000*despeje)}ms.npz", **datos)