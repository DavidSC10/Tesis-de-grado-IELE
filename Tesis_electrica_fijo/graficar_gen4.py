"""
Nombre del Módulo: graficar_gen4.py
Descripción: Archivo que grafica el agente actuando con 6 lineas frente al caso original de Kundur con Gen4 sincrono sin PSS, en las
    6 lineas con 100 y 150 ms, con el angulo y la velocidad entre areas, la frecuencia y la tension.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import configuracion as cfg

CARPETA = cfg.CARPETA_RESULTADOS / "senales"
CARPETA_FIG = cfg.CARPETA_RESULTADOS / "figuras" / "gen4_pss"
LINEAS = cfg.LINEAS_ENTRENAMIENTO + cfg.LINEAS_PRUEBA
H = {**cfg.INERCIAS_H, "Gen4": cfg.INERCIAS_H["Gen3"]} # En Kundur Gen3 y Gen4 tienen la misma H
CASOS = {"agente_actuando": ("Agente 6 (parque con VSM, sin PSS)", "tab:green"), "gen4_sincrono_pss": ("Gen4 síncrono con PSS", "k")}
T_FALLA = 1
NOMBRES_LINEAS = {"Line13": "MID POINT-LOAD B", "Line11": "LOAD A-MID POINT", "Line3": "G4-G3", "Line5": "G2-LOAD A", "Line8": "LOAD B-G4", "Line1": "G1-G2"}

def promedio(d, gens, prefijo):
    "Funcion que promedia una senal de los generadores que esten en el caso, pesada por su inercia"
    gens = [g for g in gens if f"{prefijo}_{g}" in d]
    return sum(H[g]*d[f"{prefijo}_{g}"] for g in gens)/sum(H[g] for g in gens)

def derivadas(d):
    "Funcion que calcula el angulo y la velocidad entre areas y la frecuencia del centro de inercia"
    area_2 = cfg.AREA_2 + ["Gen4"] # Gen4 solo existe en el caso sincrono, en el otro se ignora
    d["ang12"] = promedio(d, cfg.AREA_1, "ang") - promedio(d, area_2, "ang")
    d["dw12"] = promedio(d, cfg.AREA_1, "vel") - promedio(d, area_2, "vel")
    d["f_coi"] = cfg.F_NOMINAL*promedio(d, cfg.GENERADORES + ["Gen4"], "vel")
    return d

def figura(linea, ms):
    "Funcion que hace la figura de una falla con los dos casos"
    fig, ejes = plt.subplots(4, 1, figsize=(6.4, 9), sharex=True)
    hay = False
    for caso, (nombre, color) in CASOS.items():
        archivo = CARPETA / caso / f"{linea}_{ms}ms.csv"
        if not archivo.exists():
            print(f"Falta {linea} con {ms} ms de {caso}")
            continue
        d = derivadas(pd.read_csv(archivo, sep=";", decimal=","))
        for eje, col in zip(ejes, ("ang12", "dw12", "f_coi", "v_barra")):
            eje.plot(d["t"], d[col], color=color, label=nombre, lw=1.3)
        hay = True
    if not hay:
        plt.close(fig)
        return
    for eje in ejes:
        eje.axvline(T_FALLA, color="0.7", lw=1)
        eje.grid(alpha=0.3)
    ejes[1].axhline(0, color="k", lw=0.8)
    for limite in (cfg.F_NOMINAL - 0.2, cfg.F_NOMINAL + 0.2):
        ejes[2].axhline(limite, color="k", ls="--", lw=0.8)
    ejes[3].axhline(0.8, color="k", ls="--", lw=0.8)
    ejes[3].axvline(T_FALLA + ms/1000 + 0.7, color="k", ls=":", lw=0.8) # 700 ms despues del despeje
    etiquetas = ("Diferencia de ángulo\nentre áreas [°]", "Diferencia de velocidad\nentre áreas [pu]",
                 "Frecuencia del centro\nde inercia [Hz]", "Tensión en el punto\nde conexión [pu]")
    for eje, etiqueta in zip(ejes, etiquetas):
        eje.set_ylabel(etiqueta)
    ejes[0].set_title(f"Falla en {NOMBRES_LINEAS[linea]} despejada en {ms} ms")
    ejes[0].legend(fontsize=8, loc="upper right")
    ejes[-1].set_xlabel("Tiempo [s]")
    ejes[-1].set_xlim(0, cfg.T_FIN)
    fig.align_ylabels(ejes)
    fig.tight_layout()
    fig.savefig(CARPETA_FIG / f"{linea}_{ms}ms.png", dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    CARPETA_FIG.mkdir(parents=True, exist_ok=True)
    print(f"El angulo de los generadores se lee con la variable {cfg.VAR_ANGULO_GEN}")
    for linea in LINEAS:
        for ms in (100, 150):
            figura(linea, ms)
    print(f"Las figuras quedaron en {CARPETA_FIG}")