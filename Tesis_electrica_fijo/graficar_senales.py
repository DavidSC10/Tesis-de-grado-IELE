"""
Nombre del Módulo: graficar_senales.py
Descripción: Archivo que grafica las senales exportadas por exportar_senales, con la misma estructura de las graficas de la tesis de
    electronica. Parte 1 es el agente entrenado con 4 lineas frente a la linea base, parte 2 es el agente actuando con 6 lineas
    y Optuna frente a la linea base, y aparte Line5 con 150 ms con los dos agentes.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import configuracion as cfg

CARPETA = cfg.CARPETA_RESULTADOS / "senales"
CARPETA_FIG = cfg.CARPETA_RESULTADOS / "figuras"
LINEAS = cfg.LINEAS_ENTRENAMIENTO + cfg.LINEAS_PRUEBA
H = {"Gen1": 6.5, "Gen2": 6.5, "Gen3": 6.175} # Inercias del caso de Kundur [s], Gen4 esta fuera de servicio
AREA_1, AREA_2 = ["Gen1", "Gen2"], ["Gen3"]
T_FALLA = 1
Q_LIMITE = 0.33*cfg.S_BASE_PARQUE # Limite de la reactiva del control de planta [Mvar]
NOMBRES = {"linea_base": "Línea base (ajuste a mano)", "agente_4_lineas": "Agente entrenado con 4 líneas",
           "agente_actuando": "Agente actuando con 6 líneas", "optuna_6_lineas": "Optuna con 6 líneas"}
COLORES = {"linea_base": "tab:orange", "agente_4_lineas": "tab:blue", "agente_actuando": "tab:green", "optuna_6_lineas": "tab:purple"}
GRUPOS = {"parte_1": ["linea_base", "agente_4_lineas"], "parte_2": ["linea_base", "agente_actuando", "optuna_6_lineas"]}
NOMBRES_LINEAS = {"Line13": "MID POINT-LOAD B", "Line11": "LOAD A-MID POINT", "Line3": "G4-G3", "Line5": "G2-LOAD A", "Line8": "LOAD B-G4", "Line1": "G1-G2"}

def leer(metodo, caso):
    "Funcion que lee las senales de un caso, o devuelve None si no existe"
    archivo = CARPETA / metodo / f"{caso}.csv"
    if not archivo.exists():
        print(f"No esta el caso {caso} de {metodo}")
        return None
    return pd.read_csv(archivo, sep=";", decimal=",")

def promedio(d, gens):
    "Funcion que devuelve la velocidad promedio de unos generadores pesada por su inercia"
    return sum(H[g]*d[f"vel_{g}"] for g in gens)/sum(H[g] for g in gens)

def derivadas(d):
    "Funcion que agrega las senales que se calculan a partir de las exportadas"
    d["dw12"] = promedio(d, AREA_1) - promedio(d, AREA_2)
    d["f_coi"] = 60*promedio(d, AREA_1 + AREA_2)
    d["q_mvar"] = d["qmeas"]*cfg.S_BASE_PARQUE
    d["p_mw"] = d["pmeas"]*cfg.S_BASE_PARQUE
    return d

def figura_falla(linea, ms, metodos, archivo, titulo):
    "Funcion que hace la figura de una falla con la diferencia de velocidad, la frecuencia, la tension, la reactiva y la activa"
    fig, ejes = plt.subplots(5, 1, figsize=(6.4, 10.5), sharex=True)
    columnas = ("dw12", "f_coi", "v_barra", "q_mvar", "p_mw")
    for metodo in metodos:
        d = leer(metodo, f"{linea}_{ms}ms")
        if d is None:
            continue
        d = derivadas(d)
        for eje, col in zip(ejes, columnas):
            eje.plot(d["t"], d[col], color=COLORES[metodo], label=NOMBRES[metodo], lw=1.3, ls="--" if metodo == "optuna_6_lineas" else "-")
    for eje in ejes:
        eje.axvline(T_FALLA, color="0.7", lw=1)
        eje.grid(alpha=0.3)
    ejes[0].axhline(0, color="k", lw=0.8)
    for limite in (59.8, 60.2):
        ejes[1].axhline(limite, color="k", ls="--", lw=0.8)
    ejes[2].axhline(0.8, color="k", ls="--", lw=0.8)
    ejes[2].axvline(T_FALLA + ms/1000 + 0.7, color="k", ls=":", lw=0.8) # 700 ms despues del despeje
    for limite in (-Q_LIMITE, Q_LIMITE):
        ejes[3].axhline(limite, color="k", ls="--", lw=0.8)
    etiquetas = ("Diferencia de velocidad\nentre áreas [pu]", "Frecuencia del centro\nde inercia [Hz]", "Tensión en el punto\nde conexión [pu]",
                 "Potencia reactiva\ndel parque [Mvar]", "Potencia activa\ndel parque [MW]")
    for eje, etiqueta in zip(ejes, etiquetas):
        eje.set_ylabel(etiqueta)
    ejes[0].set_title(titulo)
    ejes[0].legend(fontsize=8, loc="upper right")
    ejes[-1].set_xlabel("Tiempo [s]")
    ejes[-1].set_xlim(0, cfg.T_FIN)
    fig.align_ylabels(ejes)
    fig.tight_layout()
    fig.savefig(archivo, dpi=200)
    plt.close(fig)

def figura_escalones(metodos, archivo):
    "Funcion que hace la figura de los escalones de la CREG 060 con la reactiva y la tension"
    fig, ejes = plt.subplots(2, len(cfg.ESCALONES_CREG), figsize=(10, 6), sharex=True, squeeze=False)
    for j, paso in enumerate(cfg.ESCALONES_CREG):
        for metodo in metodos:
            d = leer(metodo, f"escalon_{paso}")
            if d is None:
                continue
            q = -d["q_poi"] # Reactiva que entrega el parque al POI
            estilo = "--" if metodo == "optuna_6_lineas" else "-" # Optuna punteado porque se superpone con el agente 6
            ejes[0][j].plot(d["t"], q - q.iloc[0], color=COLORES[metodo], label=NOMBRES[metodo], lw=1.3, ls=estilo)
            ejes[1][j].plot(d["t"], d["vmeas"] - d["vmeas"].iloc[0], color=COLORES[metodo], lw=1.3, ls=estilo)
        for eje in ejes[:, j]:
            eje.axvline(cfg.T_ESCALON, color="0.7", lw=1)
            eje.axvline(cfg.T_ESCALON + 10, color="k", ls=":", lw=0.8) # Los 10 s de la CREG 060
            eje.grid(alpha=0.3)
        ejes[0][j].set_title(f"Escalón de {paso:+g} pu en la consigna de tensión")
        ejes[1][j].set_xlabel("Tiempo [s]")
    ejes[0][0].set_ylabel("Cambio de la reactiva\nen el POI [Mvar]")
    ejes[1][0].set_ylabel("Cambio de la tensión\nmedida [pu]")
    ejes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(archivo, dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    for parte, metodos in GRUPOS.items():
        (CARPETA_FIG / parte).mkdir(parents=True, exist_ok=True)
        for linea in LINEAS:
            for ms in (100, 150):
                titulo = f"Falla en {NOMBRES_LINEAS[linea]} despejada en {ms} ms"
                if parte == "parte_1" and linea in cfg.LINEAS_PRUEBA:
                    titulo += "\n(línea no vista en el entrenamiento)"
                figura_falla(linea, ms, metodos, CARPETA_FIG / parte / f"{linea}_{ms}ms.png", titulo)
        figura_escalones(metodos, CARPETA_FIG / parte / "escalones_creg.png")
    figura_falla("Line5", 150, ["agente_4_lineas", "agente_actuando"], CARPETA_FIG / "line5_150ms_agentes.png",
                 "Falla en Line5 despejada en 150 ms")
    print(f"Las figuras de senales quedaron en {CARPETA_FIG}")