"""
Nombre del Módulo: graficar_line11.py
Descripción: Archivo temporal que grafica delta w12 en Line11 con 100 ms y la senal de cada modo que encuentra Matrix Pencil,
    con la linea base y con el agente.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import pandas as pd
import matplotlib.pyplot as plt
import configuracion as cfg

CARPETA = cfg.CARPETA_RESULTADOS / "line11"

def leer(nombre):
    "Funcion que lee un csv de la carpeta de Line11"
    return pd.read_csv(CARPETA / f"{nombre}.csv", sep=";", decimal=",")

if __name__ == "__main__":
    senales, resumen = leer("senales_line11"), leer("resumen_modos_line11")
    fig, ejes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    #Delta w12 de los dos ajustes.
    ejes[0].plot(senales["t"], senales["linea_base"], label="Línea base")
    ejes[0].plot(senales["t"], senales["agente"], label="Agente")
    ejes[0].axvline(cfg.T_FALLA + 0.1, color="gray", ls=":", label="Despeje")
    ejes[0].set_title("Δω12 en Line11 con 100 ms")

    #Modos de cada ajuste.
    for eje, metodo, titulo in zip(ejes[1:], ("agente", "linea_base"), ("Modos del agente", "Modos de la línea base")):
        modos = leer(f"modos_{metodo}")
        eje.plot(modos["t"], modos["senal"], color="black", lw=2, label="Señal analizada")
        eje.plot(modos["t"], modos["reconstruida"], color="black", ls="--", lw=1, label="Suma de los modos")
        for _, m in resumen[(resumen["ajuste"] == metodo) & (resumen["estado"] != "fuera de la banda")].iterrows():
            estado = "elegido" if m["elegido"] else m["estado"]
            eje.plot(modos["t"], modos[f"modo {m['f']:.3f} Hz"], label=f"{m['f']:.3f} Hz, ζ {100*m['zeta']:.1f} %, {estado}")
        eje.set_title(titulo)

    for eje in ejes:
        eje.set_ylabel("Δω12 [pu]")
        eje.grid(alpha=0.3)
        eje.legend(fontsize=8, loc="upper right")
    ejes[-1].set_xlabel("Tiempo [s]")
    fig.tight_layout()
    fig.savefig(CARPETA / "line11_modos.png", dpi=200)
    print("La figura quedo en resultados\\line11\\line11_modos.png")