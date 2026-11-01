"""
52_barrido_fino.py
Barrido fino del agente entre 150 y 200 MVA (160, 170, 180 y 190 MVA, no vistos):
normalizacion (si falta), ajuste del agente (al instante), evaluacion (24 escenarios) y tolerancia (84).
Guarda en evaluacion_fijo/barrido_fino.csv y tolerancia_barrido_fino.csv (no toca los demas archivos).
"""
import sys
import json
from pathlib import Path
import pandas as pd
from stable_baselines3 import SAC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from interfaz_pf import InterfazPF
from normalizacion import normalizar, revisar, guardar
from entorno_fijo import C_DIV_INICIAL
from entrenar_fijo import carpeta_semilla_fijo, ajuste_del_agente
from evaluar_fijo import simular, variar, VARIACIONES, LINEAS, DESPEJES, DESPEJES_TOLERANCIA, CARPETA

TAMANOS_FINOS = [160, 170, 180, 190]
ARCHIVO_EVAL = CARPETA / "barrido_fino.csv"
ARCHIVO_TOL = CARPETA / "tolerancia_barrido_fino.csv"

# El agente elegido (el mismo de la evaluacion)
semilla = cfg.SEMILLAS[0]
with open(carpeta_semilla_fijo(semilla) / "resumen.json", encoding="utf-8") as f:
    elegido = json.load(f)["agente_elegido"]
modelo = SAC.load(carpeta_semilla_fijo(semilla) / elegido, device="cpu")
print(f"Agente: semilla {semilla}, {elegido}\n")


def cumple(fila):
    """El mismo criterio de la evaluacion: 150 ms -> sobrevivir; normales -> zeta, tension y corriente."""
    if fila["terminado"]:
        return False
    if fila["robustez"]:
        return True
    z = fila.get("zeta")
    return (z is not None and z == z and z >= cfg.ZETA_MINIMA and fila["v_700ms"] >= cfg.LIMITE_V_POSFALLA
            and (fila["pico_corriente"] is None or fila["pico_corriente"] <= cfg.LIMITE_CORRIENTE))


def peor_zeta(filas):
    normales = [f for f in filas if not f["robustez"] and not f["terminado"] and f.get("zeta") is not None]
    peor = min(normales, key=lambda f: f["zeta"]) if normales else None
    return f"{100 * peor['zeta']:.2f} % ({peor['linea']}, {int(round(1000 * peor['despeje']))} ms)" if peor else "--"


interfaz = InterfazPF()
resumen = []
try:
    for tamano in TAMANOS_FINOS:
        print(f"================ {tamano} MVA ================")
        # 1) Normalizacion (solo si falta)
        if not (cfg.carpeta_tamano(tamano) / "normalizacion.json").exists():
            filas_norm, norm = normalizar(interfaz, tamano)
            revisar(filas_norm)
            guardar(filas_norm, norm)

        # 2) El ajuste del agente, al instante
        ajuste = ajuste_del_agente(modelo, tamano)
        print(f"Ajuste del agente: Ta = {ajuste['Ta']:.2f} | Dp = {ajuste['Dp']:.2f} | wc = {ajuste['wc']:.3f}")

        # 3) Evaluacion (24 escenarios)
        cfg.C_DIV = C_DIV_INICIAL
        evaluacion = simular(interfaz, "agente_fino", tamano, ajuste, LINEAS, DESPEJES)
        pd.DataFrame(evaluacion).to_csv(ARCHIVO_EVAL, mode="a", header=not ARCHIVO_EVAL.exists(),
                                        index=False, sep=";", decimal=",")
        ok = all(cumple(f) for f in evaluacion)
        perdidas = [f["linea"] for f in evaluacion if f["robustez"] and f["terminado"]]
        print(f"Evaluacion: cumple = {ok} | zeta min = {peor_zeta(evaluacion)} | perdidas a 150 ms = {perdidas or 'ninguna'}")

        # 4) Tolerancia (7 versiones x 12 escenarios)
        resisten, fallan = 0, []
        for nombre, parametro, valor, tipo in VARIACIONES:
            filas = simular(interfaz, "agente_fino", tamano, variar(ajuste, parametro, valor, tipo), LINEAS, DESPEJES_TOLERANCIA)
            for fila in filas:
                fila["variante"] = nombre
            pd.DataFrame(filas).to_csv(ARCHIVO_TOL, mode="a", header=not ARCHIVO_TOL.exists(),
                                       index=False, sep=";", decimal=",")
            ok_v = all(cumple(f) for f in filas)
            if nombre != "base":
                resisten += int(ok_v)
                if not ok_v:
                    fallan.append(nombre)
            print(f"   {nombre:9s} | cumple = {ok_v!s:5s} | zeta min = {peor_zeta(filas)}")
        print(f"Variaciones que resiste: {resisten} de 6 {'(fallan: ' + ', '.join(fallan) + ')' if fallan else ''}\n")
        resumen.append({"tamano": tamano, **ajuste, "cumple": ok, "zeta_min": peor_zeta(evaluacion),
                        "variaciones": f"{resisten}/6", "recomendado": ok and resisten >= 5, "robusto": ok and resisten == 6})
finally:
    interfaz.restaurar_base()

print("=== Resumen del barrido fino ===")
print(pd.DataFrame(resumen).to_string(index=False))
print("\nProyecto restaurado.")