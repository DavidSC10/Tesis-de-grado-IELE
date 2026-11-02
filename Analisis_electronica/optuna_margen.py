"""
Nombre del Módulo: optuna_margen.py
Descripción: Archivo que aplica a Optuna la seleccion por margen en 200 MVA, donde entre los intentos que cumplen en la busqueda y
    tienen una recompensa a menos del 1 % de la mejor se elige el de mayor zeta minimo. Ese ajuste se evalua en los 24 escenarios y
    se le hace la prueba de tolerancia, guardando los resultados en archivos aparte.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
from pathlib import Path
import optuna
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from interfaz_pf import InterfazPF
from entorno_fijo import C_DIV_INICIAL
from evaluar_fijo import simular, variar, VARIACIONES, LINEAS, DESPEJES, DESPEJES_TOLERANCIA, CARPETA

TAMANO = 200
UMBRAL = 0.01 # A menos del 1 % de la mejor recompensa

#Eleccion del ajuste solo con la informacion de la busqueda.
estudio = optuna.load_study(study_name="ajuste_fijo", storage=f"sqlite:///{(cfg.carpeta_tamano(TAMANO) / 'optuna_fijo.db').as_posix()}")
completos = [i for i in estudio.trials if i.state.name == "COMPLETE"]
mejor_R = max(i.value for i in completos)
limite = mejor_R - UMBRAL*abs(mejor_R)
candidatos = [i for i in completos if i.user_attrs.get("zeta_min_normal") is not None and i.user_attrs["zeta_min_normal"] >= cfg.ZETA_MINIMA
              and i.user_attrs.get("perdidas_150") == 0 and i.value >= limite]
elegido = max(candidatos, key=lambda i: i.user_attrs["zeta_min_normal"])
AJUSTE = dict(elegido.params)

print(f"Mejor recompensa de la busqueda {mejor_R:.4f}, con limite del 1 % en {limite:.4f}")
print(f"Intentos que cumplen y estan a menos del 1 %: {len(candidatos)}")
for i in sorted(candidatos, key=lambda i: -i.user_attrs["zeta_min_normal"]):
    marca = " (elegido)" if i.number == elegido.number else ""
    print(f"   Intento {i.number} con R = {i.value:.4f}, zeta min {100*i.user_attrs['zeta_min_normal']:.2f} % y "
          f"{ {k: round(v, 2) for k, v in i.params.items()} }{marca}")

def cumple(fila):
    "Funcion que revisa si un escenario cumple: con 150 ms basta sobrevivir y los normales ademas zeta, tension y corriente"
    if fila["terminado"]:
        return False
    if fila["robustez"]:
        return True
    z = fila.get("zeta")
    return (z is not None and z == z and z >= cfg.ZETA_MINIMA and fila["v_700ms"] >= cfg.LIMITE_V_POSFALLA
            and (fila["pico_corriente"] is None or fila["pico_corriente"] <= cfg.LIMITE_CORRIENTE))

def resumen(filas):
    "Funcion que devuelve si cumplen todas las filas, el peor zeta con su linea y despeje, y las lineas que terminan con 150 ms"
    normales = [f for f in filas if not f["robustez"] and not f["terminado"] and f.get("zeta") is not None]
    peor = min(normales, key=lambda f: f["zeta"]) if normales else None
    perdidas = [f["linea"] for f in filas if f["robustez"] and f["terminado"]]
    return (all(cumple(f) for f in filas), f"{100*peor['zeta']:.2f} % en {peor['linea']} con {int(1000*peor['despeje'])} ms" if peor else "sin zeta",
            perdidas or "ninguna")

#Evaluacion en los 24 escenarios y prueba de tolerancia.
interfaz = InterfazPF()
evaluacion, tolerancia = [], []
try:
    cfg.C_DIV = C_DIV_INICIAL
    evaluacion = simular(interfaz, "optuna_margen", TAMANO, AJUSTE, LINEAS, DESPEJES)
    ok, peor, perdidas = resumen(evaluacion)
    print(f"\nEvaluacion en los 24 escenarios: cumple {ok}, zeta min de {peor}, perdidas con 150 ms {perdidas} "
          f"y R promedio de {sum(f['R'] for f in evaluacion)/len(evaluacion):.4f}")

    print("\nTolerancia en las 6 lineas con 90 y 150 ms")
    resisten = 0
    for nombre, parametro, valor, tipo in VARIACIONES:
        filas = simular(interfaz, "optuna_margen", TAMANO, variar(AJUSTE, parametro, valor, tipo), LINEAS, DESPEJES_TOLERANCIA)
        for fila in filas:
            fila["variante"] = nombre
        tolerancia += filas
        ok_v, peor_v, perdidas_v = resumen(filas)
        resisten += int(ok_v and nombre != "base")
        print(f"   {nombre}: cumple {ok_v}, zeta min de {peor_v}, perdidas con 150 ms {perdidas_v}")
    print(f"\nResiste {resisten} de las 6 variaciones")
finally:
    interfaz.restaurar_base()
    pd.DataFrame(evaluacion).to_csv(CARPETA / "optuna_margen_200.csv", index=False, sep=";", decimal=",")
    pd.DataFrame(tolerancia).to_csv(CARPETA / "tolerancia_optuna_margen_200.csv", index=False, sep=";", decimal=",")