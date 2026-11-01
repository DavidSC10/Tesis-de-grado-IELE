"""
48_optuna_margen_200.py
Optuna con seleccion por margen en 200 MVA (regla fijada antes de ver la evaluacion):
entre los intentos que CUMPLEN en la busqueda (4 lineas) y tienen una recompensa a menos del 1 % de la mejor,
se elige el de MAYOR zeta minimo. Ese ajuste se evalua (24 escenarios) y se somete a la tolerancia (84).
Guarda en archivos aparte: no toca metricas.csv ni tolerancia.csv.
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
UMBRAL = 0.01                     # a menos del 1 % de la mejor recompensa

# ---------- 1) Elegir el ajuste (solo con la informacion de la busqueda) ----------
estudio = optuna.load_study(study_name="ajuste_fijo",
                            storage=f"sqlite:///{(cfg.carpeta_tamano(TAMANO) / 'optuna_fijo.db').as_posix()}")
completos = [i for i in estudio.trials if i.state.name == "COMPLETE"]
mejor_R = max(i.value for i in completos)
limite = mejor_R - UMBRAL * abs(mejor_R)
candidatos = [i for i in completos
              if i.user_attrs.get("zeta_min_normal") is not None and i.user_attrs["zeta_min_normal"] >= cfg.ZETA_MINIMA
              and i.user_attrs.get("perdidas_150") == 0 and i.value >= limite]
elegido = max(candidatos, key=lambda i: i.user_attrs["zeta_min_normal"])
AJUSTE = dict(elegido.params)

print(f"Mejor recompensa de la busqueda = {mejor_R:.4f} | limite del 1 % = {limite:.4f}")
print(f"Candidatos (cumplen y estan a menos del 1 %): {len(candidatos)}")
for i in sorted(candidatos, key=lambda i: -i.user_attrs["zeta_min_normal"]):
    marca = "  <-- ELEGIDO" if i.number == elegido.number else ""
    print(f"   intento {i.number:3d} | R = {i.value:.4f} | zeta min = {100 * i.user_attrs['zeta_min_normal']:.2f} % | "
          f"{ {k: round(v, 2) for k, v in i.params.items()} }{marca}")


def cumple(fila):
    """El mismo criterio de la evaluacion: 150 ms -> sobrevivir; normales -> zeta, tension y corriente."""
    if fila["terminado"]:
        return False
    if fila["robustez"]:
        return True
    z = fila.get("zeta")
    return (z is not None and z == z and z >= cfg.ZETA_MINIMA and fila["v_700ms"] >= cfg.LIMITE_V_POSFALLA
            and (fila["pico_corriente"] is None or fila["pico_corriente"] <= cfg.LIMITE_CORRIENTE))


def resumen(filas):
    normales = [f for f in filas if not f["robustez"] and not f["terminado"] and f.get("zeta") is not None]
    peor = min(normales, key=lambda f: f["zeta"]) if normales else None
    perdidas = [f["linea"] for f in filas if f["robustez"] and f["terminado"]]
    return (all(cumple(f) for f in filas),
            f"{100 * peor['zeta']:.2f} % ({peor['linea']}, {int(1000 * peor['despeje'])} ms)" if peor else "--",
            perdidas or "ninguna")


# ---------- 2) y 3) Evaluacion (24) y tolerancia (84) ----------
interfaz = InterfazPF()
evaluacion, tolerancia = [], []
try:
    cfg.C_DIV = C_DIV_INICIAL
    evaluacion = simular(interfaz, "optuna_margen", TAMANO, AJUSTE, LINEAS, DESPEJES)
    ok, peor, perdidas = resumen(evaluacion)
    print(f"\n=== Evaluacion (24 escenarios) ===\n   cumple = {ok} | zeta min = {peor} | perdidas a 150 ms = {perdidas} | "
          f"R promedio = {sum(f['R'] for f in evaluacion) / len(evaluacion):.4f}")

    print("\n=== Tolerancia (6 lineas, 90 y 150 ms) ===")
    resisten = 0
    for nombre, parametro, valor, tipo in VARIACIONES:
        filas = simular(interfaz, "optuna_margen", TAMANO, variar(AJUSTE, parametro, valor, tipo), LINEAS, DESPEJES_TOLERANCIA)
        for fila in filas:
            fila["variante"] = nombre
        tolerancia += filas
        ok_v, peor_v, perdidas_v = resumen(filas)
        resisten += int(ok_v and nombre != "base")
        print(f"   {nombre:9s} | cumple = {ok_v!s:5s} | zeta min = {peor_v} | perdidas a 150 ms = {perdidas_v}")
    print(f"\n   Variaciones que resiste: {resisten} de 6")
finally:
    interfaz.restaurar_base()
    pd.DataFrame(evaluacion).to_csv(CARPETA / "optuna_margen_200.csv", index=False, sep=";", decimal=",")
    pd.DataFrame(tolerancia).to_csv(CARPETA / "tolerancia_optuna_margen_200.csv", index=False, sep=";", decimal=",")
    print("\nGuardado en optuna_margen_200.csv y tolerancia_optuna_margen_200.csv. Proyecto restaurado.")