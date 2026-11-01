"""
53_costo_computacional.py
Costo computacional del agente frente a Optuna: simulaciones y tiempo efectivo (sin pausas).
Genera resultados/costo_computacional.xlsx con las hojas Resumen, Agente y Optuna. No usa PowerFactory.
"""
import sys
import datetime
from pathlib import Path
import numpy as np
import optuna
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from entrenar_fijo import carpeta_semilla_fijo

optuna.logging.set_verbosity(optuna.logging.WARNING)
SIMS_POR_EPISODIO = 8
SIMS_POR_EXAMEN = 48
SIMS_POR_INTENTO = 16
PAUSA_MAXIMA = 600                      # s: tiempos entre intentos mayores se consideran pausas
TAMANOS_FINOS = [160, 170, 180, 190]
SALIDA = cfg.CARPETA_RESULTADOS / "costo_computacional.xlsx"

# ---------------- Agente ----------------
carpeta = carpeta_semilla_fijo(cfg.SEMILLAS[0])
inicio = (carpeta / "configuracion.json").stat().st_mtime
bloques = sorted(carpeta.glob("agente_bloque_*.zip"), key=lambda a: int(a.stem.split("_")[-1]))
tiempos = [inicio] + [b.stat().st_mtime for b in bloques]
duraciones = np.diff(tiempos)
mediana = float(np.median(duraciones))
efectivas = np.where(duraciones > 2 * mediana, mediana, duraciones)
episodios_bloque = cfg.EXAMEN_CADA_FIJO
agente = pd.DataFrame({"bloque": [int(b.stem.split("_")[-1]) for b in bloques],
                       "episodios": episodios_bloque,
                       "simulaciones": episodios_bloque * SIMS_POR_EPISODIO + SIMS_POR_EXAMEN,
                       "duracion_h": efectivas / 3600})
agente_sims = int(agente["simulaciones"].sum())
agente_h = float(agente["duracion_h"].sum())

# ---------------- Optuna ----------------
filas = []
for carpeta_t in sorted(cfg.CARPETA_RESULTADOS.glob("*MVA"), key=lambda c: int(c.name[:-3])):
    db = carpeta_t / "optuna_fijo.db"
    if not db.exists():
        continue
    estudio = optuna.load_study(study_name="ajuste_fijo", storage=f"sqlite:///{db.as_posix()}")
    completos = sorted([i for i in estudio.trials if i.state.name == "COMPLETE"], key=lambda i: i.datetime_start)
    segundos = sum((i.datetime_complete - i.datetime_start).total_seconds() for i in completos)
    for a, b in zip(completos[:-1], completos[1:]):                     # reinicios entre trozos (no pausas)
        hueco = (b.datetime_start - a.datetime_complete).total_seconds()
        if 0 <= hueco <= PAUSA_MAXIMA:
            segundos += hueco
    sims = len(completos) * SIMS_POR_INTENTO
    filas.append({"tamano_MVA": int(carpeta_t.name[:-3]), "intentos": len(completos), "simulaciones": sims,
                  "duracion_h": segundos / 3600, "s_por_simulacion": segundos / sims})
optuna_t = pd.DataFrame(filas)
optuna_sims = int(optuna_t["simulaciones"].sum())
optuna_h = float(optuna_t["duracion_h"].sum())

# Lo que costaria con Optuna el barrido fino (4 busquedas), con el tiempo promedio de los tamanos pequenos
pequenos = optuna_t[optuna_t["tamano_MVA"].between(150, 250)]["duracion_h"].mean()
fino_sims = len(TAMANOS_FINOS) * 200 * SIMS_POR_INTENTO
fino_h = len(TAMANOS_FINOS) * pequenos

tamanos_agente = len(set(cfg.TAMANOS_FIJO_ENTRENAMIENTO + cfg.TAMANOS_FIJO_PRUEBA)) + len(TAMANOS_FINOS)
resumen = pd.DataFrame([
    {"concepto": "Simulaciones totales", "agente": agente_sims, "optuna": optuna_sims},
    {"concepto": "Tiempo efectivo total [h]", "agente": round(agente_h, 1), "optuna": round(optuna_h, 1)},
    {"concepto": "Tamanos con ajuste", "agente": tamanos_agente, "optuna": len(optuna_t)},
    {"concepto": "Simulaciones por tamano con ajuste", "agente": round(agente_sims / tamanos_agente),
     "optuna": round(optuna_sims / len(optuna_t))},
    {"concepto": "Horas por tamano con ajuste", "agente": round(agente_h / tamanos_agente, 2),
     "optuna": round(optuna_h / len(optuna_t), 2)},
    {"concepto": "Simulaciones para un tamano nuevo", "agente": 0, "optuna": 200 * SIMS_POR_INTENTO},
    {"concepto": f"Barrido fino ({', '.join(map(str, TAMANOS_FINOS))} MVA): simulaciones",
     "agente": 0, "optuna": fino_sims},
    {"concepto": "Barrido fino: horas", "agente": 0, "optuna": round(fino_h, 1)},
])

with pd.ExcelWriter(SALIDA) as excel:
    resumen.to_excel(excel, sheet_name="Resumen", index=False)
    agente.round(3).to_excel(excel, sheet_name="Agente", index=False)
    optuna_t.round(3).to_excel(excel, sheet_name="Optuna", index=False)

pd.set_option("display.width", 200)
print(resumen.to_string(index=False))
print(f"\nAgente: {len(bloques)} bloques, mediana {mediana / 3600:.2f} h por bloque")
print(f"Optuna: {len(optuna_t)} tamanos")
print(f"\nGuardado en {SALIDA}")