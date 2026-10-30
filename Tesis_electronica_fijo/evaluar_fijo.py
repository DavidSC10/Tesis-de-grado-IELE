"""
evaluar_fijo.py
Evaluacion final del enfoque fijo: cada metodo (a mano, Optuna directo, Optuna interpolado y el agente)
da un ajuste por tamano, que se simula en las 6 lineas con 80, 90, 100 y 150 ms. Mas el sistema sin BESS.
Se puede retomar: salta los (metodo, tamano) que ya estan completos en el archivo.
"""
import json
import numpy as np
import pandas as pd
from stable_baselines3 import SAC
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import ejecutar_episodio_fijo
from evaluar import episodio_sin_bess
from entorno_fijo import C_DIV_INICIAL
from entrenar_fijo import carpeta_semilla_fijo, ajuste_optuna, ajuste_del_agente
from barrido import cumple_zeta

TAMANOS = sorted(set(cfg.TAMANOS_FIJO_ENTRENAMIENTO + cfg.TAMANOS_FIJO_PRUEBA))
LINEAS = cfg.LINEAS_ENTRENAMIENTO + cfg.LINEAS_PRUEBA
DESPEJES = (0.080, 0.090, 0.100, cfg.DESPEJE_ROBUSTEZ_FIJO)
CARPETA = cfg.CARPETA_RESULTADOS / "evaluacion_fijo"


def ajustes_por_metodo():
    """Diccionario {metodo: {tamano: ajuste}} con todos los metodos disponibles."""
    metodos = {"a_mano": {t: dict(cfg.PARAMETROS_BASE) for t in TAMANOS}}

    directo = {t: ajuste_optuna(t) for t in TAMANOS if ajuste_optuna(t) is not None}
    metodos["optuna_directo"] = directo

    # Interpolado: entre los tamanos de referencia, para los que no son de referencia
    ref = [t for t in cfg.TAMANOS_FIJO_REFERENCIA if t in directo]
    metodos["optuna_interpolado"] = {
        t: {p: float(np.interp(t, ref, [directo[r][p] for r in ref])) for p in cfg.ORDEN_ACCION}
        for t in TAMANOS if t not in cfg.TAMANOS_FIJO_REFERENCIA}

    for semilla in cfg.SEMILLAS:
        archivo = carpeta_semilla_fijo(semilla) / "resumen.json"
        if archivo.exists():
            with open(archivo, encoding="utf-8") as f:
                elegido = json.load(f)["agente_elegido"]
            modelo = SAC.load(carpeta_semilla_fijo(semilla) / elegido, device="cpu")
            metodos[f"agente_s{semilla}"] = {t: ajuste_del_agente(modelo, t) for t in TAMANOS}
    return metodos


def fila_base(metodo, tamano, linea, despeje, ajuste):
    """Columnas comunes de una fila: el metodo, el escenario, el ajuste y el grupo."""
    return {"metodo": metodo, "tamano": tamano, "linea": linea, "despeje": despeje,
            "robustez": despeje > cfg.RANGO_DESPEJE_FIJO[1] + 1e-9,
            "tamano_visto": tamano in cfg.TAMANOS_FIJO_ENTRENAMIENTO if tamano else None,
            "linea_vista": linea in cfg.LINEAS_ENTRENAMIENTO,
            **{p: (ajuste[p] if ajuste else None) for p in cfg.ORDEN_ACCION}}


def simular(interfaz, metodo, tamano, ajuste, lineas, despejes):
    """Las simulaciones de un metodo en un tamano. Devuelve una lista de filas."""
    referencias = cargar_normalizacion(tamano)["referencias_M"]
    filas = []
    for linea in lineas:
        for despeje in despejes:
            fila = fila_base(metodo, tamano, linea, despeje, ajuste)
            r = ejecutar_episodio_fijo(interfaz, tamano, linea, despeje, ajuste, referencias, guardar_senales=True)
            if r["error"] or r["divergio"]:
                fila.update(R=-cfg.C_DIV, terminado=True, causa=r["error"] or "divergencia")
            else:
                t, datos = r["senales"]
                m = sn.metricas_fisicas(t, datos, r["deteccion"]["t_despeje"], r["t_d"])
                fila.update(R=r["R"], terminado=bool(r["terminacion"]["terminado"]),
                            causa=r["terminacion"].get("causa"), zeta=m.get("zeta"),
                            pico_rocof_gen=m.get("pico_rocof_gen"), v_700ms=m.get("v_700ms"),
                            pico_corriente=m.get("pico_corriente"))
            filas.append(fila)
    return filas


def simular_sin_bess(interfaz, lineas, despejes):
    """El sistema sin BESS (no depende del tamano)."""
    filas = []
    for linea in lineas:
        for despeje in despejes:
            fila = fila_base("sin_bess", None, linea, despeje, None)
            m, _ = episodio_sin_bess(interfaz, linea, despeje)
            fila.update(R=None, terminado=bool(m.get("terminado")), causa=m.get("causa") or m.get("error"),
                        zeta=m.get("zeta"), pico_rocof_gen=m.get("pico_rocof_gen"),
                        v_700ms=m.get("v_700ms"), pico_corriente=None)
            filas.append(fila)
    return filas


def evaluar_fijo(interfaz, tamanos=TAMANOS, lineas=LINEAS, despejes=DESPEJES, carpeta=CARPETA, max_sims=None):
    """Evalua todos los metodos. Retoma lo hecho (por metodo y tamano).
    Con max_sims, hace como maximo esa cantidad de simulaciones y termina.
    Devuelve (simulaciones hechas, si quedo completa)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    archivo = carpeta / "metricas.csv"
    tabla = pd.read_csv(archivo, sep=";", decimal=",") if archivo.exists() else pd.DataFrame()
    n_esperado = len(lineas) * len(despejes)
    sims = 0

    def hecho(metodo, tamano):
        if tabla.empty:
            return False
        g = tabla[(tabla["metodo"] == metodo) & (tabla["tamano"].fillna(-1) == (tamano if tamano else -1))]
        return len(g) >= n_esperado

    def guardar(filas):
        nonlocal tabla
        tabla = pd.concat([tabla, pd.DataFrame(filas)], ignore_index=True)
        tabla.to_csv(archivo, index=False, sep=";", decimal=",")

    def alcanza():
        return max_sims is None or sims + n_esperado <= max_sims

    cfg.C_DIV = C_DIV_INICIAL
    if not hecho("sin_bess", None):
        if not alcanza():
            return sims, False
        print("   sin_bess ...")
        guardar(simular_sin_bess(interfaz, lineas, despejes))
        sims += n_esperado

    for metodo, ajustes in ajustes_por_metodo().items():
        for tamano in tamanos:
            if tamano not in ajustes or hecho(metodo, tamano):
                continue
            if not alcanza():
                return sims, False
            cfg.C_DIV = C_DIV_INICIAL
            guardar(simular(interfaz, metodo, tamano, ajustes[tamano], lineas, despejes))
            sims += n_esperado
            print(f"   {metodo:20s} {tamano:4d} MVA listo")
    return sims, True

def cumplimiento(tabla):
    """Por metodo y tamano: los criterios del dimensionamiento y las recompensas."""
    filas = []
    for (metodo, tamano), g in tabla[tabla["metodo"] != "sin_bess"].groupby(["metodo", "tamano"]):
        normales, robustez = g[~g["robustez"]], g[g["robustez"]]
        zeta_min = normales.loc[~normales["terminado"], "zeta"].min()
        v_min = normales["v_700ms"].min()
        i_max = normales["pico_corriente"].max()
        c_zeta = bool(cumple_zeta(zeta_min)) and not normales["terminado"].any()
        c_v = bool(v_min >= 0.8)
        c_i = not bool(i_max > 1.5)
        c_rob = not robustez["terminado"].any()
        R_n, R_r = normales["R"].mean(), robustez["R"].mean()
        filas.append({"metodo": metodo, "tamano": int(tamano), "zeta_min": zeta_min, "v_700_min": v_min,
                      "rocof_max": normales["pico_rocof_gen"].max(),
                      "terminados_150": int(robustez["terminado"].sum()),
                      "cumple_zeta": c_zeta, "cumple_v": c_v, "cumple_i": c_i, "cumple_robustez": c_rob,
                      "cumple": c_zeta and c_v and c_i and c_rob,
                      "R_normales": R_n, "R_150": R_r,
                      "R_ponderada": (1 - cfg.PESO_ROBUSTEZ) * R_n + cfg.PESO_ROBUSTEZ * R_r})
    return pd.DataFrame(filas)


def cumple_fila(fila):
    """Si UN escenario cumple: los de 150 ms, sobrevivir; los normales, ademas zeta y tension."""
    if fila["terminado"]:
        return False
    if fila["robustez"]:
        return True
    return bool(cumple_zeta(fila["zeta"])) and fila["v_700ms"] >= 0.8


def grupos(tabla):
    """Por metodo y grupo (tamano y linea vistos o no): fraccion de escenarios que cumplen y R promedio."""
    t = tabla[tabla["metodo"] != "sin_bess"].copy()
    t["cumple_fila"] = t.apply(cumple_fila, axis=1)
    return t.groupby(["metodo", "tamano_visto", "linea_vista"]).agg(
        escenarios=("R", "size"), fraccion_cumple=("cumple_fila", "mean"), R_promedio=("R", "mean"))

COLUMNAS_NUMERICAS = ["tamano", "despeje", "Ta", "Dp", "wc", "R", "zeta",
                      "pico_rocof_gen", "v_700ms", "pico_corriente"]
COLUMNAS_LOGICAS = ["robustez", "terminado", "tamano_visto", "linea_vista"]


def leer_metricas(archivo=None):
    """Lee metricas.csv convirtiendo explicitamente los numeros y los valores logicos.
    Avisa si algun valor no se pudo convertir a numero."""
    tabla = pd.read_csv(archivo or CARPETA / "metricas.csv", sep=";", decimal=",", dtype=str)
    for c in COLUMNAS_NUMERICAS:
        texto = tabla[c].str.replace(",", ".", regex=False)
        numeros = pd.to_numeric(texto, errors="coerce")
        raros = tabla.loc[numeros.isna() & tabla[c].notna() & (tabla[c] != ""), c].unique()
        if len(raros):
            print(f"   Aviso: en '{c}' hay valores que no son numeros: {list(raros)[:5]}")
        tabla[c] = numeros
    for c in COLUMNAS_LOGICAS:
        tabla[c] = tabla[c].str.lower().map({"true": True, "false": False})
    return tabla

# ------------------------- Prueba de tolerancia -------------------------
VARIACIONES = [("base", None, 0.0, None),
               ("Dp -5%", "Dp", 0.95, "x"), ("Dp +5%", "Dp", 1.05, "x"),
               ("Ta -1", "Ta", -1.0, "+"), ("Ta +1", "Ta", 1.0, "+"),
               ("wc -0.05", "wc", -0.05, "+"), ("wc +0.05", "wc", 0.05, "+")]
TAMANOS_TOLERANCIA = TAMANOS
DESPEJES_TOLERANCIA = (0.090, cfg.DESPEJE_ROBUSTEZ_FIJO)


def variar(ajuste, parametro, valor, tipo):
    """Una variacion del ajuste (sin recortar al rango: representa un error de implementacion)."""
    nuevo = dict(ajuste)
    if parametro:
        nuevo[parametro] = nuevo[parametro] * valor if tipo == "x" else nuevo[parametro] + valor
    return nuevo


def evaluar_tolerancia(interfaz, tamanos=TAMANOS_TOLERANCIA, carpeta=CARPETA, max_sims=None):
    """Cada variacion del ajuste del agente y de Optuna directo, en las 6 lineas con 90 y 150 ms.
    Con max_sims, hace como maximo esa cantidad de simulaciones. Devuelve (simulaciones, si quedo completa)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    archivo = carpeta / "tolerancia.csv"
    n_por_unidad = len(LINEAS) * len(DESPEJES_TOLERANCIA)
    hechos = set()
    if archivo.exists():
        previa = pd.read_csv(archivo, sep=";", decimal=",", dtype=str)
        for (m, t, v), g in previa.groupby(["metodo", "tamano", "variante"]):
            if len(g) >= n_por_unidad:
                hechos.add((m, int(float(t)), v))

    sims = 0
    cfg.C_DIV = C_DIV_INICIAL
    for metodo, ajustes in ajustes_por_metodo().items():
        if not (metodo == "optuna_directo" or metodo.startswith("agente")):
            continue
        for tamano in tamanos:
            if tamano not in ajustes:
                continue
            for nombre, parametro, valor, tipo in VARIACIONES:
                if (metodo, tamano, nombre) in hechos:
                    continue
                if max_sims is not None and sims + n_por_unidad > max_sims:
                    return sims, False
                filas = simular(interfaz, metodo, tamano, variar(ajustes[tamano], parametro, valor, tipo),
                                LINEAS, DESPEJES_TOLERANCIA)
                for fila in filas:
                    fila["variante"] = nombre
                pd.DataFrame(filas).to_csv(archivo, mode="a", header=not archivo.exists(),
                                           index=False, sep=";", decimal=",")
                hechos.add((metodo, tamano, nombre))
                sims += n_por_unidad
                print(f"   tolerancia | {metodo:15s} {tamano:4d} MVA | {nombre:8s} listo")
    return sims, True

def resumen_tolerancia(carpeta=CARPETA):
    """Por metodo, tamano y variacion: si cumple en los 12 escenarios."""
    t = leer_metricas(carpeta / "tolerancia.csv")
    t["cumple_fila"] = t.apply(cumple_fila, axis=1)
    r = t.groupby(["metodo", "tamano", "variante"])["cumple_fila"].all().reset_index()
    return r.pivot_table(index=["metodo", "tamano"], columns="variante", values="cumple_fila", aggfunc="first")

if __name__ == "__main__":
    import sys
    max_sims = int(sys.argv[1]) if len(sys.argv) >= 2 else None      # presupuesto de este proceso
    interfaz = InterfazPF()
    try:
        hechas, completa = evaluar_fijo(interfaz, max_sims=max_sims)
        if completa:
            resto = None if max_sims is None else max_sims - hechas
            _, completa = evaluar_tolerancia(interfaz, max_sims=resto)
        if completa:
            (CARPETA / "evaluacion_completa.txt").write_text("ok", encoding="utf-8")
            print("\nEvaluacion y tolerancia completas.")
    finally:
        interfaz.restaurar_base()