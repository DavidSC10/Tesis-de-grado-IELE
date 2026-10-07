"""
Nombre del Módulo: normalizacion.py
Descripción: Archivo donde se van a correr las 44 simulaciones de la linea base con un tamano de la BESS y produce la
    normalizacion para los pesos y una tabla para evidenciar los registros de simulacion
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import numpy as np
import json
import datetime
import pandas as pd
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF
from episodio import iniciar_episodio, terminar_episodio

def simular_caso(interfaz, linea, despeje):
    """Una simulacion con los parametros base, con el MISMO procedimiento de un episodio."""
    fila = {"linea": linea, "despeje": despeje, "ok": False, "error": ""}

    #Deteccion en linea y simulacion hasta t_d
    _, contexto = iniciar_episodio(interfaz, linea, despeje, escalas=None)
    if contexto["error"]:
        fila["error"] = contexto["error"]
        return fila

    #Sin accion hasta el final, guardando las senales
    resultado = terminar_episodio(interfaz, contexto, None, None, guardar_senales=True)
    if resultado["divergio"]:
        fila["error"] = "divergencia"
        return fila
    t, datos = resultado["senales"]

    #Arranque sin eventos
    antes = (t > 0.0) & (t < cfg.T_PREFALLA)
    fila["plano_pmeas"] = float(np.ptp(datos["pmeas"][antes]))
    fila["plano_dw12"] = float(np.ptp(sn.delta_w12(datos)[antes]))

    #Deteccion y su error frente a los tiempos reales
    det = contexto["deteccion"]
    fila["error_inicio"] = det["t_inicio"] - cfg.T_FALLA
    fila["error_despeje"] = det["t_despeje"] - (cfg.T_FALLA + despeje)
    fila["salto"] = det["salto"]

    #Estado, terminos de la recompensa y terminacion
    fila["t_d"] = contexto["t_d"]
    fila.update({f"s_{nombre}": valor for nombre, valor in contexto["estado_crudo"].items()})
    fila.update(resultado["terminos"])
    fila.update({f"term_{nombre}": valor for nombre, valor in resultado["terminacion"].items()})

    fila["ok"] = True
    return fila

def normalizar(interfaz, tamano, lineas = None, despejes = None):
    "Corre las lineas base de todas las combinaciones de linea y despeje, para calcular las escalas s del estado y valores M de la recompensa"
    lineas = lineas or cfg.LINEAS_ENTRENAMIENTO
    despejes = despejes or cfg.DESPEJES_NORMALIZACION

    interfaz.fijar_tamano(tamano)
    interfaz.fijar_parametros({**cfg.PARAMETROS_BASE, **cfg.PARAMETROS_FIJOS})

    #Recorre todas las combinaciones.
    filas = []
    total = len(lineas) * len(despejes)
    for linea in lineas:
        for despeje in despejes:
            fila = simular_caso(interfaz, linea, despeje)
            filas.append(fila)
            estado_txt = "ok" if fila["ok"] else "ERROR: " + fila["error"]
            print(f"   [{len(filas):2d}/{total}] {linea:6s} {despeje * 1000:5.0f} ms -> {estado_txt}")

    validas = [f for f in filas if f["ok"]]
    if not validas:
        raise RuntimeError("Ninguna simulacion fue valida, no se puede normalizar")

    #Escalas s del estado
    claves_estado = [k for k in validas[0] if k.startswith("s_")]
    escalas = {k[2:]: float(np.sqrt(np.mean([f[k] ** 2 for f in validas]))) for k in claves_estado}

    #Valores M
    completas = [f for f in validas if not f["term_terminado"]]
    referencias = {nombre: float(np.mean([f[f"rms_{nombre}"] for f in completas])) for nombre in cfg.PESOS}

    normalizacion = {"tamano_mva": tamano, "escalas_estado": escalas, "referencias_M": referencias,
        "n_total": len(filas), "n_validas": len(validas), "n_completas": len(completas), "lineas": lineas,
        "despejes": despejes,}

    return filas, normalizacion

def revisar(filas):
    "Funcion que muestra un resumen de la caracterizacion. Devuelve True si todo esta en orden."
    validas = [f for f in filas if f["ok"]]
    fallidas = [f for f in filas if not f["ok"]]
    print(f"\n=== Cribado: {len(filas)} corridas | validas: {len(validas)} | fallidas: {len(fallidas)} ===")
    for f in fallidas:
        print(f"   FALLO: {f['linea']} {f['despeje'] * 1000:.0f} ms -> {f['error']}")
    if not validas:
        return False

    # Deteccion local
    error_max = max(max(abs(f["error_inicio"]), abs(f["error_despeje"])) for f in validas)
    deteccion_ok = error_max <= cfg.TOLERANCIA_DETECCION
    print(f"Deteccion: error maximo = {error_max * 1000:.1f} ms "
          f"(tolerancia {cfg.TOLERANCIA_DETECCION * 1000:.0f} ms) -> {'OK' if deteccion_ok else 'REVISAR'}")
    print(f"Menor salto de despeje = {min(f['salto'] for f in validas):.4f} pu (umbral {cfg.SALTO_MINIMO} pu)")

    # Arranque plano
    plano = max(max(f["plano_pmeas"], f["plano_dw12"]) for f in validas)
    print(f"Arranque plano: mayor variacion antes de la falla = {plano:.2e}")

    # Terminaciones
    terminadas = [f for f in validas if f["term_terminado"]]
    print(f"Terminaciones en la linea base: {len(terminadas)}")
    for f in terminadas:
        print(f"   {f['linea']} {f['despeje'] * 1000:.0f} ms -> {f['term_causa']} en t = {f['term_instante']:.3f} s")

    # Peores casos
    print("Peores casos (desde t_d):")
    print(f"   RoCoF de generadores: {max(f['pico_rocof_gen'] for f in validas):.3f} Hz/s (limite {cfg.LIMITE_ROCOF})")
    print(f"   Corriente: {max(f['pico_corriente'] for f in validas):.3f} pu (limite {cfg.LIMITE_CORRIENTE})")
    print(f"   V a los 700 ms: {min(f['v_700ms'] for f in validas):.3f} pu (limite {cfg.LIMITE_V_POSFALLA})")
    print(f"   Frecuencia: {min(f['term_f_min'] for f in validas):.3f} a {max(f['term_f_max'] for f in validas):.3f} Hz")
    print(f"   Diferencia de angulos: {max(f['term_dif_angulo_max'] for f in validas):.1f} grados")

    # Resumen por linea
    print("Promedio por linea:  caida [pu] | dw12 en t_d [pu] | banda_f")
    for linea in sorted({f["linea"] for f in validas}):
        de_linea = [f for f in validas if f["linea"] == linea]
        print(f"   {linea:6s}: {np.mean([f['s_caida'] for f in de_linea]):.3f} | "
              f"{np.mean([f['s_dw12'] for f in de_linea]):+.5f} | "
              f"{np.mean([f['p_banda_f'] for f in de_linea]):.3f}")

    return deteccion_ok and not fallidas and not terminadas


def guardar(filas, normalizacion):
    "Funcion que guarda normalizacion.json y cribado.csv en la carpeta del tamano. Devuelve la carpeta."
    carpeta = cfg.carpeta_tamano(normalizacion["tamano_mva"])
    carpeta.mkdir(parents=True, exist_ok=True)

    datos_json = {**normalizacion, "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
                  "parametros_base": cfg.PARAMETROS_BASE, "parametros_fijos": cfg.PARAMETROS_FIJOS}
    with open(carpeta / "normalizacion.json", "w", encoding="utf-8") as archivo:
        json.dump(datos_json, archivo, indent=2, ensure_ascii=False)

    pd.DataFrame(filas).to_csv(carpeta / "cribado.csv", index=False, sep=";", decimal=",")
    return carpeta

def cargar_normalizacion(tamano):
    "Funcion que lee la normalizacion del tamano indicado"
    with open(cfg.carpeta_tamano(tamano)/"normalizacion.json", encoding="utf-8") as archivo:
        return json.load(archivo)

# Corrida completa con el procedimiento del episodio, comparando con la normalizacion anterior
if __name__ == "__main__":
    try:
        anterior = cargar_normalizacion(cfg.TAMANO_REFERENCIA)
    except FileNotFoundError:
        anterior = None

    interfaz = InterfazPF()
    try:
        filas, norm = normalizar(interfaz, cfg.TAMANO_REFERENCIA)
        todo_bien = revisar(filas)
        carpeta = guardar(filas, norm)

        for clave, titulo in (("escalas_estado", "Escalas s del estado"),
                              ("referencias_M", "Valores M de la recompensa")):
            print(f"\n{titulo} (anterior -> nueva):")
            for nombre, nuevo in norm[clave].items():
                viejo = anterior[clave][nombre] if anterior else float("nan")
                cambio = 100 * (nuevo - viejo) / viejo if anterior else float("nan")
                print(f"   {nombre:7s}: {viejo:.6f} -> {nuevo:.6f}  ({cambio:+.2f} %)")

        print("\nArchivos guardados en:", carpeta)
        print("Resultado:", "TODO EN ORDEN" if todo_bien else "HAY PUNTOS PARA REVISAR")
    finally:
        interfaz.restaurar_base()
        print("Proyecto restaurado.")