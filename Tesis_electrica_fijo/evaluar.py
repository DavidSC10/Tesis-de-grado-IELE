"""
Nombre del Módulo: evaluar.py
Descripción: Archivo donde se evalua el ajuste final de cada metodo (linea base, Optuna y agente) con las 20 fallas de la prueba,
    la prueba de tolerancia y la verificacion de la CREG 060. Guarda un csv por metodo y prueba, y si se interrumpe continua
    con lo que falta.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import json
import pandas as pd
import configuracion as cfg
from barrido import ARCHIVO_AJUSTE, CARPETA_OPTUNA
import json
import pandas as pd
import configuracion as cfg
import senales as sn
from barrido import ARCHIVO_AJUSTE, CARPETA_OPTUNA, cargar_referencias
from episodio import simular_falla, PARAMETROS_BASE

CARPETA_EVALUACION = cfg.CARPETA_RESULTADOS / "evaluacion"
INTENTOS_PRESUPUESTO_B = 620 # Intentos de Optuna con el mismo presupuesto del agente hasta su bloque elegido
METODOS = ["agente", "optuna", "optuna_620", "linea_base"]
NOMBRES_PRUEBAS = {"prueba": "prueba de las 20 fallas", "tolerancia": "prueba de tolerancia", "creg": "verificacion de la CREG 060"}

def ajustes_por_metodo():
    "Funcion que devuelve el ajuste final de cada metodo, leido de los resultados de Optuna y del agente"
    ajustes = {"linea_base": {**cfg.BASE_VSM, **cfg.BASE_PLANTA}}
    with open(ARCHIVO_AJUSTE, encoding="utf-8") as f:
        ajustes["optuna"] = json.load(f)["mejor"]["parametros"]

    #Mejor de Optuna entre sus primeros 620 intentos.
    intentos = pd.read_csv(CARPETA_OPTUNA / "intentos.csv", sep=";", decimal=",")
    intentos = intentos[(intentos["state"] == "COMPLETE") & (intentos["number"] < INTENTOS_PRESUPUESTO_B)]
    mejor = intentos.loc[intentos["value"].idxmin()]
    ajustes["optuna_620"] = {p: mejor[f"params_{p}"] for p in cfg.ORDEN_ACCION}

    #Ajuste del agente en su bloque elegido.
    carpeta = cfg.CARPETA_RESULTADOS / "agente" / f"semilla_{cfg.SEMILLA_AGENTE}"
    with open(carpeta / "resumen.json", encoding="utf-8") as f:
        bloque = json.load(f)["mejor_bloque"]
    examenes = pd.read_csv(carpeta / "examenes.csv", sep=";", decimal=",")
    fila = examenes[examenes["bloque"] == bloque].iloc[0]
    ajustes["agente"] = {p: fila[p] for p in cfg.ORDEN_ACCION}
    return {metodo: {p: float(a[p]) for p in cfg.ORDEN_ACCION} for metodo, a in ajustes.items()}

def fila_falla(r, referencias, **extra):
    "Funcion que resume una falla en una fila con sus metricas, su costo y si cumple"
    fila = {**extra, "linea": r["linea"], "despeje": r["despeje"], "paso": r.get("paso"), "costo": sn.costo_falla(r, referencias)[0]}
    if r["error"] or r["divergio"]:
        return {**fila, "terminado": True, "causa": r["error"] or "divergencia", "cumple": False}
    m = r["metricas"]
    fila.update({c: m[c] for c in ("zeta", "f_modo", "zeta_lento", "f_lento", "pico_rocof", "v_min", "v_min_despues_700ms",
                                   "corriente_relativa", "tiempo_q_saturada", "f_min", "f_max", "terminado", "causa", "cumple_todo")})
    fila["cumple"] = (not m["terminado"]) if r["despeje"] > cfg.RANGO_DESPEJE[1] + 1e-9 else m["cumple_todo"] # Con 150 ms basta sobrevivir
    return fila

def prueba(interfaz, ajuste, referencias):
    "Funcion que simula el ajuste en las 20 fallas de la prueba"
    return pd.DataFrame([fila_falla(simular_falla(interfaz, linea, despeje, ajuste), referencias, nivel=nivel)
                         for linea, despeje, nivel in cfg.ESCENARIOS_PRUEBA])

def variaciones(ajuste):
    "Funcion que devuelve el ajuste sin variar y cada parametro mas o menos el 5 % de su rango, aunque salga del rango"
    lista = [("sin variar", dict(ajuste))]
    for p in cfg.ORDEN_ACCION:
        cambio = cfg.TOLERANCIA*(cfg.RANGOS_ACCION[p][1] - cfg.RANGOS_ACCION[p][0])
        lista += [(f"{p} menos 5 %", {**ajuste, p: ajuste[p] - cambio}), (f"{p} mas 5 %", {**ajuste, p: ajuste[p] + cambio})]
    return lista

def tolerancia(interfaz, ajuste, referencias):
    "Funcion que simula cada variacion del ajuste en las 6 lineas con 90 y 150 ms"
    filas = []
    for nombre, variado in variaciones(ajuste):
        for linea in cfg.LINEAS_ENTRENAMIENTO + cfg.LINEAS_PRUEBA:
            for despeje in cfg.DESPEJES_TOLERANCIA:
                filas.append(fila_falla(simular_falla(interfaz, linea, despeje, variado), referencias, variacion=nombre, **variado))
    return pd.DataFrame(filas)

def creg(interfaz, ajuste, referencias=None):
    "Funcion que aplica los escalones de dVref sin falla y mide la respuesta de la reactiva y de la tension en el POI"
    senales = {"q_poi": (interfaz.trafo_parque, cfg.VAR_Q_POI), "vmeas": (interfaz.planta, cfg.VAR_VMEAS)}
    filas = []
    for paso in cfg.ESCALONES_CREG:
        interfaz.limpiar()
        interfaz.sin_fallas()
        interfaz.fijar_parametros({**PARAMETROS_BASE, **ajuste})
        interfaz.crear_evento_parametro(interfaz.planta, "dVref", paso, cfg.T_ESCALON)
        for obj, var in senales.values():
            interfaz.registrar_variable(obj, var)
        if not interfaz.iniciar():
            filas.append({"escalon": paso, "error": "condiciones iniciales"})
            continue
        if not interfaz.simular_hasta(cfg.T_FIN_ESCALON):
            filas.append({"escalon": paso, "error": "simulacion"})
            continue
        t, datos = interfaz.leer_resultados(senales)
        q = sn.tiempos_escalon(t, -datos["q_poi"]) # Reactiva que entrega el parque al POI [Mvar]
        v = sn.tiempos_escalon(t, datos["vmeas"])
        filas.append({"escalon": paso, "error": "", **{f"q_{k}": x for k, x in q.items()}, **{f"v_{k}": x for k, x in v.items()},
                      "cumple_tr": q["tr"] is not None and q["tr"] < 2, "cumple_te": q["te"] < 10,
                      "cumple_oscilacion": q["oscilacion_final"] < cfg.BANDA_ESCALON})
    interfaz.limpiar()
    return pd.DataFrame(filas)

def leer(nombre, metodo):
    "Funcion que lee el csv de una prueba de un metodo"
    return pd.read_csv(CARPETA_EVALUACION / f"{nombre}_{metodo}.csv", sep=";", decimal=",")

def resumen():
    "Funcion que muestra en frases el resultado de cada metodo"
    for metodo in METODOS:
        p, t, c = leer("prueba", metodo), leer("tolerancia", metodo), leer("creg", metodo)
        normales, robustez = p[p["nivel"] != 2], p[p["nivel"] == 2]
        malas = ", ".join(f"{f['linea']} con {1000*f['despeje']:.0f} ms" for _, f in normales[~normales["cumple"]].iterrows())
        print(f"\nCon {metodo}, en la prueba cumple todo en {int(normales['cumple'].sum())} de {len(normales)} fallas normales, con zeta "
              f"minimo de {100*normales['zeta'].min():.2f} % y J promedio de {normales['costo'].mean():.3f}, y sobrevive "
              f"{int(robustez['cumple'].sum())} de {len(robustez)} fallas con 150 ms")
        if malas:
            print(f"   No cumple en {malas}")

        nominal = t[t["variacion"] == "sin variar"].set_index(["linea", "despeje"])["cumple"]
        no_resiste = [nombre for nombre, g in t[t["variacion"] != "sin variar"].groupby("variacion")
                      if (nominal & ~g.set_index(["linea", "despeje"])["cumple"]).any()]
        total = t["variacion"].nunique() - 1
        print(f"   En la tolerancia resiste {total - len(no_resiste)} de {total} variaciones" + (f", no resiste {', '.join(no_resiste)}" if no_resiste else ""))

        for _, f in c.iterrows():
            if pd.notna(f["error"]) and f["error"]: # Un error vacio se lee como nan
                print(f"   El escalon de {f['escalon']} no se pudo simular, fallo en {f['error']}")
                continue
            print(f"   Con el escalon de {f['escalon']} la reactiva responde en {f['q_tr']:.2f} s y se establece en {f['q_te']:.2f} s, "
                  f"y la tension se establece en {f['v_te']:.2f} s")

if __name__ == "__main__":
    from interfaz_pf import InterfazPF
    CARPETA_EVALUACION.mkdir(parents=True, exist_ok=True)
    ajustes, referencias = ajustes_por_metodo(), cargar_referencias()
    interfaz = InterfazPF()
    try:
        for metodo in METODOS:
            for nombre, funcion in (("prueba", prueba), ("tolerancia", tolerancia), ("creg", creg)):
                archivo = CARPETA_EVALUACION / f"{nombre}_{metodo}.csv"
                if archivo.exists():
                    print(f"La {NOMBRES_PRUEBAS[nombre]} con {metodo} ya estaba hecha")
                    continue
                funcion(interfaz, ajustes[metodo], referencias).to_csv(archivo, index=False, sep=";", decimal=",")
                print(f"Termino la {NOMBRES_PRUEBAS[nombre]} con {metodo}")
    finally:
        interfaz.restaurar_base()
    resumen()