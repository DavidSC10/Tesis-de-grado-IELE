"""
04_decimales_y_tiempos.py
Parte 1: prueba del separador decimal en EvtParam.value.
         Dp efectivo = Pfric / damp (ambas en el ElmRes). Se prueban "12,5" y "12.5".
Parte 2: episodio de 20 s tipo Etapa 2 (1,1 s + 95 tramos de 0,2 s),
         creando 3 EvtParam por pausa con los valores de la linea base,
         leyendo estados desde el objeto y midiendo tiempos.
Limpia todos los eventos RL_ al inicio y al final.
"""
import sys
import time

PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 Preview\Python\3.12"
PROYECTO = "Kundur Eolica RL"
NOMBRE_VSM = "VSM controller"
NOMBRE_RES = "All calculations"
LINEA_BASE = {"Ta": "6", "Dp": "30", "wc": "0,5"}   # nombres segun el resumen

sys.path.append(PF_PYTHON)
import powerfactory as pf

try:
    app = pf.GetApplicationExt()
except pf.ExitError as e:
    print("No se pudo iniciar PowerFactory. Codigo:", e.code)
    sys.exit(1)
if app.ActivateProject(PROYECTO) != 0:
    print(f"No se pudo activar '{PROYECTO}'.")
    sys.exit(1)

caso = app.GetActiveStudyCase()
vsm = next(o for o in app.GetCalcRelevantObjects("*.ElmDsl") if o.loc_name == NOMBRE_VSM)
carpeta_evt = caso.GetContents("*.IntEvt", 1)[0]
res = next(r for r in caso.GetContents("*.ElmRes", 1) if r.loc_name == NOMBRE_RES)
cominc = app.GetFromStudyCase("ComInc")
comsim = app.GetFromStudyCase("ComSim")
tstop_original = comsim.GetAttribute("tstop")


def limpiar():
    """Reinicia el calculo y borra todos los eventos RL_. Devuelve cuantos quedan."""
    app.ResetCalculation()
    for e in carpeta_evt.GetContents("RL_*"):
        e.Delete()
    return len(carpeta_evt.GetContents("RL_*"))


def crear_evento(nombre, t, variable, valor):
    ev = carpeta_evt.CreateObject("EvtParam", nombre)
    ev.SetAttribute("time", t)
    ev.SetAttribute("p_target", vsm)
    ev.SetAttribute("variable", variable)
    ev.SetAttribute("value", valor)
    return ev


def simular_hasta(t):
    comsim.SetAttribute("tstop", t)
    if comsim.Execute() != 0:
        raise RuntimeError(f"ComSim fallo al simular hasta {t} s")


def cargar_columnas(*variables):
    res.Load()
    n = res.GetNumberOfRows()
    tiempos = [res.GetValue(k, -1)[1] for k in range(n)]
    cols = {v: res.FindColumn(vsm, v) for v in variables}
    faltan = [v for v, c in cols.items() if c < 0]
    if faltan:
        raise RuntimeError(f"No estan en el ElmRes: {faltan}")
    datos = {v: [res.GetValue(k, c)[1] for k in range(n)] for v, c in cols.items()}
    res.Release()
    return tiempos, datos


def valor_en(tiempos, serie, t):
    for k in range(1, len(tiempos)):
        if tiempos[k] >= t:
            t1, t2 = tiempos[k - 1], tiempos[k]
            if t2 <= t1:
                return serie[k]
            return serie[k - 1] + (serie[k] - serie[k - 1]) * (t - t1) / (t2 - t1)
    return serie[-1]


try:
    print("Proyecto:", PROYECTO)
    print("Eventos RL_ previos tras limpieza inicial:", limpiar())

    # ================================================================ PARTE 1
    print("\n================ PARTE 1: separador decimal ================")
    for texto in ("12,5", "12.5"):
        if cominc.Execute() != 0:
            raise RuntimeError("ComInc fallo")
        simular_hasta(5.0)
        ev = crear_evento("RL_decimal", 5.0, "Dp", texto)
        guardado = ev.GetAttribute("value")
        simular_hasta(10.0)
        tiempos, d = cargar_columnas("c:Pfric", "c:damp")

        print(f"\nvalue escrito = '{texto}' | value guardado = '{guardado}'")
        for t in (3.0, 6.5, 7.5, 8.5):
            pf_ = valor_en(tiempos, d["c:Pfric"], t)
            dm = valor_en(tiempos, d["c:damp"], t)
            dp = pf_ / dm if abs(dm) > 1e-6 else float("nan")
            etiqueta = "control (antes del evento, debe ser 30)" if t < 5 else "despues del evento"
            print(f"   t = {t:4.1f} s | Pfric = {pf_:+.6f} | damp = {dm:+.6f} "
                  f"| Dp efectivo = {dp:8.4f}   <- {etiqueta}")
        print("   Eventos RL_ restantes tras limpiar:", limpiar())

    # ================================================================ PARTE 2
    print("\n================ PARTE 2: episodio de 20 s ================")
    lecturas = []            # (t, Pmeas, w) leidos desde el objeto en cada pausa
    t_ini = time.perf_counter()
    if cominc.Execute() != 0:
        raise RuntimeError("ComInc fallo")
    simular_hasta(1.1)
    t_actual = 1.1
    pausas = 0
    t_eventos = 0.0
    t_lectura = 0.0
    while t_actual < 20.0 - 1e-9:
        # lectura del estado desde el objeto
        a = time.perf_counter()
        try:
            lecturas.append((t_actual, vsm.GetAttribute("s:Pmeas"), vsm.GetAttribute("c:w")))
        except Exception as err:
            if not lecturas:
                print("No se pudo leer desde el objeto:", err)
            lecturas.append((t_actual, None, None))
        t_lectura += time.perf_counter() - a

        # 3 eventos con los valores de la linea base
        a = time.perf_counter()
        for var, val in LINEA_BASE.items():
            crear_evento(f"RL_{var}_{pausas:03d}", t_actual, var, val)
        t_eventos += time.perf_counter() - a

        t_actual = round(min(t_actual + 0.2, 20.0), 6)
        simular_hasta(t_actual)
        pausas += 1
    t_total = time.perf_counter() - t_ini

    n_ev = len(carpeta_evt.GetContents("RL_*"))
    a = time.perf_counter()
    quedan = limpiar()
    t_limpieza = time.perf_counter() - a

    print(f"Pausas (decisiones): {pausas} | eventos creados: {n_ev}")
    print(f"Tiempo total del episodio:  {t_total:.2f} s")
    print(f"   por pausa (promedio):    {t_total / pausas * 1000:.1f} ms")
    print(f"   creando eventos (total): {t_eventos:.2f} s")
    print(f"   leyendo estados (total): {t_lectura:.3f} s")
    print(f"Limpieza de {n_ev} eventos:  {t_limpieza:.2f} s | quedan: {quedan}")

    # Comparar lecturas desde el objeto con el ElmRes
    if lecturas and lecturas[0][1] is not None:
        if cominc.Execute() != 0:
            raise RuntimeError("ComInc fallo")
        simular_hasta(20.0)
        tiempos, d = cargar_columnas("s:Pmeas", "c:w")
        print("\nLectura desde el objeto vs ElmRes (corrida de control sin eventos):")
        for i in (0, len(lecturas) // 2, len(lecturas) - 1):
            t, p, w = lecturas[i]
            print(f"   t = {t:5.2f} s | Pmeas obj = {p:.5f}  ElmRes = "
                  f"{valor_en(tiempos, d['s:Pmeas'], t):.5f} | w obj = {w:+.6f}  ElmRes = "
                  f"{valor_en(tiempos, d['c:w'], t):+.6f}")

finally:
    print("\nLimpieza final. Eventos RL_ restantes:", limpiar())
    comsim.SetAttribute("tstop", tstop_original)
    print("tstop de ComSim restaurado a", tstop_original)