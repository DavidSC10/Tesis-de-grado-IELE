"""
05_verificar_Ta_wc.py
Verifica que los EvtParam sobre "Ta" y "wc" cambien realmente esos parametros.
  Ta efectivo = s_w / d(delta_w)/dt          (Ta*d(delta_w)/dt = s_w)
  wc efectivo = damp / d(filt_w)/dt          (filtro: d(filt_w)/dt = (delta_w - filt_w)/wc)
Se estima por minimos cuadrados en ventanas de +-0,25 s.
Control en t = 3 s (antes del evento). Evento en t = 5 s.
"""
import sys
import numpy as np

PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 Preview\Python\3.12"
PROYECTO = "Kundur Eolica RL"
NOMBRE_VSM = "VSM controller"
NOMBRE_RES = "All calculations"
PRUEBAS = [("Ta", "9.5", 6.0), ("wc", "1.2", 0.5)]   # (variable, valor nuevo, valor base)
T_EVENTO = 5.0
T_CONTROL = 3.0
T_MEDIR = (6.5, 7.5, 8.5)
VENTANA = 0.25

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
    app.ResetCalculation()
    for e in carpeta_evt.GetContents("RL_*"):
        e.Delete()
    return len(carpeta_evt.GetContents("RL_*"))


def simular_hasta(t):
    comsim.SetAttribute("tstop", t)
    if comsim.Execute() != 0:
        raise RuntimeError(f"ComSim fallo al simular hasta {t} s")


def cargar(*variables):
    """Devuelve el tiempo y las series como arreglos, sin tiempos repetidos."""
    res.Load()
    n = res.GetNumberOfRows()
    cols = {v: res.FindColumn(vsm, v) for v in variables}
    faltan = [v for v, c in cols.items() if c < 0]
    if faltan:
        res.Release()
        raise RuntimeError(f"No estan en el ElmRes: {faltan}")
    t = np.array([res.GetValue(k, -1)[1] for k in range(n)])
    d = {v: np.array([res.GetValue(k, c)[1] for k in range(n)]) for v, c in cols.items()}
    res.Release()
    # quitar filas con tiempo repetido (instantes de eventos)
    keep = np.concatenate(([True], np.diff(t) > 1e-12))
    return t[keep], {v: s[keep] for v, s in d.items()}


def estimar(t, num, den_serie, tc):
    """Minimos cuadrados de num = K * d(den_serie)/dt en la ventana tc +- VENTANA."""
    deriv = np.gradient(den_serie, t)
    m = (t >= tc - VENTANA) & (t <= tc + VENTANA)
    x, y = deriv[m], num[m]
    if np.sum(x * x) < 1e-18:
        return float("nan")
    return float(np.sum(x * y) / np.sum(x * x))


try:
    print("Proyecto:", PROYECTO)
    print("Eventos RL_ previos tras limpieza:", limpiar())

    for variable, valor, base in PRUEBAS:
        print(f"\n================ Prueba: {variable} = {valor} en t = {T_EVENTO} s "
              f"(base {base}) ================")
        if cominc.Execute() != 0:
            raise RuntimeError("ComInc fallo")
        simular_hasta(T_EVENTO)
        ev = carpeta_evt.CreateObject("EvtParam", f"RL_test_{variable}")
        ev.SetAttribute("time", T_EVENTO)
        ev.SetAttribute("p_target", vsm)
        ev.SetAttribute("variable", variable)
        ev.SetAttribute("value", valor)
        simular_hasta(10.0)

        t, d = cargar("c:s_w", "c:delta_w", "c:damp", "c:filt_w")

        if variable == "Ta":
            num, serie = d["c:s_w"], d["c:delta_w"]
        else:
            ident = np.max(np.abs(d["c:damp"] - (d["c:delta_w"] - d["c:filt_w"])))
            print(f"Chequeo de identidad damp = delta_w - filt_w: error maximo = {ident:.2e}")
            if ident > 1e-6:
                print("   La identidad NO se cumple: la medicion de wc no es valida.")
            num, serie = d["c:damp"], d["c:filt_w"]

        for tc in (T_CONTROL,) + T_MEDIR:
            est = estimar(t, num, serie, tc)
            esperado = base if tc < T_EVENTO else float(valor)
            etiqueta = "control (antes del evento)" if tc < T_EVENTO else "despues del evento"
            print(f"   t = {tc:4.1f} s | {variable} efectivo = {est:8.4f} | esperado = "
                  f"{esperado:6.3f}   <- {etiqueta}")
        print("   Eventos RL_ restantes tras limpiar:", limpiar())

finally:
    print("\nLimpieza final. Eventos RL_ restantes:", limpiar())
    comsim.SetAttribute("tstop", tstop_original)
    print("tstop de ComSim restaurado a", tstop_original)