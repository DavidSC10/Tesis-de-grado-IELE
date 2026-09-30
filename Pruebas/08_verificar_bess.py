"""
08_verificar_bess.py
Verifica en "Kundur Baterias RL" que los EvtParam sobre Ta, Dp y wc cambien
realmente esos parametros del VSM (mismos metodos que en el eolico):
  Dp efectivo = Pfric / damp
  Ta efectivo = s_w / d(delta_w)/dt
  wc efectivo = damp / d(filt_w)/dt     (con chequeo damp = delta_w - filt_w)
Primero intenta leer los parametros directamente del objeto (lectura estatica).
"""
import sys
import numpy as np

PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 Preview\Python\3.12"
PROYECTO = "Kundur Baterias RL"
NOMBRE_VSM = "VSM controller"
NOMBRE_RES = "All calculations"
PRUEBAS = [("Ta", "9.5", 6.0), ("Dp", "12.5", 30.0), ("wc", "1.2", 0.5)]
T_EVENTO, T_CONTROL, T_MEDIR, VENTANA = 5.0, 3.0, (6.5, 7.5, 8.5), 0.25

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


def columnas_de(obj):
    res.Load()
    cols = [res.GetVariable(c) for c in range(res.GetNumberOfColumns())
            if res.GetObject(c) == obj]
    res.Release()
    return cols


def cargar(obj, *variables):
    res.Load()
    n = res.GetNumberOfRows()
    cols = {v: res.FindColumn(obj, v) for v in variables}
    faltan = [v for v, c in cols.items() if c < 0]
    if faltan:
        res.Release()
        raise RuntimeError(f"No estan en el ElmRes: {faltan}. Columnas: {columnas_de(obj)}")
    t = np.array([res.GetValue(k, -1)[1] for k in range(n)])
    d = {v: np.array([res.GetValue(k, c)[1] for k in range(n)]) for v, c in cols.items()}
    res.Release()
    keep = np.concatenate(([True], np.diff(t) > 1e-12))
    return t[keep], {v: s[keep] for v, s in d.items()}


def ls(t, y, x, tc):
    m = (t >= tc - VENTANA) & (t <= tc + VENTANA)
    xx, yy = x[m], y[m]
    return float(np.sum(xx * yy) / np.sum(xx * xx)) if np.sum(xx * xx) > 1e-18 else float("nan")


try:
    print("Proyecto:", PROYECTO, "| Eventos RL_ previos:", limpiar())

    print("\n--- Lectura estatica de parametros del VSM ---")
    for nombre in ("Ta", "Dp", "wc", "Ddroop", "Kp_Q", "Ki"):
        try:
            print(f"   {nombre:7s} = {vsm.GetAttribute(nombre)}")
        except Exception as err:
            print(f"   {nombre:7s} -> no se pudo leer ({err})")

    for variable, valor, base in PRUEBAS:
        print(f"\n======== Prueba: {variable} = {valor} en t = {T_EVENTO} s (base {base}) ========")
        if cominc.Execute() != 0:
            raise RuntimeError("ComInc fallo")
        simular_hasta(T_EVENTO)
        ev = carpeta_evt.CreateObject("EvtParam", f"RL_test_{variable}")
        ev.SetAttribute("time", T_EVENTO)
        ev.SetAttribute("p_target", vsm)
        ev.SetAttribute("variable", variable)
        ev.SetAttribute("value", valor)
        simular_hasta(10.0)

        t, d = cargar(vsm, "c:s_w", "c:delta_w", "c:damp", "c:filt_w", "c:Pfric")
        if variable == "Ta":
            y, x = d["c:s_w"], np.gradient(d["c:delta_w"], t)
        elif variable == "Dp":
            y, x = d["c:Pfric"], d["c:damp"]
        else:
            ident = np.max(np.abs(d["c:damp"] - (d["c:delta_w"] - d["c:filt_w"])))
            print(f"Identidad damp = delta_w - filt_w: error maximo = {ident:.2e}")
            y, x = d["c:damp"], np.gradient(d["c:filt_w"], t)

        for tc in (T_CONTROL,) + T_MEDIR:
            est = ls(t, y, x, tc)
            esperado = base if tc < T_EVENTO else float(valor)
            print(f"   t = {tc:4.1f} s | {variable} efectivo = {est:8.4f} | esperado = {esperado:6.3f}"
                  f"   <- {'control' if tc < T_EVENTO else 'despues del evento'}")
        print("   Eventos RL_ restantes tras limpiar:", limpiar())

finally:
    print("\nLimpieza final. Eventos RL_ restantes:", limpiar())
    comsim.SetAttribute("tstop", tstop_original)
    print("tstop de ComSim restaurado a", tstop_original)