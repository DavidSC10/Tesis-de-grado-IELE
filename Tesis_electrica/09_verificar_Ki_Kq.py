"""
09_verificar_Ki_Kq.py
Proyecto "Kundur Eolica RL".
Parte A: lectura estatica de parametros del VSM y del control de planta.
Parte B: Ki del PI de reactiva del VSM. Sin saturacion:
         d(delta_v)/dt = Kp*d(s_v)/dt + Ki*s_v,  s_v = Qcmd - Qmeas
         Se estiman Kp y Ki por minimos cuadrados. Evento Ki = 2 (base 3).
Parte C: lista las variables del Plant Voltage Controller registradas en el ElmRes
         (para decidir como medir Kq).
"""
import sys
import numpy as np

PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 Preview\Python\3.12"
PROYECTO = "Kundur Eolica RL"
NOMBRE_VSM = "VSM controller"
NOMBRE_PLANTA = "Plant Voltage Controller"
NOMBRE_RES = "All calculations"
KI_NUEVO, KI_BASE = "2", 3.0
T_EVENTO, T_CONTROL, T_MEDIR, VENTANA = 5.0, 3.0, (6.5, 7.5, 8.5), 0.25
LIM_AW = 0.5          # limite del anti-windup del PI de reactiva (segun el resumen)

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
dsls = {o.loc_name: o for o in app.GetCalcRelevantObjects("*.ElmDsl")}
vsm, planta = dsls[NOMBRE_VSM], dsls[NOMBRE_PLANTA]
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


try:
    print("Proyecto:", PROYECTO, "| Eventos RL_ previos:", limpiar())

    # ---------------------------------------------------------------- Parte A
    print("\n--- Parte A: lectura estatica de parametros ---")
    for obj, nombres in ((vsm, ("Kp_Q", "Kp", "Ki", "Kaw", "kd", "Ddroop")),
                         (planta, ("Kp", "Kip", "Ki", "Kq", "Qmin", "Qmax", "Kaw", "T", "T1"))):
        print(f"  {obj.loc_name}:")
        for nombre in nombres:
            try:
                print(f"     {nombre:6s} = {obj.GetAttribute(nombre)}")
            except Exception as err:
                print(f"     {nombre:6s} -> no se pudo leer ({err})")

    # ---------------------------------------------------------------- Parte B
    print(f"\n--- Parte B: Ki del VSM = {KI_NUEVO} en t = {T_EVENTO} s (base {KI_BASE}) ---")
    if cominc.Execute() != 0:
        raise RuntimeError("ComInc fallo")
    simular_hasta(T_EVENTO)
    ev = carpeta_evt.CreateObject("EvtParam", "RL_test_Ki")
    ev.SetAttribute("time", T_EVENTO)
    ev.SetAttribute("p_target", vsm)
    ev.SetAttribute("variable", "Ki")
    ev.SetAttribute("value", KI_NUEVO)
    simular_hasta(10.0)

    t, d = cargar(vsm, "c:delta_v", "s:Qcmd", "s:Qmeas")
    s_v = d["s:Qcmd"] - d["s:Qmeas"]
    y = np.gradient(d["c:delta_v"], t)
    x1 = np.gradient(s_v, t)
    for tc in (T_CONTROL,) + T_MEDIR:
        m = (t >= tc - VENTANA) & (t <= tc + VENTANA)
        sat = np.max(np.abs(d["c:delta_v"][m])) >= LIM_AW - 1e-6
        A = np.column_stack([x1[m], s_v[m]])
        (kp, ki), *_ = np.linalg.lstsq(A, y[m], rcond=None)
        esperado = KI_BASE if tc < T_EVENTO else float(KI_NUEVO)
        print(f"   t = {tc:4.1f} s | Kp est = {kp:7.4f} | Ki est = {ki:7.4f} | Ki esperado = "
              f"{esperado:4.1f} | max|s_v| = {np.max(np.abs(s_v[m])):.2e}"
              f"{' | SATURADO' if sat else ''}")
    print("   Eventos RL_ restantes tras limpiar:", limpiar())

    # ---------------------------------------------------------------- Parte C
    print(f"\n--- Parte C: variables de '{NOMBRE_PLANTA}' en el ElmRes ---")
    if cominc.Execute() != 0:
        raise RuntimeError("ComInc fallo")
    simular_hasta(1.0)
    cols = columnas_de(planta)
    print("   " + (", ".join(cols) if cols else "(ninguna registrada)"))

finally:
    print("\nLimpieza final. Eventos RL_ restantes:", limpiar())
    comsim.SetAttribute("tstop", tstop_original)
    print("tstop de ComSim restaurado a", tstop_original)