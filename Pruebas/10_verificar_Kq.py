"""
10_verificar_Kq.py
Proyecto "Kundur Eolica RL". Verifica que un EvtParam sobre "Kq" del
Plant Voltage Controller cambie realmente el estatismo:
    Kq efectivo = oq / Qf     (oq = Kq * Qf, segun el resumen)
Evento Kq = 0.21 en t = 5 s (base 0.12). Control en t = 3 s.
"""
import sys
import numpy as np

PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 Preview\Python\3.12"
PROYECTO = "Kundur Eolica RL"
NOMBRE_PLANTA = "Plant Voltage Controller"
NOMBRE_RES = "All calculations"
KQ_NUEVO, KQ_BASE = "0.21", 0.12
T_EVENTO, T_CONTROL, T_MEDIR = 5.0, 3.0, (6.5, 7.5, 8.5)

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
planta = next(o for o in app.GetCalcRelevantObjects("*.ElmDsl") if o.loc_name == NOMBRE_PLANTA)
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


def valor_en(t, s, tc):
    return float(np.interp(tc, t, s))


try:
    print("Proyecto:", PROYECTO, "| Eventos RL_ previos:", limpiar())
    print("Kq guardado (lectura estatica):", planta.GetAttribute("Kq"))

    if cominc.Execute() != 0:
        raise RuntimeError("ComInc fallo")
    simular_hasta(T_EVENTO)
    ev = carpeta_evt.CreateObject("EvtParam", "RL_test_Kq")
    ev.SetAttribute("time", T_EVENTO)
    ev.SetAttribute("p_target", planta)
    ev.SetAttribute("variable", "Kq")
    ev.SetAttribute("value", KQ_NUEVO)
    simular_hasta(10.0)

    res.Load()
    n = res.GetNumberOfRows()
    c_oq, c_qf = res.FindColumn(planta, "c:oq"), res.FindColumn(planta, "c:Qf")
    t = np.array([res.GetValue(k, -1)[1] for k in range(n)])
    oq = np.array([res.GetValue(k, c_oq)[1] for k in range(n)])
    qf = np.array([res.GetValue(k, c_qf)[1] for k in range(n)])
    res.Release()
    keep = np.concatenate(([True], np.diff(t) > 1e-12))
    t, oq, qf = t[keep], oq[keep], qf[keep]

    print(f"\nEvento Kq = {KQ_NUEVO} en t = {T_EVENTO} s (base {KQ_BASE})")
    for tc in (T_CONTROL,) + T_MEDIR:
        o, q = valor_en(t, oq, tc), valor_en(t, qf, tc)
        esperado = KQ_BASE if tc < T_EVENTO else float(KQ_NUEVO)
        print(f"   t = {tc:4.1f} s | oq = {o:+.6f} | Qf = {q:+.6f} | Kq efectivo = {o / q:.4f} | "
              f"esperado = {esperado:.2f}   <- {'control' if tc < T_EVENTO else 'despues del evento'}")

finally:
    print("\nLimpieza final. Eventos RL_ restantes:", limpiar())
    comsim.SetAttribute("tstop", tstop_original)
    print("tstop de ComSim restaurado a", tstop_original)