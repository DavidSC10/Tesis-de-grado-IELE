"""
07_divergencia_real.py
Fuerza inestabilidad real (Ta negativo, Dp muy negativo) para ver:
  - si ComSim.Execute() devuelve un codigo de error,
  - cuando sale la frecuencia de 57,5-63 Hz (sin detenerse ahi),
  - si PowerFactory se recupera en la corrida siguiente.
Esquema del RL: despeje en 1,1 s y tramos de 0,2 s hasta 20 s.
"""
import sys
import math
import time

PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 Preview\Python\3.12"
PROYECTO = "Kundur Eolica RL"
NOMBRE_VSM = "VSM controller"
T_DESPEJE = 1.1
DT = 0.2
T_FIN = 20.0
F_MIN, F_MAX = 57.5, 63.0          # banda CREG 060 (segun el resumen)

PRUEBAS = [
    ("1. Base", None, None),
    ("2. Ta negativo", "Ta", "-6"),
    ("3. Dp muy negativo", "Dp", "-1000"),
    ("4. Base otra vez", None, None),
]
SENALES = ["c:w", "c:delta_w", "s:Pmeas"]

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
cominc = app.GetFromStudyCase("ComInc")
comsim = app.GetFromStudyCase("ComSim")
tstop_original = comsim.GetAttribute("tstop")
ventana = app.GetOutputWindow()


def limpiar():
    app.ResetCalculation()
    for e in carpeta_evt.GetContents("RL_*"):
        e.Delete()
    return len(carpeta_evt.GetContents("RL_*"))


def leer():
    vals = {}
    for s in SENALES:
        try:
            vals[s] = float(vsm.GetAttribute(s))
        except Exception:
            vals[s] = float("nan")
    return vals


def mensajes():
    try:
        lineas = [str(l) for l in (ventana.GetContent() or [])]
    except Exception as err:
        return [f"(no se pudo leer la ventana de salida: {err})"]
    claves = ("error", "warn", "advert", "diverg", "converg", "singular", "inconsist")
    return [l for l in lineas if any(k in l.lower() for k in claves)]


finales = {}
try:
    print("Proyecto:", PROYECTO, "| Eventos RL_ previos:", limpiar())

    for nombre, variable, valor in PRUEBAS:
        print(f"\n================ {nombre} ================")
        ventana.Clear()
        t_ini = time.perf_counter()

        cod_inc = cominc.Execute()
        print(f"ComInc -> {cod_inc}")
        if cod_inc != 0:
            print("Eventos RL_ restantes:", limpiar())
            continue

        comsim.SetAttribute("tstop", T_DESPEJE)
        cod = comsim.Execute()
        t_actual = T_DESPEJE
        if variable is not None and cod == 0:
            ev = carpeta_evt.CreateObject("EvtParam", f"RL_div_{variable}")
            ev.SetAttribute("time", T_DESPEJE)
            ev.SetAttribute("p_target", vsm)
            ev.SetAttribute("variable", variable)
            ev.SetAttribute("value", valor)

        t_fuera_banda = None
        f_extremos = [60.0, 60.0]
        motivo = "completo hasta 20 s" if cod == 0 else f"ComSim -> {cod} antes del despeje"
        tramo_max = 0.0
        while cod == 0 and t_actual < T_FIN - 1e-9:
            t_sig = round(min(t_actual + DT, T_FIN), 6)
            comsim.SetAttribute("tstop", t_sig)
            a = time.perf_counter()
            cod = comsim.Execute()
            tramo_max = max(tramo_max, time.perf_counter() - a)
            if cod != 0:
                motivo = f"ComSim -> {cod} al simular de {t_actual} a {t_sig} s"
                break
            t_actual = t_sig
            vals = leer()
            if not all(math.isfinite(v) for v in vals.values()):
                motivo = f"valor no finito en t = {t_actual} s: {vals}"
                break
            f = 60.0 * vals["c:delta_w"]
            f_extremos = [min(f_extremos[0], f), max(f_extremos[1], f)]
            if t_fuera_banda is None and not (F_MIN <= f <= F_MAX):
                t_fuera_banda = t_actual

        t_total = time.perf_counter() - t_ini
        final = leer()
        finales[nombre] = final
        print(f"Resultado: {motivo}")
        print(f"Tiempo total: {t_total:.2f} s | tramo mas lento: {tramo_max * 1000:.1f} ms")
        print(f"Frecuencia minima / maxima: {f_extremos[0]:.3f} / {f_extremos[1]:.3f} Hz")
        print("Salida de la banda 57,5-63 Hz: " +
              (f"en t = {t_fuera_banda} s" if t_fuera_banda else "nunca"))
        print("Ultimo valor leido: " +
              ", ".join(f"{s} = {v:.6g}" for s, v in final.items()))
        msgs = mensajes()
        if msgs:
            print(f"Mensajes de PowerFactory ({len(msgs)} en total):")
            mostrar = msgs if len(msgs) <= 8 else msgs[:4] + ["    ..."] + msgs[-4:]
            for m in mostrar:
                print("   ", m)
        print("Eventos RL_ restantes:", limpiar())

    print("\n================ Recuperacion ================")
    b1, b4 = finales.get("1. Base"), finales.get("4. Base otra vez")
    if b1 and b4:
        for s in SENALES:
            print(f"   {s:10s} base inicial = {b1[s]:.6g} | base final = {b4[s]:.6g} | "
                  f"diferencia = {b4[s] - b1[s]:+.2e}")
    else:
        print("   No se pudo comparar: alguna base no termino.")

finally:
    print("\nLimpieza final. Eventos RL_ restantes:", limpiar())
    comsim.SetAttribute("tstop", tstop_original)
    print("tstop de ComSim restaurado a", tstop_original)