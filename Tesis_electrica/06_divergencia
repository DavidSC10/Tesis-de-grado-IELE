"""
06_divergencia.py
Fuerza divergencias con parametros fuera de rango para ver como reacciona
PowerFactory: codigo de ComSim.Execute(), valores no finitos, tiempos, mensajes.
Esquema del RL: despeje en 1,1 s y tramos de 0,2 s hasta 20 s.
Limpia los eventos RL_ entre pruebas y al final.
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

PRUEBAS = [
    ("1. Base", None, None),
    ("2. Dp negativo", "Dp", "-40"),
    ("3. Ta muy pequeno", "Ta", "0.01"),
    ("4. Ta = 0", "Ta", "0"),
    ("5. wc = 0", "wc", "0"),
    ("6. Base otra vez", None, None),
]
SENALES = ["c:w", "c:delta_w", "s:Pmeas", "s:V"]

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

try:
    ventana = app.GetOutputWindow()          # no verificado en esta version
except Exception as err:
    ventana = None
    print("GetOutputWindow no disponible:", err)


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
    """Devuelve las lineas de la ventana de salida que parecen errores o advertencias."""
    if ventana is None:
        return []
    try:
        contenido = ventana.GetContent()
    except Exception as err:
        return [f"(no se pudo leer la ventana de salida: {err})"]
    lineas = [str(l) for l in (contenido or [])]
    claves = ("error", "warn", "advert", "diverg", "converg", "singular")
    return [l for l in lineas if any(k in l.lower() for k in claves)]


resumen = []
try:
    print("Proyecto:", PROYECTO, "| Eventos RL_ previos:", limpiar())

    for nombre, variable, valor in PRUEBAS:
        print(f"\n================ {nombre} ================")
        if ventana is not None:
            try:
                ventana.Clear()
            except Exception:
                pass

        t_ini = time.perf_counter()
        cod_inc = cominc.Execute()
        if cod_inc != 0:
            print(f"ComInc -> {cod_inc}: fallo la inicializacion")
            resumen.append((nombre, "ComInc fallo", 0.0, {}, 0.0))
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

        maximos = {s: 0.0 for s in SENALES}
        motivo = "completo hasta 20 s" if cod == 0 else f"ComSim -> {cod} en t = {t_actual} s"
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
            for s, v in vals.items():
                maximos[s] = max(maximos[s], abs(v))

        t_total = time.perf_counter() - t_ini
        final = leer()
        print(f"Resultado: {motivo}")
        print(f"Tiempo total: {t_total:.2f} s | tramo mas lento: {tramo_max * 1000:.1f} ms")
        print("Maximo |valor| en la prueba: " +
              ", ".join(f"{s} = {v:.4g}" for s, v in maximos.items()))
        print("Ultimo valor leido: " +
              ", ".join(f"{s} = {v:.6g}" for s, v in final.items()))
        msgs = mensajes()
        if msgs:
            print("Mensajes de PowerFactory (errores/advertencias):")
            for m in msgs[-10:]:
                print("   ", m)
        resumen.append((nombre, motivo, t_actual, final, t_total))
        print("Eventos RL_ restantes:", limpiar())

    # Comparar base inicial y base final
    print("\n================ Recuperacion ================")
    base1 = next(r for r in resumen if r[0].startswith("1."))
    base6 = next(r for r in resumen if r[0].startswith("6."))
    for s in SENALES:
        v1, v6 = base1[3].get(s, float("nan")), base6[3].get(s, float("nan"))
        print(f"   {s:10s} base inicial = {v1:.6g} | base final = {v6:.6g} | "
              f"diferencia = {v6 - v1:+.2e}")

finally:
    print("\nLimpieza final. Eventos RL_ restantes:", limpiar())
    comsim.SetAttribute("tstop", tstop_original)
    print("tstop de ComSim restaurado a", tstop_original)