"""
03_validacion_tramos.py
Valida el mecanismo que usara el entorno de RL:
  ComInc -> ComSim hasta 5 s -> crear EvtParam (Dp = 5, t = 5 s)
  -> ComSim hasta 7,5 s -> ComSim hasta 10 s
y compara Pmeas y Pfric con la referencia manual (GUI) en 6,507 y 8,525 s.
Al final borra el evento RL_ creado y restaura el tiempo de parada de ComSim.
"""
import sys
import time

PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 Preview\Python\3.12"
PROYECTO = "Kundur Eolica RL"
NOMBRE_VSM = "VSM controller"
NOMBRE_RES = "All calculations"

# Referencia manual (GUI): t -> (Pmeas, Pfric)
REFERENCIA = {6.507: (0.7959, -0.01234), 8.525: (0.8331, -0.0003808)}
TOL_P = 2e-3      # tolerancia de comparacion (lecturas de cursor, 4 cifras)
TRAMOS = [5.0, 7.5, 10.0]   # tiempos de parada de cada tramo
T_EVENTO = 5.0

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
print("Proyecto:", PROYECTO, "| Caso:", caso.loc_name)

# ---------------------------------------------------------------- objetos
vsm = next((o for o in app.GetCalcRelevantObjects("*.ElmDsl")
            if o.loc_name == NOMBRE_VSM), None)
carpetas_evt = caso.GetContents("*.IntEvt", 1)
res = next((r for r in caso.GetContents("*.ElmRes", 1)
            if r.loc_name == NOMBRE_RES), None)
cominc = app.GetFromStudyCase("ComInc")
comsim = app.GetFromStudyCase("ComSim")

if vsm is None or not carpetas_evt or res is None:
    print("Falta un objeto: VSM =", vsm, "| eventos =", carpetas_evt, "| ElmRes =", res)
    sys.exit(1)
carpeta_evt = carpetas_evt[0]

# ---------------------------------------------------------------- chequeos previos
activos_param = [e for e in carpeta_evt.GetContents("*.EvtParam")
                 if e.outserv == 0 and not e.loc_name.startswith("RL_")]
if activos_param:
    print("Hay EvtParam de prueba EN SERVICIO:", [e.loc_name for e in activos_param])
    print("Ponlos fuera de servicio en PowerFactory y vuelve a correr.")
    sys.exit(1)

for e in carpeta_evt.GetContents("RL_*"):   # restos de corridas anteriores
    print("Borrando evento previo:", e.loc_name)
    e.Delete()

tstop_original = comsim.GetAttribute("tstop")   # nombre de atributo a confirmar
print("tstop original de ComSim:", tstop_original)

evento = None
try:
    # ------------------------------------------------------------ simulacion
    t0 = time.perf_counter()
    cod = cominc.Execute()
    print(f"\nComInc -> {cod}  ({time.perf_counter() - t0:.2f} s)")
    if cod != 0:
        raise RuntimeError("ComInc fallo")

    for i, t_fin in enumerate(TRAMOS):
        if i == 1:
            # Crear el evento en el instante actual (t = 5 s)
            evento = carpeta_evt.CreateObject("EvtParam", "RL_Dp_test")
            evento.SetAttribute("time", T_EVENTO)
            evento.SetAttribute("p_target", vsm)
            evento.SetAttribute("variable", "Dp")
            evento.SetAttribute("value", "5")
            print(f"Evento creado: {evento.loc_name} | time={evento.GetAttribute('time')} "
                  f"| variable={evento.GetAttribute('variable')} "
                  f"| value={evento.GetAttribute('value')}")

        comsim.SetAttribute("tstop", t_fin)
        t0 = time.perf_counter()
        cod = comsim.Execute()
        print(f"ComSim hasta {t_fin:>5.2f} s -> {cod}  ({time.perf_counter() - t0:.2f} s)")
        if cod != 0:
            raise RuntimeError(f"ComSim fallo en el tramo {i + 1}")

    # ------------------------------------------------------------ lectura de resultados
    res.Load()
    n = res.GetNumberOfRows()
    c_p = res.FindColumn(vsm, "s:Pmeas")
    c_f = res.FindColumn(vsm, "c:Pfric")
    print(f"\nElmRes: {n} filas | columna Pmeas={c_p} | columna Pfric={c_f}")
    if c_p < 0 or c_f < 0:
        print("\nNo se encontro alguna variable. Columnas del VSM en el ElmRes:")
        for col in range(res.GetNumberOfColumns()):
            if res.GetObject(col) == vsm:
                print(f"   columna {col}: {res.GetVariable(col)}")

    tiempos = [res.GetValue(k, -1)[1] for k in range(n)]
    print(f"Tiempo registrado: {tiempos[0]:.3f} s a {tiempos[-1]:.3f} s")

    def interpolar(col, t):
        for k in range(1, n):
            if tiempos[k] >= t:
                t1, t2 = tiempos[k - 1], tiempos[k]
                v1, v2 = res.GetValue(k - 1, col)[1], res.GetValue(k, col)[1]
                return v1 + (v2 - v1) * (t - t1) / (t2 - t1) if t2 > t1 else v2
        return None

    print("\n   t (s) | variable | Python     | GUI        | diferencia | resultado")
    todo_ok = True
    for t, (p_ref, f_ref) in REFERENCIA.items():
        for nombre, col, ref in (("Pmeas", c_p, p_ref), ("Pfric", c_f, f_ref)):
            if col < 0:
                print(f"  {t:6.3f} | {nombre:8s} | (no encontrada en el ElmRes)")
                todo_ok = False
                continue
            val = interpolar(col, t)
            dif = val - ref
            ok = abs(dif) <= TOL_P
            todo_ok &= ok
            print(f"  {t:6.3f} | {nombre:8s} | {val:10.5f} | {ref:10.5f} | {dif:+.5f}   | "
                  f"{'OK' if ok else 'DIFERENTE'}")
    res.Release()

    print("\nRESULTADO:", "VALIDADO" if todo_ok else "NO COINCIDE: revisar")

finally:
    # ------------------------------------------------------------ limpieza
    try:
        app.ResetCalculation()
        print("\nCalculo reiniciado (ResetCalculation).")
    except Exception as err:
        print("\nNo se pudo reiniciar el calculo:", err)
    if evento is not None:
        cod_del = evento.Delete()
        print(f"Delete() de RL_Dp_test -> {cod_del}  (0 = exito)")
    restantes = [e.loc_name for e in carpeta_evt.GetContents("RL_*")]
    print("Eventos RL_ que quedan en la carpeta:", restantes if restantes else "ninguno")
    try:
        comsim.SetAttribute("tstop", tstop_original)
        print("tstop de ComSim restaurado a", tstop_original)
    except Exception as err:
        print("No se pudo restaurar tstop:", err)