"""
13_verificacion_tamano.py
Proyecto "Kundur Baterias RL". Verifica si el tamano del BESS se puede cambiar
automaticamente y de forma correcta.

A) Solo lectura: tipo de TR_BESS (debe ser propio) y valores nominales de los medidores.
B) Para 550 MVA y luego 950 MVA:
   - cambia Snom/Pnom del convertidor, strn del tipo propio de TR_BESS y las bases de
     los medidores que valgan lo mismo que el tamano anterior;
   - arranque plano de 10 s (sin falla): Pmeas y velocidades deben quedar constantes;
   - falla de Line13 hasta 3 s: compara la potencia del convertidor en MW con Pmeas en pu
     para obtener la BASE EFECTIVA de Pmeas (debe coincidir con el tamano).
Al final deja 950 MVA en el convertidor y en TR_BESS (opcion A) y restaura los eventos.
"""
import sys
import numpy as np

PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 Preview\Python\3.12"
PROYECTO = "Kundur Baterias RL"
NOMBRE_RES = "All calculations"
NOMBRE_VSM = "VSM controller"
TAMANO_FINAL = 950.0
TAMANOS_PRUEBA = [550.0, 950.0]
ATR_MEDIDOR = ("Snom", "Sbase", "Pnom", "Inom", "Ibase", "Unom", "Ubase")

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
carpeta_evt = caso.GetContents("*.IntEvt", 1)[0]
res = next(r for r in caso.GetContents("*.ElmRes", 1) if r.loc_name == NOMBRE_RES)
cominc = app.GetFromStudyCase("ComInc")
comsim = app.GetFromStudyCase("ComSim")
tstop_original = comsim.GetAttribute("tstop")
vsm = next(o for o in app.GetCalcRelevantObjects("*.ElmDsl") if o.loc_name == NOMBRE_VSM)
conv = app.GetCalcRelevantObjects("*.ElmVscmono")[0]
trs = app.GetCalcRelevantObjects("*.ElmTr2")
tr_bess = next(t for t in trs if "BESS" in t.loc_name.upper())
tipo_bess = tr_bess.typ_id
gens = sorted(app.GetCalcRelevantObjects("*.ElmSym"), key=lambda g: g.loc_name)
eventos = {e.loc_name: e for e in carpeta_evt.GetContents()}
sc13, sw13 = eventos["SC_Line13"], eventos["SW_Line13"]


def leer(obj, attr):
    try:
        return obj.GetAttribute(attr)
    except Exception:
        return None


def simular(t_fin):
    app.ResetCalculation()
    if cominc.Execute() != 0:
        raise RuntimeError("ComInc fallo")
    comsim.SetAttribute("tstop", t_fin)
    if comsim.Execute() != 0:
        raise RuntimeError(f"ComSim fallo hasta {t_fin} s")


def series(pares):
    """pares: lista de (objeto, variable). Devuelve t y lista de arreglos."""
    res.Load()
    n = res.GetNumberOfRows()
    t = np.array([res.GetValue(k, -1)[1] for k in range(n)])
    out = []
    for obj, var in pares:
        c = res.FindColumn(obj, var)
        out.append(np.array([res.GetValue(k, c)[1] for k in range(n)]) if c >= 0 else None)
    res.Release()
    return t, out


# ======================================================================= A
print("Proyecto:", PROYECTO)
print("\n=========== A) Tipos de transformador y medidores ===========")
for t in trs:
    print(f"   {t.loc_name:8s} -> tipo: {t.typ_id.loc_name}")
comparten = [t.loc_name for t in trs if t.typ_id == tipo_bess]
print(f"   Tipo de TR_BESS: '{tipo_bess.loc_name}' | strn = {tipo_bess.GetAttribute('strn')} MVA "
      f"| usado por: {comparten}")
if comparten != [tr_bess.loc_name]:
    print("   ERROR: el tipo de TR_BESS lo comparten otros transformadores. Se detiene la Parte B.")
    sys.exit(1)

medidores = []
for patron in ("*.StaPqmea", "*.StaImea", "*.StaVmea"):
    for m in app.GetCalcRelevantObjects(patron):
        vals = {a: leer(m, a) for a in ATR_MEDIDOR}
        vals = {a: v for a, v in vals.items() if isinstance(v, (int, float))}
        medidores.append((m, vals))
        print(f"   {m.loc_name:40s} [{m.GetClassName()}] {vals}")

print(f"\n   Convertidor '{conv.loc_name}': Snom={conv.GetAttribute('Snom')}, "
      f"Pnom={conv.GetAttribute('Pnom')}, Inom={conv.GetAttribute('Inom')}")

# ======================================================================= B
original = {
    "Snom": conv.GetAttribute("Snom"), "Pnom": conv.GetAttribute("Pnom"),
    "strn": tipo_bess.GetAttribute("strn"),
    "medidores": [(m, dict(v)) for m, v in medidores],
    "sc13": sc13.outserv, "sw13": sw13.outserv,
}


def fijar_tamano(nuevo, anterior):
    conv.SetAttribute("Snom", nuevo)          # Pnom no se puede escribir: se reporta si sigue a Snom
    tipo_bess.SetAttribute("strn", nuevo)
    cambios = []
    for m, vals in medidores:
        for a, v in vals.items():
            if a in ("Snom", "Sbase", "Pnom") and abs(m.GetAttribute(a) - anterior) < 1e-6:
                m.SetAttribute(a, nuevo)
                cambios.append(f"{m.loc_name}.{a}")
            # Las bases de corriente (Inom, Ibase) solo se reportan en la Parte A;
            # no se cambian automaticamente hasta saber como estan definidas.
    return cambios


try:
    anterior = original["Snom"]
    for tam in TAMANOS_PRUEBA:
        print(f"\n=========== B) Tamano {tam:.0f} MVA ===========")
        cambios = fijar_tamano(tam, anterior)
        anterior = tam
        print(f"   Convertidor Snom={conv.GetAttribute('Snom')}, Pnom={conv.GetAttribute('Pnom')}, "
              f"Inom={conv.GetAttribute('Inom'):.4f} | TR_BESS strn={tipo_bess.GetAttribute('strn')}")
        print(f"   Bases de medidores cambiadas: {cambios if cambios else 'ninguna'}")

        # Arranque plano
        sc13.outserv, sw13.outserv = 1, 1
        simular(10.0)
        t, (pm, i_med, *vel) = series([(vsm, "s:Pmeas"),
                                       (app.GetCalcRelevantObjects("*.StaImea")[0], "s:i")] +
                                      [(g, "s:xspeed") for g in gens])
        dvel = max(np.ptp(v) for v in vel if v is not None)
        print(f"   Arranque plano: Pmeas en [{pm.min():+.2e}, {pm.max():+.2e}] | "
              f"variacion maxima de velocidad = {dvel:.2e} pu | i = {np.median(i_med):.4f} pu")

        # Falla de Line13 hasta 3 s: base efectiva de Pmeas
        sc13.outserv, sw13.outserv = 0, 0
        simular(3.0)
        t, (pm, p_mw, i_med) = series([(vsm, "s:Pmeas"), (conv, "m:P:busac:A"),
                                       (app.GetCalcRelevantObjects("*.StaImea")[0], "s:i")])
        m = (t > 1.15) & (np.abs(pm) > 0.02)
        if p_mw is not None and m.any():
            base = np.median(p_mw[m] / pm[m])
            print(f"   Falla Line13: base efectiva de Pmeas = P[MW]/Pmeas[pu] = {base:.1f} "
                  f"(esperado: {tam:.0f}, o {tam/3:.0f} si m:P:busac:A es por fase)")
        print(f"   Falla Line13: Pmeas min/max = {pm.min():+.3f}/{pm.max():+.3f} pu | "
              f"i max = {i_med.max():.3f} pu")

finally:
    pasos = [
        ("convertidor Snom", lambda: conv.SetAttribute("Snom", TAMANO_FINAL)),
        ("TR_BESS strn (opcion A)", lambda: tipo_bess.SetAttribute("strn", TAMANO_FINAL)),
        ("eventos Line13", lambda: (setattr(sc13, "outserv", original["sc13"]),
                                    setattr(sw13, "outserv", original["sw13"]))),
        ("calculo", lambda: app.ResetCalculation()),
        ("tstop", lambda: comsim.SetAttribute("tstop", tstop_original)),
    ]
    for m, vals in original["medidores"]:
        for a, v in vals.items():
            pasos.append((f"{m.loc_name}.{a}", lambda m=m, a=a, v=v: m.SetAttribute(a, v)))
    for nombre, paso in pasos:
        try:
            paso()
        except Exception as err:
            print(f"   No se pudo restaurar {nombre}: {err}")
    print(f"\nEstado final: convertidor Snom={conv.GetAttribute('Snom')}, Pnom={conv.GetAttribute('Pnom')}, "
          f"TR_BESS strn={tipo_bess.GetAttribute('strn')} (antes {original['strn']}), "
          f"SC/SW_Line13 fuera de servicio = {sc13.outserv}/{sw13.outserv}")