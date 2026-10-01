"""
12_verificacion_bess.py
Proyecto "Kundur Baterias RL". Verifica lo que necesita la automatizacion:
  A) eventos SC_/SW_ (solo lectura)
  B) variables registradas: velocidades de los generadores, Vmeas, corriente (solo lectura)
  C) potencia nominal del convertidor y de TR_BESS (solo lectura; NO cambia nada)
  D) corrida de prueba con Line1 (apertura en 1,09 s) y deteccion por tension.
     Al final restaura los eventos como estaban.
"""
import sys
import numpy as np

PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 Preview\Python\3.12"
PROYECTO = "Kundur Baterias RL"
NOMBRE_RES = "All calculations"
NOMBRE_PLANTA = "Plant Voltage Controller"
LINEA_PRUEBA = "Line1"
T_APERTURA_PRUEBA = 1.09
UMBRAL_V = 0.9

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
dsls = {o.loc_name: o for o in app.GetCalcRelevantObjects("*.ElmDsl")}
planta = dsls.get(NOMBRE_PLANTA)


def leer(obj, attr):
    try:
        v = obj.GetAttribute(attr)
        return v.GetFullName() if hasattr(v, "loc_name") else v
    except Exception:
        return None


def columnas_de(obj):
    res.Load()
    cols = [res.GetVariable(c) for c in range(res.GetNumberOfColumns())
            if res.GetObject(c) == obj]
    res.Release()
    return cols


def simular_hasta(t):
    comsim.SetAttribute("tstop", t)
    if comsim.Execute() != 0:
        raise RuntimeError(f"ComSim fallo al simular hasta {t} s")


print("Proyecto:", PROYECTO)

# ===================================================================== A
print("\n=========== A) Eventos ===========")
eventos = {e.loc_name: e for e in carpeta_evt.GetContents()}
for nombre in sorted(eventos):
    e = eventos[nombre]
    destino = leer(e, "p_target")
    destino = destino.split("\\")[-1] if destino else "-"
    print(f"   {nombre:28s} [{e.GetClassName():9s}] fuera de servicio={e.outserv}  "
          f"time={leer(e, 'time')}  destino={destino}")

# ===================================================================== B
print("\n=========== B) Variables registradas en el ElmRes ===========")
app.ResetCalculation()
if cominc.Execute() != 0:
    raise RuntimeError("ComInc fallo")
simular_hasta(0.05)

gens = sorted(app.GetCalcRelevantObjects("*.ElmSym"), key=lambda g: g.loc_name)
for g in gens:
    print(f"   {g.loc_name:8s} (fuera de servicio={g.outserv}): {columnas_de(g)}")
if planta is not None:
    print(f"   {NOMBRE_PLANTA}: {columnas_de(planta)}")
else:
    print(f"   No se encontro '{NOMBRE_PLANTA}'.")

print("\n   Objetos candidatos a convertidor y medidores de corriente:")
for patron in ("*.ElmVsc", "*.ElmVscmono", "*.StaImea"):
    for o in app.GetCalcRelevantObjects(patron):
        print(f"   {o.loc_name:35s} [{o.GetClassName()}]: {columnas_de(o)}")

# ===================================================================== C
print("\n=========== C) Potencia nominal del convertidor y de TR_BESS (solo lectura) ===========")
for patron in ("*.ElmVsc", "*.ElmVscmono"):
    for o in app.GetCalcRelevantObjects(patron):
        print(f"   Convertidor: {o.loc_name} [{o.GetClassName()}]")
        for a in ("Snom", "sgn", "Pnom", "Unom", "Inom", "ngnum"):
            v = leer(o, a)
            if v is not None:
                print(f"      {a:6s} = {v}")
        tipo = leer(o, "typ_id")
        print(f"      typ_id = {tipo}")

trs = app.GetCalcRelevantObjects("*.ElmTr2")
tr_bess = next((t for t in trs if "BESS" in t.loc_name.upper()), None)
if tr_bess is None:
    print("   No se encontro un transformador con 'BESS' en el nombre.")
else:
    tipo = tr_bess.typ_id
    print(f"   Transformador: {tr_bess.loc_name} | fuera de servicio={tr_bess.outserv} | "
          f"tipo = {tipo.loc_name if tipo else None}")
    if tipo:
        for a in ("strn", "utrn_h", "utrn_l", "uktr", "pcutr"):
            v = leer(tipo, a)
            if v is not None:
                print(f"      {a:7s} = {v}")
        comparten = [t.loc_name for t in trs if t.typ_id == tipo]
        print(f"      Transformadores que usan este MISMO tipo: {comparten}")

# ===================================================================== D
print(f"\n=========== D) Corrida de prueba con {LINEA_PRUEBA} ===========")
sc_sw = {n: e for n, e in eventos.items() if n.startswith(("SC_", "SW_"))}
estado_original = {n: e.outserv for n, e in sc_sw.items()}
sw_prueba = sc_sw.get(f"SW_{LINEA_PRUEBA}")
sc_prueba = sc_sw.get(f"SC_{LINEA_PRUEBA}")
if sw_prueba is None or sc_prueba is None:
    print(f"   No se encontraron SC_{LINEA_PRUEBA} y SW_{LINEA_PRUEBA}.")
    sys.exit(1)
t_apertura_original = sw_prueba.GetAttribute("time")

try:
    for n, e in sc_sw.items():
        e.outserv = 0 if n in (f"SC_{LINEA_PRUEBA}", f"SW_{LINEA_PRUEBA}") else 1
    sw_prueba.SetAttribute("time", T_APERTURA_PRUEBA)
    print(f"   Activos: SC_{LINEA_PRUEBA} (t={sc_prueba.GetAttribute('time')}) y "
          f"SW_{LINEA_PRUEBA} (t={sw_prueba.GetAttribute('time')})")

    app.ResetCalculation()
    if cominc.Execute() != 0:
        raise RuntimeError("ComInc fallo")
    simular_hasta(3.0)

    res.Load()
    n = res.GetNumberOfRows()
    c_v = res.FindColumn(planta, "s:Vmeas")
    t = np.array([res.GetValue(k, -1)[1] for k in range(n)])
    v = np.array([res.GetValue(k, c_v)[1] for k in range(n)])
    res.Release()

    v_pre = float(np.interp(0.99, t, v))
    i_ini = int(np.argmax((t > 0.5) & (v < UMBRAL_V)))
    if v[i_ini] >= UMBRAL_V:
        print(f"   La tension nunca cayo por debajo de {UMBRAL_V} pu: deteccion local NO funciona aqui.")
    else:
        ventana = (np.arange(n) > i_ini) & (t <= t[i_ini] + 0.3)
        dv = np.diff(v)
        idx = np.where(ventana[1:])[0]
        k_salto = idx[np.argmax(dv[idx])]
        t_ini, t_desp = t[i_ini], t[k_salto + 1]
        v_min = float(np.min(v[i_ini:k_salto + 1]))
        print(f"   V antes de la falla (0,99 s): {v_pre:.4f} pu")
        print(f"   Inicio detectado (V < {UMBRAL_V}): t = {t_ini:.3f} s   (real: 1,000 s)")
        print(f"   Despeje detectado (salto de V = {dv[k_salto]:+.4f} pu): t = {t_desp:.3f} s   "
              f"(real: {T_APERTURA_PRUEBA:.3f} s)")
        print(f"   V minima durante la falla: {v_min:.4f} pu  -> caida = {v_pre - v_min:.4f} pu")
        print(f"   V en t_d = despeje + 0,1 s: {float(np.interp(t_desp + 0.1, t, v)):.4f} pu")

finally:
    for n, e in sc_sw.items():
        e.outserv = estado_original[n]
    sw_prueba.SetAttribute("time", t_apertura_original)
    app.ResetCalculation()
    comsim.SetAttribute("tstop", tstop_original)
    print("\n   Eventos restaurados:",
          {n: ("en servicio" if e.outserv == 0 else "fuera") for n, e in sorted(sc_sw.items())})
    print(f"   SW_{LINEA_PRUEBA} restaurado a t = {sw_prueba.GetAttribute('time')} | "
          f"tstop = {tstop_original}")