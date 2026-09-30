"""
02_eventos.py
Muestra el detalle de cada evento del caso de estudio activo:
tiempo, objeto destino, variable y valor (para EvtParam).
Solo lectura: no modifica nada ni simula.
"""
import sys

PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 Preview\Python\3.12"
PROYECTO = "Kundur Eolica RL"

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


def leer(obj, attr):
    """Lee un atributo; si no existe en esta version, lo indica."""
    try:
        v = obj.GetAttribute(attr)
        if hasattr(v, "loc_name"):
            return v.GetFullName()
        return v
    except Exception:
        return "(atributo no disponible)"


for carpeta in caso.GetContents("*.IntEvt", 1):
    print("\nCarpeta:", carpeta.loc_name)
    for ev in carpeta.GetContents():
        print(f"\n  {ev.loc_name}  [{ev.GetClassName()}]  fuera de servicio: {ev.outserv}")
        print(f"     time      = {leer(ev, 'time')}")
        print(f"     p_target  = {leer(ev, 'p_target')}")
        if ev.GetClassName() == "EvtParam":
            print(f"     variable  = {leer(ev, 'variable')}")
            print(f"     value     = {leer(ev, 'value')}")

print("\nListo.")