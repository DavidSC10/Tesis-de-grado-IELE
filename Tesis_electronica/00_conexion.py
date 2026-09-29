"""
00_conexion.py
Prueba de conexion con PowerFactory 2026 (modo motor) e inventario de
objetos del proyecto BESS. Solo lectura: no simula ni modifica nada.
"""
import sys
import time

# ---------------------------------------------------------------------
# AJUSTAR: ruta verificada en el Explorador de archivos (Paso 1)
PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 Preview\Python\3.12"
PROYECTO = "Kundur Eolica RL"
# ---------------------------------------------------------------------

print("Python:", sys.version)
sys.path.append(PF_PYTHON)
import powerfactory as pf

# 1) Arranque en modo motor
t0 = time.perf_counter()
try:
    app = pf.GetApplicationExt()
except pf.ExitError as e:
      print("No se pudo iniciar PowerFactory. Codigo:", e.code)
      sys.exit(1)
print(f"PowerFactory iniciado en {time.perf_counter() - t0:.1f} s")

# 2) Proyectos del usuario
usuario = app.GetCurrentUser()
print("\n--- Proyectos (IntPrj) ---")
for p in usuario.GetContents("*.IntPrj", 1):
    print("  ", p.GetFullName())

# 3) Activar el proyecto
if app.ActivateProject(PROYECTO) != 0:
    print(f"\nNo se pudo activar '{PROYECTO}'. Revisa el nombre en la lista anterior.")
    sys.exit(1)
prj = app.GetActiveProject()
print("\nProyecto activo:", prj.loc_name)

# 4) Casos de estudio
carpeta_casos = app.GetProjectFolder("study")
casos = carpeta_casos.GetContents("*.IntCase", 1) if carpeta_casos else []
print("\n--- Casos de estudio (IntCase) ---")
for c in casos:
    print("  ", c.loc_name)

caso = app.GetActiveStudyCase()
if caso is None and casos:
    casos[0].Activate()
    caso = app.GetActiveStudyCase()
    print("Ningun caso activo; se activo el primero de la lista.")
print("Caso activo:", caso.loc_name if caso else None)

# 5) Modelos compuestos y bloques DSL
print("\n--- ElmComp (modelos compuestos) ---")
for o in app.GetCalcRelevantObjects("*.ElmComp"):
    print(f"   {o.loc_name}   |  {o.GetFullName()}")

print("\n--- ElmDsl (bloques DSL) ---")
for o in app.GetCalcRelevantObjects("*.ElmDsl"):
    tipo = o.typ_id.loc_name if o.typ_id else "(sin tipo)"
    print(f"   {o.loc_name}   |  tipo: {tipo}  |  fuera de servicio: {o.outserv}")

# 6) Comandos, resultados y eventos del caso activo
#    (GetFromStudyCase crea el objeto si no existe; ComInc y ComSim siempre existen)
print("\n--- Comandos ---")
print("   ComInc:", app.GetFromStudyCase("ComInc").loc_name)
print("   ComSim:", app.GetFromStudyCase("ComSim").loc_name)

print("\n--- ElmRes (resultados) ---")
for r in caso.GetContents("*.ElmRes", 1):
    print("  ", r.loc_name)

print("\n--- Carpetas de eventos (IntEvt) y su contenido ---")
for carpeta in caso.GetContents("*.IntEvt", 1):
    print("  ", carpeta.loc_name)
    for ev in carpeta.GetContents():
        print(f"      {ev.loc_name}  [{ev.GetClassName()}]  fuera de servicio: {ev.outserv}")

print("\nInventario terminado.")
