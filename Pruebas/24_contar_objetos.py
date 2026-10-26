"""
24_contar_objetos.py
Diagnostico de la lentitud: cuenta los objetos del proyecto, de la carpeta de eventos
y de la papelera de reciclaje (si el API permite consultarla). No modifica nada.
"""
import sys
import collections
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica"))
from interfaz_pf import InterfazPF


def resumen_por_clase(objetos, titulo, cuantos=15):
    """Muestra el total de objetos y los tipos (clases) mas frecuentes."""
    clases = collections.Counter(o.GetClassName() for o in objetos)
    print(f"\n=== {titulo}: {len(objetos)} objetos ===")
    for clase, n in clases.most_common(cuantos):
        print(f"   {clase:20s} {n:8d}")


interfaz = InterfazPF()
app = interfaz.app

# 1) Todo el proyecto activo (recursivo)
proyecto = app.GetActiveProject()
print("Proyecto activo:", proyecto.loc_name)
resumen_por_clase(proyecto.GetContents("*", 1), "Proyecto completo")

# 2) La carpeta de eventos del caso de estudio activo
eventos = app.GetFromStudyCase("IntEvt")
contenido = eventos.GetContents()
print(f"\n=== Carpeta de eventos '{eventos.loc_name}': {len(contenido)} objetos ===")
for objeto in contenido[:20]:
    print(f"   {objeto.GetClassName():15s} {objeto.loc_name}")

# 3) La papelera de reciclaje (si el API la ofrece)
try:
    papelera = app.GetRecycleBin()
    resumen_por_clase(papelera.GetContents("*", 1), "Papelera de reciclaje")
except Exception as error:
    print(f"\nNo se pudo consultar la papelera desde el API: {error}")