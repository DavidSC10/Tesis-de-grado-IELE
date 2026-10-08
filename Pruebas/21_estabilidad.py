"""
21_estabilidad.py
Por que se pierde el sincronismo con el BESS en fallas del area 1 (y sin el BESS no).
Compara variantes de la VSM en Line5 (120 ms) y Line1 (150 ms).
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica"))
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import iniciar_episodio, terminar_episodio


def resumen(nombre, t, datos, term):
    """Separacion angular entre areas (antes de terminar), potencia del BESS y frecuencia."""
    t_u = sn.quitar_repetidos(t, datos["ang_Gen1"])[0]
    ang = {g: sn.quitar_repetidos(t, datos[f"ang_{g}"])[1] for g in cfg.GENERADORES}
    separacion = (ang["Gen1"] + ang["Gen2"]) / 2 - (ang["Gen3"] + ang["Gen4"]) / 2
    hasta = t_u < (term["instante"] if term["terminado"] else np.inf)
    t_p, p = sn.quitar_repetidos(t, datos["pmeas"])
    falla = (t_p >= 1.0) & (t_p <= 2.5)
    estado = f"PIERDE SINCRONISMO en t = {term['instante']:.2f} s" if term["terminado"] else "estable"
    print(f"   {nombre:24s}: {estado:34s} | separacion maxima = {separacion[hasta].max():6.1f} grados | "
          f"P BESS en 1-2,5 s: {p[falla].min():+.3f} a {p[falla].max():+.3f} pu | "
          f"f max = {sn.frecuencia_coi(datos).max():.3f} Hz")


interfaz = InterfazPF()
try:
    norm = cargar_normalizacion(cfg.TAMANO_REFERENCIA)
    variantes = [("Sin BESS", None),
                 ("A mano (Ta = 6)", {})]

    for linea, despeje in [("Line5", 0.120), ("Line1", 0.150)]:
        print(f"\n=== {linea}, {despeje * 1000:.0f} ms ===")
        for nombre, cambios in variantes:
            interfaz.limpiar()
            interfaz.conectar_bess(cambios is not None)
            interfaz.preparar_escenario(linea, despeje)
            interfaz.fijar_parametros({**cfg.PARAMETROS_BASE, **cfg.PARAMETROS_FIJOS, **(cambios or {})})
            if not (interfaz.iniciar() and interfaz.simular_hasta(cfg.T_FIN)):
                print(f"   {nombre:24s}: la simulacion fallo")
                continue
            t, datos = interfaz.leer_resultados(interfaz.senales_episodio())
            resumen(nombre, t, datos, sn.terminacion(t, datos, 1.0))

        # Ta = 2 solo desde la decision (como si el agente pudiera elegirlo)
        # Variantes desde la decision (como si las eligiera el agente), DENTRO del rango permitido
        for accion in ({"Ta": 6.0, "Dp": 30.0, "wc": 0.5},
                       {"Ta": 6.0, "Dp": 15.0, "wc": 0.5},
                       {"Ta": 6.0, "Dp": 5.0, "wc": 0.5},
                       {"Ta": 6.0, "Dp": 1.0, "wc": 0.5},
                       {"Ta": 6.0, "Dp": 1.0, "wc": 2.0}):
            interfaz.restaurar_base()
            _, contexto = iniciar_episodio(interfaz, linea, despeje, norm["escalas_estado"])
            r = terminar_episodio(interfaz, contexto, accion, norm["referencias_M"], guardar_senales=True)
            t, datos = r["senales"]
            resumen(f"t_d: Dp={accion['Dp']:.0f}, wc={accion['wc']}", t, datos, r["terminacion"])
finally:
    interfaz.restaurar_base()
    print("\nProyecto restaurado. BESS conectado:", interfaz.bess_conectado())