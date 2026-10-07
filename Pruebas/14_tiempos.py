"""
14_tiempos.py (temporal)
1) Mide cuanto tarda cada parte de un episodio.
2) Revisa si la perdida de sincronismo detectada (wc = 2,0, Line11, 100 ms) es real
   o un salto de c:firel (envolvimiento de +-180 grados).
"""
import sys
import time
from pathlib import Path
import numpy as np

# Para poder importar los modulos de la tesis desde la carpeta Pruebas
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica"))
import configuracion as cfg
import senales as sn
from interfaz_pf import InterfazPF
from normalizacion import cargar_normalizacion
from episodio import detectar_despeje_en_linea, ejecutar_episodio

norm = cargar_normalizacion(cfg.TAMANO_REFERENCIA)
interfaz = InterfazPF()
try:
    # ---------------------------------------------------------------- 1) Tiempos
    print("=== 1) Tiempo de cada parte de un episodio (promedio de 3) ===")
    partes = {}
    for _ in range(3):
        marcas = [time.perf_counter()]
        interfaz.limpiar()
        interfaz.preparar_escenario("Line13", 0.100)
        interfaz.fijar_parametros({**cfg.PARAMETROS_BASE, **cfg.PARAMETROS_FIJOS})
        interfaz.iniciar()
        marcas.append(time.perf_counter())
        t_desp, _ = detectar_despeje_en_linea(interfaz)
        marcas.append(time.perf_counter())
        t_d = round(t_desp + cfg.RETARDO_DECISION, 6)
        interfaz.simular_hasta(t_d)
        marcas.append(time.perf_counter())
        interfaz.leer_resultados(interfaz.senales_episodio())
        marcas.append(time.perf_counter())
        interfaz.aplicar_accion({"Ta": 9.0, "Dp": 20.0, "wc": 1.0}, t_d)
        interfaz.simular_hasta(cfg.T_FIN)
        marcas.append(time.perf_counter())
        t, datos = interfaz.leer_resultados(interfaz.senales_episodio())
        marcas.append(time.perf_counter())
        interfaz.leer_resultados(interfaz.senales_verificacion())
        marcas.append(time.perf_counter())
        det = sn.detectar_falla(t, datos["vmeas"])
        sn.terminos_recompensa(t, datos, det, t_d)
        sn.terminacion(t, datos, t_d)
        marcas.append(time.perf_counter())

        nombres = ["preparar + condiciones iniciales", "deteccion en linea (pausas)", "simular hasta t_d",
                   "LECTURA hasta t_d", "accion + simular hasta 20 s", "LECTURA completa",
                   "LECTURA verificacion", "calculos (senales.py)"]
        for nombre, a, b in zip(nombres, marcas[:-1], marcas[1:]):
            partes.setdefault(nombre, []).append(b - a)

    total = sum(np.mean(v) for v in partes.values())
    for nombre, valores in partes.items():
        print(f"   {nombre:35s}: {np.mean(valores):6.3f} s  ({100 * np.mean(valores) / total:4.1f} %)")
    print(f"   {'TOTAL':35s}: {total:6.3f} s | filas del archivo de resultados: {len(t)}")

    # ---------------------------------------------------------------- 2) Sincronismo
    print("\n=== 2) Perdida de sincronismo: wc = 2,0, Line11, 100 ms ===")
    accion = {**cfg.PARAMETROS_BASE, "wc": 2.0}
    r = ejecutar_episodio(interfaz, "Line11", 0.100, accion, norm, guardar_senales=True)
    print("   terminacion:", r["terminacion"])
    t, datos = r["senales"]
    t_u = sn.quitar_repetidos(t, datos["ang_Gen1"])[0]
    angulos = np.array([sn.quitar_repetidos(t, datos[f"ang_{g}"])[1] for g in cfg.GENERADORES])
    dif = angulos.max(axis=0) - angulos.min(axis=0)
    saltos = np.abs(np.diff(angulos, axis=1)).max(axis=0)
    k = int(np.argmax(saltos))
    print(f"   mayor salto de un angulo entre dos muestras: {saltos[k]:.1f} grados en t = {t_u[k]:.3f} s")
    print("   (un salto de ~360 grados indicaria envolvimiento; uno de pocos grados, evolucion continua)")
    for instante in np.arange(1.0, 20.01, 1.0):
        j = int(np.argmin(np.abs(t_u - instante)))
        print(f"   t = {t_u[j]:5.2f} s | angulos = {np.round(angulos[:, j], 1)} | diferencia = {dif[j]:6.1f}")
finally:
    interfaz.restaurar_base()
    print("Proyecto restaurado.")