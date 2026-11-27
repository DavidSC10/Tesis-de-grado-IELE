"""
Nombre del Módulo: exportar_senales.py
Descripción: Archivo que exporta las senales de los 4 ajustes de la prueba para las graficas, en las 6 lineas con 100 y 150 ms y
    en los escalones de la CREG 060. Guarda un csv por caso y si se interrumpe continua con lo que falta.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import pandas as pd
import configuracion as cfg
import senales as sn
from episodio import simular_falla, PARAMETROS_BASE
from barrido import cargar_referencias
from evaluar import fila_falla
from politica import ajustes_prueba
from interfaz_pf import InterfazPF

CARPETA = cfg.CARPETA_RESULTADOS / "senales"
LINEAS = cfg.LINEAS_ENTRENAMIENTO + cfg.LINEAS_PRUEBA
DESPEJES = (0.1, 0.15) # El peor despeje del rango normal y el de robustez

def guardar(t, datos, archivo):
    "Funcion que guarda las senales de un caso en un csv con el tiempo en la primera columna"
    pd.DataFrame({"t": t, **datos}).to_csv(archivo, index=False, sep=";", decimal=",")

def fallas(interfaz, metodo, ajuste, referencias):
    "Funcion que simula las fallas de un ajuste y guarda sus senales"
    for linea in LINEAS:
        for despeje in DESPEJES:
            archivo = CARPETA / metodo / f"{linea}_{round(despeje*1000)}ms.csv"
            if archivo.exists():
                continue
            r = simular_falla(interfaz, linea, despeje, ajuste, guardar_senales=True)
            f = fila_falla(r, referencias)
            estado = f"se detuvo por {f['causa']}" if f["terminado"] else "sobrevive"
            print(f"{linea} con {round(despeje*1000)} ms y {metodo} tiene J de {f['costo']:.3f} y {estado}")
            if "senales" in r:
                guardar(*r["senales"], archivo)
            else:
                print("   No hay senales para guardar")

def escalones(interfaz, metodo, ajuste):
    "Funcion que aplica los escalones de la CREG 060 igual que en evaluar y guarda sus senales"
    senales = {"q_poi": (interfaz.trafo_parque, cfg.VAR_Q_POI), "vmeas": (interfaz.planta, cfg.VAR_VMEAS),
               "qmeas": (interfaz.planta, cfg.VAR_QMEAS), "qcmd": (interfaz.planta, cfg.VAR_QCMD), "v_barra": (interfaz.barra_poi, cfg.VAR_V_BARRA)}
    for paso in cfg.ESCALONES_CREG:
        archivo = CARPETA / metodo / f"escalon_{paso}.csv"
        if archivo.exists():
            continue
        interfaz.limpiar()
        interfaz.sin_fallas()
        interfaz.fijar_parametros({**PARAMETROS_BASE, **ajuste})
        interfaz.crear_evento_parametro(interfaz.planta, "dVref", paso, cfg.T_ESCALON)
        for obj, var in senales.values():
            interfaz.registrar_variable(obj, var)
        if not interfaz.iniciar() or not interfaz.simular_hasta(cfg.T_FIN_ESCALON):
            print(f"El escalon de {paso} con {metodo} no se pudo simular")
            continue
        t, datos = interfaz.leer_resultados(senales)
        q = sn.tiempos_escalon(t, -datos["q_poi"])
        print(f"El escalon de {paso} con {metodo} responde en {q['tr']:.2f} s y se establece en {q['te']:.2f} s")
        guardar(t, datos, archivo)
    interfaz.limpiar()

if __name__ == "__main__":
    referencias = cargar_referencias()
    interfaz = InterfazPF()
    try:
        for metodo, ajuste in ajustes_prueba().items():
            (CARPETA / metodo).mkdir(parents=True, exist_ok=True)
            fallas(interfaz, metodo, ajuste, referencias)
            escalones(interfaz, metodo, ajuste)
    finally:
        interfaz.restaurar_base()