"""
Nombre del Módulo: simular_gen4.py
Descripción: Archivo temporal que simula el caso original de Kundur, con Gen4 sincrono en lugar del parque, en las 6 lineas con 100 y
    150 ms. Guarda las senales y calcula el zeta, el RoCoF, la tension y el sincronismo con las mismas funciones de la prueba.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import pandas as pd
import configuracion as cfg
import senales as sn
import interfaz_pf as ipf

CARPETA = cfg.CARPETA_RESULTADOS / "senales" / "gen4_sincrono_pss"
cfg.PROYECTO = "Kundur Eolica RL Gen 4" # Proyecto con Gen4 en servicio y el parque fuera, sin tocar configuracion.py
LINEAS = cfg.LINEAS_ENTRENAMIENTO + cfg.LINEAS_PRUEBA
DESPEJES = (0.1, 0.15)

#Con Gen4 en servicio entra a los calculos del centro de inercia, del area 2 y del sincronismo.
cfg.GENERADORES = cfg.GENERADORES + ["Gen4"]
cfg.AREA_2 = cfg.AREA_2 + ["Gen4"]
cfg.INERCIAS_H = {**cfg.INERCIAS_H, "Gen4": cfg.INERCIAS_H["Gen3"]} # En Kundur Gen3 y Gen4 tienen la misma H

class InterfazGen4(ipf.InterfazPF):
    "Interfaz igual a la de la tesis pero sin buscar el parque, que esta fuera de servicio, y con Gen4"
    def __init__(self):
        try:
            self.app = ipf.pf.GetApplicationExt()
        except ipf.pf.ExitError as error:
            raise RuntimeError(f"No se pudo iniciar PF (Codigo {error.code})")
        if self.app.ActivateProject(cfg.PROYECTO) != 0:
            raise RuntimeError(f"No se pudo activar el proyecto {cfg.PROYECTO}")
        self.caso = self.app.GetActiveStudyCase()
        self.cominc = self.app.GetFromStudyCase("ComInc")
        self.comsim = self.app.GetFromStudyCase("ComSim")
        self.carpeta_eventos = self.caso.GetContents("*.IntEvt", 1)[0]
        self.resultados = self._buscar(self.caso.GetContents("*.ElmRes", 1), cfg.NOMBRE_RESULTADOS)
        self.registradas = set()
        self.barra_poi = self._buscar(self.app.GetCalcRelevantObjects("*.ElmTerm"), cfg.NOMBRE_BARRA_POI)
        self.registrar_variable(self.barra_poi, cfg.VAR_V_BARRA)
        sincronas = self.app.GetCalcRelevantObjects("*.ElmSym")
        self.generadores = [self._buscar(sincronas, nombre) for nombre in cfg.GENERADORES]
        self.eventos = {e.loc_name: e for e in self.carpeta_eventos.GetContents()}

def simular(interfaz, linea, despeje):
    "Funcion que simula una falla igual que simular_falla y devuelve el paso usado y las senales"
    interfaz.limpiar()
    interfaz.preparar_escenario(linea, despeje)
    senales = {"v_barra": (interfaz.barra_poi, cfg.VAR_V_BARRA)}
    for gen in interfaz.generadores:
        senales[f"vel_{gen.loc_name}"] = (gen, cfg.VAR_VELOCIDAD_GEN)
        senales[f"ang_{gen.loc_name}"] = (gen, cfg.VAR_ANGULO_GEN)
    for obj, var in senales.values():
        interfaz.registrar_variable(obj, var)
    paso_original = interfaz.cominc.GetAttribute("dtgrd")
    pasos = (cfg.PASO_FINO,) if linea in cfg.LINEAS_PASO_FINO else (paso_original, cfg.PASO_FINO)
    usado = None
    try:
        for paso in pasos:
            interfaz.app.ResetCalculation()
            interfaz.cominc.SetAttribute("dtgrd", paso)
            if interfaz.iniciar() and interfaz.simular_hasta(cfg.T_FIN):
                usado = paso
                break
    finally:
        interfaz.cominc.SetAttribute("dtgrd", paso_original)
    if usado is None:
        return None, None
    return usado, interfaz.leer_resultados(senales)

def metricas(t, datos):
    "Funcion que calcula con las funciones de la prueba lo que tiene sentido sin el parque"
    deteccion = sn.detectar_falla(t, datos["v_barra"])
    if not deteccion["valida"]:
        return {"error": "deteccion de la falla"}
    t_m = deteccion["t_despeje"] + cfg.RETARDO_METRICAS
    term = sn.terminacion(t, datos, t_m)
    r = {"error": "", "terminado": term["terminado"], "causa": term["causa"], "f_min": term["f_min"], "f_max": term["f_max"],
         "pico_rocof": sn.pico_rocof_generadores(t, datos, t_m),
         "v_min_despues_700ms": float(sn._tramo(t, datos["v_barra"], deteccion["t_despeje"] + cfg.T_V_POSFALLA)[1].min())}
    if not term["terminado"]:
        for sufijo, area in (("", cfg.AREA_2), ("_solo_gen3", ["Gen3"])):
            modo = sn.modo_dominante(t, sn.velocidad_coi(datos, cfg.AREA_1) - sn.velocidad_coi(datos, area), t_m)
            r[f"zeta{sufijo}"], r[f"f_modo{sufijo}"] = modo["zeta"], modo["f"]
    return r

def porcentaje(x):
    "Funcion que devuelve un zeta como texto en porcentaje, o sin dato"
    return f"{100*x:.2f} %" if x is not None else "sin dato"

if __name__ == "__main__":
    CARPETA.mkdir(parents=True, exist_ok=True)
    filas = []
    interfaz = InterfazGen4()
    try:
        for linea in LINEAS:
            for despeje in DESPEJES:
                ms = round(despeje*1000)
                paso, senales = simular(interfaz, linea, despeje)
                if senales is None:
                    print(f"{linea} con {ms} ms no se pudo simular")
                    filas.append({"linea": linea, "despeje": despeje, "error": "simulacion"})
                    continue
                t, datos = senales
                pd.DataFrame({"t": t, **datos}).to_csv(CARPETA / f"{linea}_{ms}ms.csv", index=False, sep=";", decimal=",")
                r = metricas(t, datos)
                filas.append({"linea": linea, "despeje": despeje, "paso": paso, **r})
                if r["error"]:
                    print(f"{linea} con {ms} ms fallo en la {r['error']}")
                elif r["terminado"]:
                    print(f"{linea} con {ms} ms se detuvo por {r['causa']}")
                else:
                    print(f"{linea} con {ms} ms tiene zeta de {porcentaje(r['zeta'])} (solo con Gen3 {porcentaje(r['zeta_solo_gen3'])}), "
                          f"RoCoF de {r['pico_rocof']:.2f} Hz/s, tension despues de 700 ms de {r['v_min_despues_700ms']:.3f} pu "
                          f"y frecuencia entre {r['f_min']:.2f} y {r['f_max']:.2f} Hz")
    finally:
        interfaz.limpiar()
    pd.DataFrame(filas).to_csv(CARPETA / "resumen_gen4.csv", index=False, sep=";", decimal=",")
    print(f"\nLas senales y el resumen quedaron en {CARPETA}")