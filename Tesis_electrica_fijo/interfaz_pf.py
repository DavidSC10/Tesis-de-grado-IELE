"""
Nombre del Módulo: interfaz_pf.py
Descripción: Archivo que se encarga de enlazar PowerFactory con Python, esto para una mayor organizacion ya que los demas
    modulos utilizan este archivo para conectarse con el proyecto.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import sys
import numpy as np
import configuracion as cfg

sys.path.append(cfg.PF_PYTHON)
import powerfactory as pf

class InterfazPF:
    "Conexion de Python con PowerFactory y acceso a los objetos del proyecto eolico"
    def __init__(self): # Conecta y activa el proyecto
        try:
            self.app = pf.GetApplicationExt()
        except pf.ExitError as error:
            raise RuntimeError(f"No se pudo iniciar PF (Codigo {error.code})")
        if self.app.ActivateProject(cfg.PROYECTO) != 0:
            raise RuntimeError(f"No se pudo activar el proyecto {cfg.PROYECTO}")

        #Objetos del caso de estudio.
        self.caso = self.app.GetActiveStudyCase()
        self.cominc = self.app.GetFromStudyCase("ComInc")
        self.comsim = self.app.GetFromStudyCase("ComSim")
        self.carpeta_eventos = self.caso.GetContents("*.IntEvt", 1)[0]
        self.resultados = self._buscar(self.caso.GetContents("*.ElmRes", 1), cfg.NOMBRE_RESULTADOS)
        self.registradas = set() # Variables ya registradas en este proceso, para no volver a registrarlas

        #Objetos de la red.
        dsl = self.app.GetCalcRelevantObjects("*.ElmDsl")
        self.vsm = self._buscar(dsl, cfg.NOMBRE_VSM)
        self.planta = self._buscar(dsl, cfg.NOMBRE_PLANTA)
        self.trafo_parque = self._buscar(self.app.GetCalcRelevantObjects("*.ElmTr2"), cfg.NOMBRE_TRAFO_PARQUE)
        self.medidor_corriente = self._buscar(self.app.GetCalcRelevantObjects("*.StaImea"), cfg.NOMBRE_MEDIDOR_CORRIENTE)
        self.barra_poi = self._buscar(self.app.GetCalcRelevantObjects("*.ElmTerm"), cfg.NOMBRE_BARRA_POI)
        self.registrar_variable(self.barra_poi, cfg.VAR_V_BARRA)
        sincronas = self.app.GetCalcRelevantObjects("*.ElmSym")
        self.generadores = [self._buscar(sincronas, nombre) for nombre in cfg.GENERADORES]

        #Eventos.
        self.eventos = {e.loc_name: e for e in self.carpeta_eventos.GetContents()}

    #Funciones para ajustar y leer los parametros de la VSM y del control de planta.
    def _objeto_de(self, nombre):
        "Funcion que devuelve el objeto donde esta cada parametro, el control de planta o la VSM"
        return self.planta if nombre in {**cfg.BASE_PLANTA, **cfg.FIJOS_PLANTA} else self.vsm

    def fijar_parametros(self, valores):
        "Funcion que cambia los parametros que tengan un valor distinto, cada uno en su objeto"
        self.app.ResetCalculation()
        for nombre, valor in valores.items():
            objeto = self._objeto_de(nombre)
            if objeto.GetAttribute(nombre) != float(valor): # Solo se escribe lo que cambia, cada escritura en el proyecto es lenta
                objeto.SetAttribute(nombre, float(valor))

    def leer_parametros(self, nombres):
        "Funcion que devuelve un diccionario con el valor actual de los parametros pedidos"
        return {nombre: self._objeto_de(nombre).GetAttribute(nombre) for nombre in nombres}

        #Funciones para preparar los escenarios de falla y limpiar.
    def preparar_escenario(self, linea, despeje):
        "Funcion que activa la falla y la apertura de la linea dada"
        self.app.ResetCalculation()
        nombre_sc = cfg.PREFIJO_FALLA + linea
        nombre_sw = cfg.PREFIJO_APERTURA + linea
        if nombre_sc not in self.eventos or nombre_sw not in self.eventos:
            raise RuntimeError(f"No existen los eventos {nombre_sc} y {nombre_sw}")

        for nombre, evento in self.eventos.items():
            if nombre.startswith((cfg.PREFIJO_FALLA, cfg.PREFIJO_APERTURA)):
                servicio = 0 if nombre in (nombre_sc, nombre_sw) else 1
                if evento.outserv != servicio: # Solo se escribe lo que cambia, cada escritura en el proyecto es lenta
                    evento.outserv = servicio
        for nombre, t in ((nombre_sc, cfg.T_FALLA), (nombre_sw, round(cfg.T_FALLA + despeje, 6))):
            if self.eventos[nombre].GetAttribute("time") != t:
                self.eventos[nombre].SetAttribute("time", t)

    def escenario_activo(self):
        "Funcion que devuelve los eventos en servicio y el instante en que se activan"
        return {nombre: evento.GetAttribute("time") for nombre, evento in self.eventos.items()
                if nombre.startswith((cfg.PREFIJO_FALLA, cfg.PREFIJO_APERTURA)) and evento.outserv == 0}

    def sin_fallas(self):
        "Funcion que deja fuera de servicio todos los cortocircuitos y aperturas, para los ensayos sin falla"
        self.app.ResetCalculation()
        for nombre, evento in self.eventos.items():
            if nombre.startswith((cfg.PREFIJO_FALLA, cfg.PREFIJO_APERTURA)):
                evento.outserv = 1

    def limpiar(self):
        "Funcion que borra los eventos RL_ que quedaron de la simulacion anterior. Devuelve cuantos quedan"
        self.app.ResetCalculation()
        for evento in self.carpeta_eventos.GetContents(cfg.PREFIJO_EVENTOS_RL + "*"):
            evento.Delete()
        return len(self.carpeta_eventos.GetContents(cfg.PREFIJO_EVENTOS_RL + "*"))

    def crear_evento_parametro(self, objeto, variable, valor, t):
        "Funcion que crea un evento RL_ que cambia una variable de un objeto en el instante t"
        evento = self.carpeta_eventos.CreateObject("EvtParam", cfg.PREFIJO_EVENTOS_RL + variable)
        evento.SetAttribute("time", float(t))
        evento.SetAttribute("p_target", objeto)
        evento.SetAttribute("variable", variable)
        evento.SetAttribute("value", str(float(valor)))
        return evento

        #Funciones de simulacion.
    def iniciar(self):
        "Funcion que calcula las condiciones iniciales. Devuelve True si no hubo error"
        return self.cominc.Execute() == 0

    def simular_hasta(self, t):
        "Funcion que simula hasta el instante t. Devuelve True si no hubo error"
        self.comsim.SetAttribute("tstop", float(t))
        return self.comsim.Execute() == 0

    #Funciones de lectura de resultados y restauracion.
    def leer_resultados(self, senales):
        "Funcion que lee del archivo de resultados las senales pedidas"
        res = self.resultados
        res.Load()
        try:
            columnas = {}
            for nombre, (obj, var) in senales.items():
                col = res.FindColumn(obj, var)
                if col < 0:
                    raise RuntimeError(f"La variable '{var}' de '{obj.loc_name}' no esta registrada")
                columnas[nombre] = col
            n = res.GetNumberOfRows()
            t = np.array([res.GetValue(k, -1)[1] for k in range(n)])
            datos = {nombre: np.array([res.GetValue(k, col)[1] for k in range(n)]) for nombre, col in columnas.items()}
        finally:
            res.Release()
        return t, datos

    def senales_episodio(self):
        "Funcion que devuelve todas las senales que necesitan las metricas, la recompensa y la terminacion"
        senales = {"w": (self.vsm, cfg.VAR_W), "frec_vsm": (self.vsm, cfg.VAR_FREC_VSM), "angulo_vsm": (self.vsm, cfg.VAR_ANGULO_VSM),
                   "pmeas": (self.vsm, cfg.VAR_PMEAS), "pcmd": (self.vsm, cfg.VAR_PCMD), "vmeas": (self.planta, cfg.VAR_VMEAS),
                   "qmeas": (self.planta, cfg.VAR_QMEAS), "qcmd": (self.planta, cfg.VAR_QCMD), "q_poi": (self.trafo_parque, cfg.VAR_Q_POI),
                   "v_barra": (self.barra_poi, cfg.VAR_V_BARRA), "corriente": (self.medidor_corriente, cfg.VAR_CORRIENTE)}
        for gen in self.generadores:
            senales[f"vel_{gen.loc_name}"] = (gen, cfg.VAR_VELOCIDAD_GEN)
            senales[f"ang_{gen.loc_name}"] = (gen, cfg.VAR_ANGULO_GEN)
        return senales

    def senales_verificacion(self):
        "Funcion que devuelve las senales internas de la VSM para verificar los parametros aplicados"
        return {nombre: (self.vsm, f"c:{nombre}") for nombre in ("Pfric", "damp", "s_w", "delta_w", "filt_w")}

    def restaurar_base(self):
        "Funcion que deja el proyecto en su estado base, con la linea base y la falla de las graficas"
        self.limpiar()
        self.fijar_parametros({**cfg.BASE_VSM, **cfg.FIJOS_VSM, **cfg.BASE_PLANTA, **cfg.FIJOS_PLANTA})
        self.preparar_escenario(cfg.LINEA_FIGURAS, cfg.DESPEJE_FIGURAS)
        self.comsim.SetAttribute("tstop", cfg.T_FIN)

    def registrar_variable(self, obj, var):
        "Funcion que agrega una variable al archivo de resultados, solo la primera vez que se pide en este proceso"
        clave = (obj.GetFullName(), var)
        if clave not in self.registradas: # Registrarla otra vez no cambia nada y cada llamada tarda casi un segundo
            self.resultados.AddVariable(obj, var)
            self.registradas.add(clave)

    @staticmethod # No depende de self
    def _buscar(objetos, nombre):
        "Funcion que devuelve el objeto con ese nombre"
        for i in objetos:
            if i.loc_name == nombre:
                return i
        raise RuntimeError(f"No se encontro el objeto '{nombre}' en el proyecto")

#Prueba de la simulacion y la lectura de resultados.
if __name__ == "__main__":
    interfaz = InterfazPF()
    interfaz.restaurar_base()
    senales = {**interfaz.senales_episodio(), **interfaz.senales_verificacion()}
    for obj, var in senales.values():
        interfaz.registrar_variable(obj, var)
    print("Condiciones iniciales sin error:", interfaz.iniciar())
    print("Simulacion de 20 s sin error:", interfaz.simular_hasta(cfg.T_FIN))
    t, datos = interfaz.leer_resultados(senales)
    print(f"Se leyeron {len(senales)} senales con {len(t)} muestras, de {t[0]:.2f} a {t[-1]:.2f} s")
    antes = t < cfg.T_FALLA
    print(f"Antes de la falla la tension en el POI es {datos['vmeas'][antes][-1]:.4f} pu, la reactiva del convertidor "
          f"{datos['qmeas'][antes][-1]*cfg.S_BASE_PARQUE:.1f} Mvar, la reactiva en el POI {-datos['q_poi'][antes][-1]:.1f} Mvar "
          f"y la corriente {datos['corriente'][antes][-1]:.3f} pu")
    despues = t > cfg.T_FALLA + cfg.DESPEJE_FIGURAS
    print(f"Tension minima en el POI despues del despeje: {datos['v_barra'][despues].min():.3f} pu")