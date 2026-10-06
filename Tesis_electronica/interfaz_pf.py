"""
Nombre del Módulo: interfaz_pf.py
Descripción: Archivo que se encarga de enlazar PowerFactory con Python, esto para una mayor organizacion ya que los demas
    proyectos utilzian este modulo para vincularse realmente.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
import numpy as np
import configuracion as cfg

sys.path.append(cfg.PF_PYTHON)
import powerfactory as  pf

class InterfazPF:
    "Conexion de Python con PowerFactory y acceso a los objetos del proyecto BESS"
    def __init__(self): #Conecta y activa el proyecto.
        try:
            self.app = pf.GetApplicationExt()
        except pf.ExitError as error:
            raise RuntimeError(f"No se pudo iniciar PF (Codigo {error.code})")
        if self.app.ActivateProject(cfg.PROYECTO) != 0:
            raise RuntimeError(f"No se pudo activar el proyecto {cfg.PROYECTO}")

        #Objetos del caso de estudio utilizados dentro del proyecto.
        self.caso = self.app.GetActiveStudyCase()
        self.cominc = self.app.GetFromStudyCase("ComInc")
        self.comsim = self.app.GetFromStudyCase("ComSim")
        self.carpeta_eventos = self.caso.GetContents("*.IntEvt", 1)[0]
        self.resultados = self._buscar(self.caso.GetContents("*.ElmRes", 1), cfg.NOMBRE_RESULTADOS)

        #Objetos de la red utilizados dentro del proyecto.
        dsl = self.app.GetCalcRelevantObjects("*.ElmDsl")
        self.vsm = self._buscar(dsl, cfg.NOMBRE_VSM)
        self.planta = self._buscar(dsl, cfg.NOMBRE_PLANTA)
        self.convertidor = self.app.GetCalcRelevantObjects("*.ElmVscmono")[0]
        self.trafo_bess = self._buscar(self.app.GetCalcRelevantObjects("*.ElmTr2"), cfg.NOMBRE_TRAFO_BESS)
        self.medidor_corriente =  self._buscar(self.app.GetCalcRelevantObjects("*.StaImea"), cfg.NOMBRE_MEDIDOR_CORRIENTE)

        sincronas = self.app.GetCalcRelevantObjects("*.ElmSym")
        self.generadores = [self._buscar(sincronas, nombre) for nombre in cfg.GENERADORES]

        #Eventos.
        self.eventos = {e.loc_name: e for e in self.carpeta_eventos.GetContents()}

    #Funciones para ajustar tamano y parametros de la BESS
    def fijar_tamano(self, mva):
        "Funcion que cambia el tamano de la BESS (Trafo y PWM)"
        self.app.ResetCalculation()
        self.convertidor.SetAttribute(cfg.ATRIBUTO_TAMANO_CONVERTIDOR, float(mva))
        self.trafo_bess.typ_id.SetAttribute(cfg.ATRIBUTO_TAMANO_TRAFO, float(mva))

    def leer_tamano(self):
        "Funcion que devuelve las configs del tamano del BESS en MVA"
        return (self.convertidor.GetAttribute(cfg.ATRIBUTO_TAMANO_CONVERTIDOR), self.trafo_bess.typ_id.GetAttribute(cfg.ATRIBUTO_TAMANO_TRAFO))

    def fijar_parametros(self, valores):
        "Funcion que devuelve directamente los parametros de la VSM que se utilizaran como accciones"
        self.app.ResetCalculation()
        for nombre, valor in valores.items():
            self.vsm.SetAttribute(nombre, float(valor))

    def leer_parametros(self, nombres):
        "Funcion que devuelve un diccionario con el valor actual del parametro pedido."
        return {nombre: self.vsm.GetAttribute(nombre) for nombre in nombres}

    #Funciones para ajustar los escenarios de falla y su limpieza
    def preparar_escenario(self, linea, despeje):
        "Funcion que activa la falla y la apertura de la linea dados"
        self.app.ResetCalculation()
        nombre_sc = cfg.PREFIJO_FALLA + linea
        nombre_sw = cfg.PREFIJO_APERTURA + linea
        if nombre_sc not in self.eventos or nombre_sw not in self.eventos:
            raise RuntimeError(f"No existen los eventos {nombre_sc} y {nombre_sw}")

        for nombre, evento in self.eventos.items():
            if nombre.startswith((cfg.PREFIJO_FALLA, cfg.PREFIJO_APERTURA)):
                evento.outserv = 0 if nombre in (nombre_sc, nombre_sw) else 1

        self.eventos[nombre_sw].SetAttribute("time", cfg.T_FALLA)
        self.eventos[nombre_sc].SetAttribute("time", round(cfg.T_FALLA + despeje, 6))

    def escenario_activo(self):
        "Funcion que devuelve los eventos en servicio y el tiempo en el que se activa"
        return {nombre: evento.GetAttribute("time") for nombre, evento in self.eventos.items()
                if nombre.startswith((cfg.PREFIJO_FALLA, cfg.PREFIJO_APERTURA)) and evento.outserv == 0}
    
    def limpiar(self):  
        "Reinicia todo el sistema para que no queden los eventos RL almacenados en el sistema (El algoritmo ya los almacena)"
        self.app.ResetCalculation()
        for evento in self.carpeta_eventos.GetContents(cfg.PREFIJO_EVENTOS_RL + "*"):
            evento.Delete()
        return len(self.carpeta_eventos.GetContents(cfg.PREFIJO_EVENTOS_RL + "*"))

    #Funciones de simulacion y accion del agente de RL.
    def iniciar(self):
        "Funcion que calcula las condiciones iniciales. Devuelve True si no hubo error."
        return self.cominc.Execute() == 0 

    def simular_hasta(self, t):
        "Funcion que simula hasta el instante t, y devuelve True si no hubo error"
        self.comsim.SetAttribute("tstop", float(t))
        return self.comsim.Execute() == 0 

    def aplicar_accion(self, valores, t):
        "Funcion que crea un evento RL_ por cada parametro de la VSM utilziado en accion en el instante t"
        for nombre, valor in valores.items():
            evento = self.carpeta_eventos.CreateObject("EvtParam", cfg.PREFIJO_EVENTOS_RL + nombre)
            evento.SetAttribute("time", float(t))
            evento.SetAttribute("p_target", self.vsm)
            evento.SetAttribute("variable", nombre)
            evento.SetAttribute("value", str(float(valor)))

    #Funciones de lectura de resultados y restauracion
    def leer_resultados(self, senales):
        "Funcion que lee del archivo de resultados los datos pedidos"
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
        "Funcion que llama a todas las senales que necesita el estado, la recompensa y la terminacion en RL"
        senales = {"w": (self.vsm, cfg.VAR_W), "frec_vsm": (self.vsm, cfg.VAR_FREC_VSM),
                   "angulo_vsm": (self.vsm, cfg.VAR_ANGULO_VSM), "pmeas": (self.vsm, cfg.VAR_PMEAS),
                   "pcmd": (self.vsm, cfg.VAR_PCMD), "vmeas": (self.planta, cfg.VAR_VMEAS),
                   "corriente": (self.medidor_corriente, cfg.VAR_CORRIENTE),}

        for gen in self.generadores:
            senales[f"vel_{gen.loc_name}"] = (gen, cfg.VAR_VELOCIDAD_GEN)
            senales[f"ang_{gen.loc_name}"] = (gen, cfg.VAR_ANGULO_GEN)
        return senales

    def restaurar_base(self):
        "Deja el proyecto en su estado base, con los parametros hechos a mano."
        self.limpiar()
        self.fijar_tamano(cfg.TAMANO_REFERENCIA)
        self.fijar_parametros({**cfg.PARAMETROS_BASE, **cfg.PARAMETROS_FIJOS})
        self.preparar_escenario(cfg.LINEA_FIGURAS, cfg.DESPEJE_FIGURAS)
        self.comsim.SetAttribute("tstop", cfg.T_FIN)

    @staticmethod #Funcion utilitaria que no necesariamente depende de self.
    def _buscar(objetos, nombre):
        "Devuelve el objeto con ese nombre"
        for i in objetos:
            if i.loc_name == nombre:
                return i
        raise RuntimeError(f"No se encontro el objeto '{nombre}' en el proyecto")


# Prueba rapida (solo se ejecuta si corres este archivo directamente)
if __name__ == "__main__":
    interfaz = InterfazPF()
    interfaz.restaurar_base()

    # Mini episodio: decision en 1,2 s con Dp = 12,5
    interfaz.iniciar()
    interfaz.simular_hasta(1.2)
    interfaz.aplicar_accion({"Dp": 12.5}, 1.2)
    interfaz.simular_hasta(5.0)

    # Leer todas las senales del episodio
    t, datos = interfaz.leer_resultados(interfaz.senales_episodio())
    print(f"Filas leidas: {len(t)} | tiempo de {t[0]:.3f} a {t[-1]:.3f} s")
    print("Senales:", list(datos))

    # Comprobar que Dp cambio de verdad: Dp efectivo = Pfric / damp
    _, extra = interfaz.leer_resultados({"pfric": (interfaz.vsm, "c:Pfric"),
                                         "damp": (interfaz.vsm, "c:damp")})
    for instante in (1.15, 3.0):
        k = int(np.argmin(np.abs(t - instante)))
        print(f"t = {t[k]:.3f} s | Dp efectivo = {extra['pfric'][k] / extra['damp'][k]:.2f}")

    interfaz.restaurar_base()
    print("Proyecto restaurado. RL_ que quedan:", interfaz.limpiar())