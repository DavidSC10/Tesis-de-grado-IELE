"""
Nombre del Módulo: interfaz_pf.py
Descripción: Archivo que se encarga de enlazar PowerFactory con Python, esto para una mayor organizacion ya que los demas
    proyectos utilzian este modulo para vincularse realmente.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import sys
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

    @staticmethod #Funcion utilitaria que no necesariamente depende de self.
    def _buscar(objetos, nombre):
        "Devuelve el objeto con ese nombre"
        for i in objetos:
            if i.loc_name == nombre:
                return i
        raise RuntimeError(f"No se encontro el objeto '{nombre}' en el proyecto")

if __name__ == "__main__":
    interfaz = InterfazPF()
    print("Proyecto activo:", interfaz.app.GetActiveProject().loc_name)
    print("VSM:", interfaz.vsm.loc_name, "| Planta:", interfaz.planta.loc_name)
    print("Convertidor:", interfaz.convertidor.loc_name, "| Trafo:", interfaz.trafo_bess.loc_name)
    print("Generadores:", [g.loc_name for g in interfaz.generadores])
    print("Eventos:", sorted(interfaz.eventos))