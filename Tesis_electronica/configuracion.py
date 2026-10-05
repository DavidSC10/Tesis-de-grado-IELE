"""
Nombre del Módulo: configuracion.py
Descripción: Archivo donde se van a almacenar todos los valores fijos en la tesis de ingenieria electronica, segun las
    configuraciones correspondientes a la plataforma de PowerFactory como sus objetos, escenarios, parametros, etc.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
from pathlib import Path #Se importa la libreria Path para que sea mas facil utilizar las rutas de archivos, util para Github.

# Se enlazan las rutas de PowerFactory con Python.
PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 preview\Python\3.12"
PROYECTO = "Kundur Baterias RL"

CARPETA_TESIS = Path(__file__).resolve().parent
CARPETA_RESULTADOS = CARPETA_TESIS / "resultados"

if __name__ == "__main__":
    print("Carpeta de la tesis:", CARPETA_TESIS)
    print("Carpeta de resultados:", CARPETA_RESULTADOS)

# Nombres de objetos en PowerFactory.
NOMBRE_VSM = "VSM controller"
NOMBRE_PLANTA = "Plant Voltage Controller"
NOMBRE_RESULTADOS = "All calculations"
NOMBRE_TRAFO_BESS = "TR_BESS"
NOMBRE_MEDIDOR_CORRIENTE = "Medicion corriente (N_PWM)"
GENERADORES = ["Gen1", "Gen2", "Gen3", "Gen4"]


# Variables de la VSM:
VAR_W = "c:w" #Velocidad de la VSM - Gen3 [pu]
VAR_FREC_VSM = "c:delta_w" #Frecuencia de la VSM [pu]
VAR_ANGULO_VSM = "s:delta" #Agunlo de la VSM [rad]
VAR_PMEAS = "s:Pmeas" #Potencia medida [pu de Snom]
VAR_PCMD = "s:Pcmd" #Potencia comandada [pu de Snom]

# Otras variables:
VAR_VMEAS = "s:Vmeas" #Tension en LOAD B (Control de Planta)  [pu]
VAR_VELOCIDAD_GEN = "s:xspeed" #Velocidad de cada Generador [pu]
VAR_ANGULO_GEN = "c:firel"  #Angulo del rotor relativo a la referencia  [grados]
VAR_CORRIENTE = "s:i" #Magnitud de la corriente del convertidor [pu]

#Atributos para cambiar el tamano del BESS:
ATRIBUTO_TAMANO_CONVERTIDOR = "Snom"  #Cambiar el tamano del potencia aparente del convertidor  [MVA]
ATRIBUTO_TAMANO_TRAFO = "strn" #Cambiar el tamano de potencia reactiva del transformador conectado al BESS [MVA]

#Prefijos de nombres de los eventos (para mayor comodidad)
PREFIJO_FALLA = "SC_" #Eventos de Cortocircuito.
PREFIJO_APERTURA = "SW_" #Eventos de apertura de lineas.
PREFIJO_EVENTOS_RL = "RL_" #Eventos que crea el codigo de RL.

#Escenarios de la simulacion:
T_FALLA = 1 #Instante donde se genera la falla, siempre constante.
T_PREFALLA = 0.99 #Instante donde se toman los valores sin falla (referencias ideales).
RETARDO_DECISION =0.1 #El agente decide 100 ms despues de que se abre la linea, para recolectar informacion.
T_FIN = 20 #Tiempo final de la simulacion, siempre constante.

LINEAS_ENTRENAMIENTO = ["Line13", "Line11", "Line3", "Line1"]
LINEAS_PRUEBA = ["Line8", "Line5"]

#Duracion de la falla para entrenamiento:
DESPEJE_MIN = 0.08 #Duracion minima del despeje.
DESPEJE_MAX = 0.1 #Duracion maxima del despeje. 
DESPEJES_NORMALIZACION = [round(0.08 + 0.002*k, 3) for k in range(11)] #rangos de 80ms a 100ms para el despeje.
#Duracion de la falla para validacion, pruebas y robustez:
DESPEJE_VALIDACION = [0.08, 0.09, 0.1] #Duracion del despeje para validacion.
DESPEJE_PRUEBA = [0.08, 0.09, 0.1] #Duracion del despeje para pruebas.
DESPEJE_ROBUSTEZ = [0.120, 0.150] #Duracion del despeje para robustez.

#Casos para graficar:
LINEA_FIGURAS = "Line13" #Linea para graficar los resultados de la tesis.
DESPEJE_FIGURAS = 0.1 #Duracion del despeje para graficar los resultados de la tesis.


# Parametros de la VSM
PARAMETROS_BASE = {"Ta": 6, "Dp": 30, "wc": 0.5} #Valores por defecto (a mano) de la VSM.
PARAMETROS_FIJOS = {"Ddroop": 0, "kd":20}
RANGOS_ACCION = {    #Rangos de las acciones del agente de RL.
    "Ta": (2, 14), #Inercia virtual (Ta = 2H) [s]
    "Dp": (1, 40), #Tasa de amortiguamiento [pu] 
    "wc": (0.2, 2) #Constante de tiempo del filtro de amortiguamiento [s]
}
ORDEN_ACCION = ["Ta", "Dp", "wc"] #Orden de las acciones del agente de RL.

