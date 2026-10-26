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
NOMBRE_MEDIDOR_CORRIENTE = "Medición corriente (N_PWM)"
GENERADORES = ["Gen1", "Gen2", "Gen3", "Gen4"]
AREA_1 = ["Gen1", "Gen2"]
AREA_2 = ["Gen3", "Gen4"]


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

NOMBRE_BARRA_POI = "LOAD B" #Barra del punto de conexion del BESS
VAR_V_BARRA = "m:u" #Magnitud de la tension en una barra [pu]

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

LINEAS_ENTRENAMIENTO = ["Line13", "Line11", "Line3", "Line5"]
LINEAS_PRUEBA = ["Line8", "Line1"]

# Escenarios del enfoque fijo
RANGO_DESPEJE_FIJO = (0.08, 0.1) #Despejes normales del entrenamiento (sorteo continuo)
DESPEJE_ROBUSTEZ_FIJO = 0.15 #Despeje de robustez
PROB_ROBUSTEZ = 0.25 #Fraccion de episodios de entrenamiento con 150 ms

#Duracion de la falla para entrenamiento:
DESPEJE_MIN = 0.08 #Duracion minima del despeje.
DESPEJE_MAX = 0.1 #Duracion maxima del despeje. 
DESPEJES_NORMALIZACION = [round(0.08 + 0.002*k, 3) for k in range(11)] #rangos de 80ms a 100ms para el despeje.
#Duracion de la falla para validacion, pruebas y robustez:
DESPEJES_VALIDACION = [0.08, 0.09, 0.1] #Duracion del despeje para validacion.
DESPEJES_PRUEBA = [0.08, 0.09, 0.1] #Duracion del despeje para pruebas.
DESPEJES_ROBUSTEZ = [0.12, 0.15] #Duracion del despeje para robustez.
DESPEJES_BARRIDO = [0.08, 0.09, 0.1]   #Despejes del barrido y del mejor conjunto fijo

#Casos para graficar:
LINEA_FIGURAS = "Line13" #Linea utilizada para graficar los resultados de la tesis.
DESPEJE_FIGURAS = 0.1 #Tiempo de falla utilizado para los resultados de la tesis.


# Parametros de la VSM
PARAMETROS_BASE = {"Ta": 6, "Dp": 30, "wc": 0.5} #Valores por defecto (a mano) de la VSM.
PARAMETROS_FIJOS = {"Ddroop": 0, "kd":20}
RANGOS_ACCION = {    #Rangos de las acciones del agente de RL.
    "Ta": (6, 20), #Inercia virtual (Ta = 2H) [s]
    "Dp": (1, 80), #Tasa de amortiguamiento [pu] 
    "wc": (0.2, 1) #Constante de tiempo del filtro de amortiguamiento [s]
}
ORDEN_ACCION = ["Ta", "Dp", "wc"] #Orden de las acciones del agente de RL.
MARGEN_ACCION = 0 #Para que el agente pueda llegar a los bordes mas facilmente.
GANANCIA_ACCION = 2  
PENDIENTE_ZETA = 2

# Deteccion local de la falla.
UMBRAL_FALLA = 0.9 #Evidencia el inicio de la falla, cuando el umbral cae sobre ese valor [pu]
VENTANA_DESPEJE = 0.3 #Evidencia el tiempo maximo que el algoritmo identifica la caida de tension como falla. [s]
SALTO_MINIMO = 0.02 #Salto minimo de tension evidenciado para observar que la falla se despejo (se manipulara) [pu]
TOLERANCIA_DETECCION = 0.011 #Error de tolerancia aceptado frente a tiempos reales [s]

# Caracterizacion de las recompensas
LAMBDA_ZETA = 10
UMBRAL_ZETA_ESCALON = 0.08       # por debajo de 8 % se aplica el escalon (criterio con una cifra decimal)
PENALIZACION_EXCESO = 0     # penaliza la accion interna que se pasa del rango (elimina la zona plana del margen)
VERSION_RECOMPENSA = "v9: escalon de zeta en 8 % + pendiente lineal 2; accion tanh empinada k=2 sin margen; robustez = supervivencia"
F_NOMINAL = 60 #Frecuencia nominal del sistema [Hz]
VENTANA_ROCOF = 0.5 #Lapso de medicion en tiempo para evidenciar el RoCoF [s]
INERCIAS_H = {"Gen1": 6.5, "Gen2": 6.5, "Gen3": 6.175, "Gen4": 6.175} #Inercias de los generadores segun PES-TR18 [s]



PESOS = {"w": 0.25, "rocof": 0.25, "dw12": 0.5} #Pesos de los terminos de la recompensa, pueden ser modificados con Optuna.

LAMBDA_FUERTE = 10 #Penalizaciones fuertes frente a la violacion de los limites de la VSM.
LIMITE_ROCOF = 1 # Tomando como referencia el proyecto CREG 701-098 (no vigente) [Hz/s]
LIMITE_CORRIENTE = 1.5 # Limite del convertidor del BESS segun el proyecto CREG 701-098[pu] 
LIMITE_V_POSFALLA = 0.8 #Limite de tension en el bus de la VSM despues de la falla segun CREG 025 [pu]
T_V_POSFALLA = 0.7 #Tiempo medido 0.7 segundos despues de la falla para evaluar el limite de tension [s]

LAMBDA_MODERADO = 1 # Penalizaciones moderadas frente a limites en las bandas de operacion.
BANDA_F = 0.2 #Banda de frecuencia limite en el punto de operacion segun la CREG 025 (59,8 Hz a 60,2 Hz)[Hz] 
BANDA_V = 0.1 #Banda de tension limite en el punto de operacion segun la CREG 025 (0,9 a 1,1)[pu]

#Terminaciones del episodio anticipadamente
F_MIN_TERMINACION = 57.5 #Limite minimo de frecuencia definitivo segun la CREG 060 [Hz]
F_MAX_TERMINACION = 63 #Limite maximo de frecuencia definitivo segun la CREG 060 [Hz]
ANGULO_MAX = 180 #Diferencia maxima entre el angulo del area 1 y el area 2 [grados]
C_DIV = 121  #Castigo por terminar el episodio anticipadamente
RECORTE_ESTADO = 5 #Cada entrada normalizada tiene un limite maximo de +-5 pu en el rango establecido.
ORDEN_ESTADO = ["w", "df", "rocof", "ddelta", "dp", "dv", "dw12", "caida"]   # orden de las entradas del agente

#Tamanos del BESSF
TAMANO_REFERENCIA = 950 # Tamano base donde se valida toda la informacion [MVA]
TAMANOS_BARRIDO = [950, 750, 550, 350, 150] # Barrido que se hace para evaluar el tamano requerido de la BESS.
ZETA_MINIMA = 0.08 #Coeficiente de amortiguamiento minimo requerido entre areas.

TAMANOS_FIJO_ENTRENAMIENTO = [50, 150, 200, 300, 350, 500, 550, 600, 750, 800, 900, 950] # [MVA]
TAMANOS_FIJO_PRUEBA = [100, 250, 400, 450, 650, 700, 850] #[MVA] nunca vistos
TAMANOS_FIJO_REFERENCIA = [50, 150, 350, 550, 750, 950]    

TAMANOS_DIMENSIONAMIENTO = [350]   # [MVA] los que faltan (950 ya esta hecho)
SEMILLAS_DIMENSIONAMIENTO = [0, 1, 2] # semillas por tamano (fijadas de antemano)

def carpeta_tamano(tamano):
    "Funcion que devuelve una carpeta con los resultados del BESS segun su tamano" 
    return CARPETA_RESULTADOS/f"{tamano}MVA"

#Configuracion para el entrenamiento:
SEMILLAS = [64]
EPISODIOS = 5000

PESO_ROBUSTEZ = 0.25 # peso de los escenarios de 150 ms en la recompensa del episodio (0,75 para los normales)
EPISODIOS_FIJO = 5000 # episodios de entrenamiento (cada uno con 8 fallas)
EXAMEN_CADA_FIJO = 125 # episodios por bloque
EPISODIOS_INICIALES_FIJO = 50 # episodios iniciales al azar  

EPISODIOS_INICIALES = 200
VALIDAR_CADA = 250
VERIFICAR_CADA = 50
assert EPISODIOS % VALIDAR_CADA == 0

HIPERPARAMETROS_SAC = {"learning_rate": 3e-4, "buffer_size": 1_000_000, "batch_size": 256, "gamma": 0.99,
                       "ent_coef": "auto", "train_freq": 1, "gradient_steps": 8, "policy_kwargs": {"net_arch": [256, 256]},}

