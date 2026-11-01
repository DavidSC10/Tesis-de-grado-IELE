"""
Nombre del Módulo: configuracion.py
Descripción: Archivo donde se van a almacenar todos los valores fijos en la tesis de ingenieria electronica, segun las
    configuraciones correspondientes a la plataforma de PowerFactory como sus objetos, escenarios, parametros, etc.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
from pathlib import Path # Facilita el manejo de rutas de archivos, util para Github.

# Rutas de PowerFactory y del proyecto.
PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 preview\Python\3.12"
PROYECTO = "Kundur Baterias RL"
CARPETA_TESIS = Path(__file__).resolve().parent
CARPETA_RESULTADOS = CARPETA_TESIS / "resultados"

# Nombres de objetos en PowerFactory.
NOMBRE_VSM = "VSM controller"
NOMBRE_PLANTA = "Plant Voltage Controller"
NOMBRE_RESULTADOS = "All calculations"
NOMBRE_TRAFO_BESS = "TR_BESS"
NOMBRE_MEDIDOR_CORRIENTE = "Medición corriente (N_PWM)"
GENERADORES = ["Gen1", "Gen2", "Gen3", "Gen4"]
AREA_1 = ["Gen1", "Gen2"]
AREA_2 = ["Gen3", "Gen4"]

# Variables de la VSM.
VAR_W = "c:w" # Velocidad de la VSM menos la de Gen3 [pu]
VAR_FREC_VSM = "c:delta_w" # Frecuencia de la VSM [pu]
VAR_ANGULO_VSM = "s:delta" # Angulo de la VSM [rad]
VAR_PMEAS = "s:Pmeas" # Potencia medida [pu de Snom]
VAR_PCMD = "s:Pcmd" # Potencia comandada [pu de Snom]

# Otras variables.
VAR_VMEAS = "s:Vmeas" # Tension en LOAD B (control de planta) [pu]
VAR_VELOCIDAD_GEN = "s:xspeed" # Velocidad de cada generador [pu]
VAR_ANGULO_GEN = "c:firel" # Angulo del rotor respecto a la referencia [grados]
VAR_CORRIENTE = "s:i" # Magnitud de la corriente del convertidor [pu]
NOMBRE_BARRA_POI = "LOAD B" # Barra donde se conecta el BESS
VAR_V_BARRA = "m:u" # Magnitud de la tension de una barra [pu]

# Atributos para cambiar el tamano del BESS.
ATRIBUTO_TAMANO_CONVERTIDOR = "Snom" # Potencia aparente del convertidor [MVA]
ATRIBUTO_TAMANO_TRAFO = "strn" # Potencia aparente del transformador del BESS [MVA]

# Prefijos de los nombres de los eventos.
PREFIJO_FALLA = "SC_" # Cortocircuitos
PREFIJO_APERTURA = "SW_" # Aperturas de lineas
PREFIJO_EVENTOS_RL = "RL_" # Eventos que crea el codigo

# Escenarios de la simulacion.
T_FALLA = 1 # Instante de la falla [s]
T_PREFALLA = 0.99 # Instante antes de la falla, para los valores de referencia [s]
RETARDO_DECISION = 0.1 # El agente decide 100 ms despues de abrir la linea [s]
T_FIN = 20 # Tiempo final de la simulacion [s]

LINEAS_ENTRENAMIENTO = ["Line13", "Line11", "Line3", "Line5"]
LINEAS_PRUEBA = ["Line8", "Line1"] # Nunca vistas en el entrenamiento

# Despejes del enfoque fijo.
RANGO_DESPEJE_FIJO = (0.08, 0.1) # Despejes normales del entrenamiento (sorteo continuo) [s]
DESPEJE_ROBUSTEZ_FIJO = 0.15 # Despeje de robustez [s]
PROB_ROBUSTEZ = 0.25 # Fraccion de episodios con 150 ms

# Despejes de las demas etapas.
DESPEJE_MIN = 0.08
DESPEJE_MAX = 0.1
DESPEJES_NORMALIZACION = [round(0.08 + 0.002*k, 3) for k in range(11)] # De 80 a 100 ms, cada 2 ms
DESPEJES_VALIDACION = [0.08, 0.09, 0.1]
DESPEJES_PRUEBA = [0.08, 0.09, 0.1]
DESPEJES_ROBUSTEZ = [0.12, 0.15]
DESPEJES_BARRIDO = [0.08, 0.09, 0.1]

# Caso para las graficas.
LINEA_FIGURAS = "Line13"
DESPEJE_FIGURAS = 0.1

# Parametros de la VSM.
PARAMETROS_BASE = {"Ta": 6, "Dp": 30, "wc": 0.5} # Ajuste a mano
PARAMETROS_FIJOS = {"Ddroop": 0, "kd": 20}
RANGOS_ACCION = {"Ta": (6, 20), # Inercia virtual, Ta = 2H [s]
                 "Dp": (1, 80), # Amortiguamiento [pu]
                 "wc": (0.2, 1)} # Constante de tiempo del filtro del amortiguamiento [s]
ORDEN_ACCION = ["Ta", "Dp", "wc"]
MARGEN_ACCION = 0 # Sin margen: la conversion usa la curva empinada
GANANCIA_ACCION = 2 # k de la conversion x = centro + semirrango*tanh(k*atanh(a))
PENDIENTE_ZETA = 2 # Pendiente lineal de la penalizacion del zeta por debajo del 8 %

# Deteccion local de la falla.
UMBRAL_FALLA = 0.9 # La falla empieza cuando la tension baja de este valor [pu]
VENTANA_DESPEJE = 0.3 # Tiempo maximo para buscar el despeje despues del inicio [s]
SALTO_MINIMO = 0.02 # Salto minimo de tension para dar la falla por despejada [pu]
TOLERANCIA_DETECCION = 0.011 # Error aceptado frente a los tiempos reales [s]

# Recompensa.
LAMBDA_ZETA = 10
UMBRAL_ZETA_ESCALON = 0.08 # Por debajo del 8 % se aplica el escalon
PENALIZACION_EXCESO = 0
VERSION_RECOMPENSA = "v9: escalon de zeta en 8 % + pendiente lineal 2; accion tanh empinada k=2 sin margen; robustez = supervivencia"
F_NOMINAL = 60 # [Hz]
VENTANA_ROCOF = 0.5 # Ventana para medir el RoCoF [s]
INERCIAS_H = {"Gen1": 6.5, "Gen2": 6.5, "Gen3": 6.175, "Gen4": 6.175} # Segun PES-TR18 [s]
PESOS = {"w": 0.25, "rocof": 0.25, "dw12": 0.5} # Pesos de los terminos de desempeno

LAMBDA_FUERTE = 10 # Penalizaciones de los limites
LIMITE_ROCOF = 1 # Proyecto CREG 701-098 [Hz/s]
LIMITE_CORRIENTE = 1.5 # Limite del convertidor [pu]
LIMITE_V_POSFALLA = 0.8 # Tension minima despues de la falla, CREG 025 [pu]
T_V_POSFALLA = 0.7 # Se mide 0,7 s despues del despeje [s]

LAMBDA_MODERADO = 1 # Penalizaciones de las bandas de operacion
BANDA_F = 0.2 # De 59,8 a 60,2 Hz, CREG 025 [Hz]
BANDA_V = 0.1 # De 0,9 a 1,1 pu, CREG 025 [pu]

# Terminacion anticipada del episodio.
F_MIN_TERMINACION = 57.5 # [Hz]
F_MAX_TERMINACION = 63 # [Hz]
ANGULO_MAX = 180 # Diferencia maxima entre los angulos de los generadores [grados]
C_DIV = 121 # Castigo por terminar el episodio
RECORTE_ESTADO = 5
ORDEN_ESTADO = ["w", "df", "rocof", "ddelta", "dp", "dv", "dw12", "caida"]

# Tamanos del BESS.
TAMANO_REFERENCIA = 950 # [MVA]
TAMANOS_BARRIDO = [950, 750, 550, 350, 150]
ZETA_MINIMA = 0.08 # Amortiguamiento minimo del modo entre areas (criterio de diseno)
TAMANOS_FIJO_ENTRENAMIENTO = [50, 150, 200, 300, 350, 500, 550, 600, 750, 800, 900, 950] # [MVA]
TAMANOS_FIJO_PRUEBA = [100, 250, 400, 450, 650, 700, 850] # Nunca vistos [MVA]
TAMANOS_FIJO_REFERENCIA = [50, 150, 350, 550, 750, 950] # Validacion y Optuna interpolado [MVA]
TAMANOS_DIMENSIONAMIENTO = [350]
SEMILLAS_DIMENSIONAMIENTO = [0, 1, 2]

def carpeta_tamano(tamano):
    "Funcion que devuelve la carpeta de resultados de un tamano del BESS"
    return CARPETA_RESULTADOS/f"{tamano}MVA"

# Entrenamiento.
SEMILLAS = [64] # Sorteada al azar entre 1 y 100
EPISODIOS = 5000
PESO_ROBUSTEZ = 0.25 # Peso de los escenarios de 150 ms (0,75 para los normales)
EPISODIOS_FIJO = 5000 # Cada episodio tiene 8 fallas
EXAMEN_CADA_FIJO = 125 # Episodios por bloque
EPISODIOS_INICIALES_FIJO = 50 # Episodios iniciales al azar
EPISODIOS_INICIALES = 200
VALIDAR_CADA = 250
VERIFICAR_CADA = 50
assert EPISODIOS % VALIDAR_CADA == 0

HIPERPARAMETROS_SAC = {"learning_rate": 3e-4, "buffer_size": 1000000, "batch_size": 256, "gamma": 0.99,
                       "ent_coef": "auto", "train_freq": 1, "gradient_steps": 8, "policy_kwargs": {"net_arch": [256, 256]}}

if __name__ == "__main__":
    print("Carpeta de la tesis:", CARPETA_TESIS)
    print("Carpeta de resultados:", CARPETA_RESULTADOS)