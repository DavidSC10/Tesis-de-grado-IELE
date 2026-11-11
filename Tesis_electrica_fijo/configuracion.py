"""
Nombre del Módulo: configuracion.py
Descripción: Archivo donde se van a almacenar todos los valores fijos en la tesis de ingenieria electrica, segun las
    configuraciones correspondientes a la plataforma de PowerFactory como sus objetos, escenarios, parametros, etc.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
from pathlib import Path # Facilita el manejo de rutas de archivos, util para Github.

#Rutas de PowerFactory y del proyecto.
PF_PYTHON = r"C:\Program Files\DIgSILENT\PowerFactory 2026 preview\Python\3.12"
PROYECTO = "Kundur Eolica RL"
CARPETA_TESIS = Path(__file__).resolve().parent
CARPETA_RESULTADOS = CARPETA_TESIS / "resultados"

#Nombres de objetos en PowerFactory.
NOMBRE_VSM = "VSM controller"
NOMBRE_PLANTA = "Plant Voltage Controller"
NOMBRE_RESULTADOS = "All calculations"
NOMBRE_MEDIDOR_CORRIENTE = "Medición corriente (N_Gen4)"
NOMBRE_BARRA_POI = "G4" # Barra donde se conecta el parque
NOMBRE_TRAFO_PARQUE = "TR3" # Transformador entre el parque y el POI
GENERADORES = ["Gen1", "Gen2", "Gen3"]
AREA_1 = ["Gen1", "Gen2"]
AREA_2 = ["Gen3"]
INERCIAS_H = {"Gen1": 6.5, "Gen2": 6.5, "Gen3": 6.175} # Segun PES-TR18 [s]
S_BASE_PARQUE = 950 # Potencia del convertidor [MVA]

#Variables de la VSM.
VAR_W = "c:w" # Velocidad de la VSM menos la de Gen3 [pu]
VAR_FREC_VSM = "c:delta_w" # Frecuencia de la VSM [pu]
VAR_ANGULO_VSM = "s:delta" # Angulo de la VSM [rad]
VAR_PMEAS = "s:Pmeas" # Potencia medida [pu de 950 MVA]
VAR_PCMD = "s:Pcmd" # Potencia comandada [pu de 950 MVA]

#Variables del control de planta.
VAR_VMEAS = "s:Vmeas" # Tension en el POI [pu]
VAR_QMEAS = "s:Qmeas" # Reactiva medida en el convertidor [pu de 950 MVA]
VAR_QCMD = "s:Qcmd" # Reactiva comandada [pu de 950 MVA]

#Otras variables.
VAR_VELOCIDAD_GEN = "s:xspeed" # Velocidad de cada generador [pu]
VAR_ANGULO_GEN = "c:firel" # Angulo del rotor respecto a la referencia [grados]
VAR_CORRIENTE = "s:i" # Magnitud de la corriente del convertidor [pu]
VAR_V_BARRA = "m:u" # Magnitud de la tension de una barra [pu]
VAR_Q_POI = "m:Q:bushv" # Reactiva de TR3 del lado de 230 kV, negativa cuando el parque entrega [Mvar]

#Prefijos de los nombres de los eventos.
PREFIJO_FALLA = "SC_" # Cortocircuitos
PREFIJO_APERTURA = "SW_" # Aperturas de lineas
PREFIJO_EVENTOS_RL = "RL_" # Eventos que crea el codigo

#Escenarios de la simulacion.
T_FALLA = 1 # Instante de la falla [s]
T_PREFALLA = 0.99 # Instante antes de la falla, para los valores de referencia [s]
RETARDO_METRICAS = 0.1 # Las metricas se miden desde 100 ms despues del despeje [s]
T_FIN = 20 # Tiempo final de la simulacion [s]
PASO_FINO = 0.001 # Si una simulacion no converge con el paso normal, se repite con este paso de integracion [s]
LINEAS_ENTRENAMIENTO = ["Line13", "Line11", "Line3", "Line5"]
LINEAS_PRUEBA = ["Line8", "Line1"] # Nunca vistas en el entrenamiento
RANGO_DESPEJE = (0.08, 0.1) # Despejes normales por la proteccion principal [s]
PASO_FINO = 0.001 # Paso de integracion fino para cuando no converge el normal [s]S
DESPEJE_ROBUSTEZ = 0.15 # Despeje de la prueba de robustez [s]
DESPEJES_NORMALIZACION = [round(0.08 + 0.002*k, 3) for k in range(11)] # De 80 a 100 ms, cada 2 ms
DESPEJES_SELECCION = [0.08, 0.09, 0.1] # Para elegir el ajuste final de Optuna y del agente [s]
ESCENARIOS_SELECCION = [(linea, despeje) for linea in LINEAS_ENTRENAMIENTO for despeje in DESPEJES_SELECCION]

#Evaluacion final.
DESPEJES_PRUEBA_NIVEL_1 = [0.085, 0.095] # Despejes que ningun metodo uso para elegir [s]
DESPEJES_PRUEBA_NIVEL_3 = [0.08, 0.09, 0.1] # Para las lineas no vistas [s]
ESCENARIOS_PRUEBA = ([(linea, despeje, 1) for linea in LINEAS_ENTRENAMIENTO for despeje in DESPEJES_PRUEBA_NIVEL_1]
                     + [(linea, DESPEJE_ROBUSTEZ, 2) for linea in LINEAS_ENTRENAMIENTO + LINEAS_PRUEBA]
                     + [(linea, despeje, 3) for linea in LINEAS_PRUEBA for despeje in DESPEJES_PRUEBA_NIVEL_3])
TOLERANCIA = 0.05 # Variacion de cada parametro en la prueba de tolerancia, como fraccion de su rango
DESPEJES_TOLERANCIA = [0.09, DESPEJE_ROBUSTEZ] # Con las 6 lineas [s]
ESCALONES_CREG = [0.01, -0.01] # Escalones de dVref para la verificacion de la CREG 060 [pu]
T_ESCALON, T_FIN_ESCALON = 1, 30 # [s]
BANDA_ESCALON = 0.03 # Banda del Anexo 1 del Acuerdo CNO 2245
ORDEN_INDICADORES = ["rms_w", "rms_rocof", "rms_dw12", "rms_dv", "tiempo_q_saturada", "caida_v", "corriente_relativa"]
LINEA_FIGURAS, DESPEJE_FIGURAS = "Line13", 0.1 # Caso para las graficas y para dejar el proyecto en su estado base
#Prueba de la politica, el agente re-ajusta cuando la lista de contingencias crece a las 6 lineas.
ESCENARIOS_POLITICA = [(linea, despeje) for linea in LINEAS_ENTRENAMIENTO + LINEAS_PRUEBA for despeje in DESPEJES_SELECCION]
ESCENARIOS_VALIDACION_POLITICA = ([(linea, despeje) for linea in LINEAS_ENTRENAMIENTO + LINEAS_PRUEBA for despeje in DESPEJES_PRUEBA_NIVEL_1]
                                  + [(linea, DESPEJE_ROBUSTEZ) for linea in LINEAS_ENTRENAMIENTO + LINEAS_PRUEBA])
INTENTOS_POLITICA = 300 # Presupuesto de Optuna desde cero, fijado antes de ver resultados

#Linea base, ajuste a mano.
BASE_VSM = {"Ta": 6, "Dp": 10, "wc": 0.5, "Ki": 3}
BASE_PLANTA = {"Kq": 0.12}
FIJOS_VSM = {"Ddroop": 20, "kd": 20}
FIJOS_PLANTA = {"Kp": 0.01, "Kip": 5, "Qmax": 0.33, "Qmin": -0.33, "dVref": 0}

#Acciones del agente.
RANGOS_ACCION = {"Ta": (6, 20), # Inercia virtual, Ta = 2H [s]
                 "Dp": (1, 40), # Amortiguamiento [pu]
                 "wc": (0.2, 1), # Constante de tiempo del filtro del amortiguamiento [s]
                 "Ki": (2, 4), # Ganancia integral del lazo de reactiva de la VSM
                 "Kq": (0.06, 0.21)} # Estatismo tension reactiva de la planta [pu/pu]
ORDEN_ACCION = ["Ta", "Dp", "wc", "Ki", "Kq"]
ACCIONES_PLANTA = ["Kq"] # Las demas acciones van en la VSM
VARIACION_MAX = 0.1 # Variacion maxima por paso, como fraccion del rango de cada parametro
GANANCIA_ACCION = 2 # k de la conversion suave con tanh, el mismo de la electronica
PASOS_EPISODIO = 10 # Decisiones del agente por episodio
PROB_INICIO_BASE = 0.5 # Fraccion de episodios que empiezan en la linea base, los demas en un punto al azar
VECINDAD_INICIO = 0.2 # Los inicios al azar se sortean alrededor de la linea base, hasta esta fraccion del rango
RECORTE_RECOMPENSA = 1 # Para que las perdidas de sincronismo no tapen las mejoras pequenas.
RECORTE_ESTADO = 5 # Limite de los indicadores normalizados en el estado
VERIFICAR_CADA = 50 # Cada cuantos episodios se verifica que los parametros se aplicaron

#Entrenamiento del agente.
SEMILLA_AGENTE = 30 # Sorteada al azar entre 1 y 100
EPISODIOS = 500 # Se detuvo en el bloque 12 con la regla de parada, 6 bloques sin mejorar la nota del bloque 6
EPISODIOS_POR_BLOQUE = 25 # Al final de cada bloque se guarda el agente y se hace el examen
EPISODIOS_INICIALES = 20 # Episodios con acciones al azar antes de empezar a aprender
HIPERPARAMETROS_SAC = {"learning_rate": 3e-4, "buffer_size": 1000000, "batch_size": 256, "gamma": 0.99, "ent_coef": "auto", "train_freq": 1, "gradient_steps": 4, "policy_kwargs": {"net_arch": [256, 256]}}

#Deteccion local de la falla.
UMBRAL_FALLA = 0.9 # La falla empieza cuando la tension baja de este valor [pu]
VENTANA_DESPEJE = 0.3 # Tiempo maximo para buscar el despeje despues del inicio [s]
SALTO_MINIMO = 0.02 # Salto minimo de tension para dar la falla por despejada [pu]
TOLERANCIA_DETECCION = 0.011 # Error aceptado frente a los tiempos reales [s]

#Amortiguamiento del modo entre areas.
ZETA_MINIMA = 0.05 # Criterio de diseno
BANDA_MODO = (0.2, 0.8) # Frecuencias donde se busca el modo entre areas [Hz]
BANDA_MODO_LENTO = (0.05, 0.2) # Modo lento de frecuencia, solo se reporta [Hz]
FRACCION_ENERGIA = 0.1 # Energia minima de un modo frente al mayor de su banda para tenerlo en cuenta

#Limites y criterios de cumplimiento.
F_NOMINAL = 60 # [Hz]
VENTANA_ROCOF = 0.5 # Ventana para medir el RoCoF [s]
LIMITE_ROCOF = 1 # Generadores sincronos, Proyecto CREG 701-098 [Hz/s]
LIMITE_V_POSFALLA = 0.8 # Tension minima despues de la falla, CREG 025 [pu]
T_V_POSFALLA = 0.7 # Se mide 0,7 s despues del despeje [s]
LIMITE_CORRIENTE = 1.5 # Limite del convertidor, propuesta de XM [pu]
LIMITE_Q = 0.33 # Limite de Qcmd del control de planta [pu]

#Costo de cada falla.
PESOS = {"rms_w": 0.15, "rms_rocof": 0.15, "rms_dw12": 0.35, "rms_dv": 0.2, "tiempo_q_saturada": 0.15}
LAMBDA_FUERTE = 10 # Peso de los criterios que deben cumplirse
LAMBDA_MODERADO = 1 # Peso de las bandas de operacion
PENDIENTE_ZETA = 2 # Pendiente lineal de la penalizacion del zeta por debajo del minimo
BANDA_F = 0.2 # De 59,8 a 60,2 Hz, CREG 025 [Hz]
BANDA_V = 0.1 # De 0,9 a 1,1 pu, CREG 025 [pu]
C_DIV = 53 # Castigo por terminar antes de tiempo, se calcula con la prueba del orden de J

#Terminacion anticipada del episodio.
F_MIN_TERMINACION = 57.5 # CREG 025 y Proyecto CREG 701-098 [Hz]
F_MAX_TERMINACION = 63 # Proyecto CREG 701-098 [Hz]
ANGULO_MAX = 180 # Diferencia maxima entre los angulos de los generadores [grados]

if __name__ == "__main__":
    print("Carpeta de la tesis:", CARPETA_TESIS)
    print("Carpeta de resultados:", CARPETA_RESULTADOS)
    base = {**BASE_VSM, **BASE_PLANTA}
    for nombre in ORDEN_ACCION:
        minimo, maximo = RANGOS_ACCION[nombre]
        dentro = "dentro" if minimo <= base[nombre] <= maximo else "fuera"
        print(f"{nombre} de la linea base vale {base[nombre]}, {dentro} de su rango de {minimo} a {maximo}")