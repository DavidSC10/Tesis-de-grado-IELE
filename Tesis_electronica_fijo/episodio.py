"""
Nombre del Módulo: episodio.py
Descripción: Archivo donde se va a ejecutar un episodio completo, tal y como lo haria un agente. Se utilizara en el barrido, 
    el entorno de RL y la evaluacion.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
"""
import numpy as np
import configuracion as cfg
import senales as sn

PASO_DETECCION = 0.005 # Avance entre lecturas de la tension durante la falla.

def detectar_despeje_en_linea(interfaz):
    "Funcion que simula hasta la falla y avanza en pasos de PASO_DETECCION durante la falla, hasta el despeje"
    if not interfaz.simular_hasta(cfg.T_FALLA):
        return None, 0
    t = cfg.T_FALLA
    v_anterior = interfaz.planta.GetAttribute(cfg.VAR_VMEAS)
    hubo_falla = False
    pausas = 0
    t_limite = cfg.T_FALLA + cfg.VENTANA_DESPEJE

    while t < t_limite:
        t = round(t + PASO_DETECCION, 6)
        if not interfaz.simular_hasta(t):
            return None, pausas
        pausas += 1
        v = interfaz.planta.GetAttribute(cfg.VAR_VMEAS)
        if not hubo_falla:
            hubo_falla = v <cfg.UMBRAL_FALLA
        elif v - v_anterior >= cfg.SALTO_MINIMO:
            return t, pausas
        v_anterior = v
    return None, pausas

def iniciar_episodio(interfaz, linea, despeje, escalas):
    "Funcion que prepara el escenario y simula hasta t_d con los parametros base. Devuelve estado normalizado y su contexto"
    interfaz.limpiar()
    interfaz.preparar_escenario(linea, despeje)
    interfaz.fijar_parametros({**cfg.PARAMETROS_BASE, **cfg.PARAMETROS_FIJOS})
    contexto = {"linea": linea, "despeje": despeje, "error": ""}

    if not interfaz.iniciar():
        contexto["error"] = "condiciones iniciales"
        return None, contexto
    t_despeje, pausas = detectar_despeje_en_linea(interfaz)
    if t_despeje is None:
        contexto["error"] = "deteccion en linea"
        return None, contexto
    t_d = round(t_despeje + cfg.RETARDO_DECISION, 6)
    if not interfaz.simular_hasta(t_d):
        contexto["error"] = "divergencia antes de t_d"
        return None, contexto

    #Estado, pero con despeje detectado en linea.
    t, datos = interfaz.leer_resultados(interfaz.senales_episodio())
    deteccion = sn.detectar_falla(t, datos["vmeas"])
    if not deteccion["valida"]:
        contexto["error"] = "deteccion en los resultados"
        return None, contexto
    deteccion["t_despeje"] = t_despeje
    estado_crudo, _ = sn.estado(t, datos, deteccion)

    contexto.update(t_d=t_d, deteccion=deteccion, estado_crudo=estado_crudo, pausas=pausas)

    estado = sn.normalizar_estado(estado_crudo, escalas) if escalas is not None else None
    return estado, contexto

def terminar_episodio(interfaz, contexto, accion, referencias, guardar_senales = False, verificar = False):
    "Funcion que aplica la accion en t_d, simula hasta T_FIN y calcula la recompensa"
    resultado = {"linea": contexto["linea"], "despeje": contexto["despeje"], "t_d": contexto["t_d"], "accion": accion}

    if accion:
        interfaz.aplicar_accion(accion, contexto["t_d"])
    divergio = not interfaz.simular_hasta(cfg.T_FIN)

    if divergio:
        R, detalle = sn.recompensa(None, None, referencias, divergio=True)
    else:
        t, datos = interfaz.leer_resultados(interfaz.senales_episodio())
        terminos = sn.terminos_recompensa(t, datos, contexto["deteccion"], contexto["t_d"])
        resultado_terminacion = sn.terminacion(t, datos, contexto["t_d"])
        if referencias is not None:
            R, detalle = sn.recompensa(terminos, resultado_terminacion, referencias)
        else:
            R, detalle = None, {}
        resultado.update(terminos=terminos, terminacion=resultado_terminacion)
        if guardar_senales:
            resultado["senales"] = (t, datos) 
        if verificar and accion:
            t_v, extra = interfaz.leer_resultados(interfaz.senales_verificacion())
            efectivos = sn.parametros_efectivos(t_v, extra, contexto["t_d"])
            resultado["parametros_efectivos"] = efectivos
            resultado["accion_verificada"] = all(
                abs(efectivos[nombre] - valor) <= 0.02 * abs(valor) for nombre, valor in accion.items())

    resultado.update(R=R, detalle=detalle, divergio=divergio)
    interfaz.limpiar()
    return resultado

def ejecutar_episodio(interfaz, linea, despeje, accion, norm, guardar_senales=False, verificar = False):
    "Funcion que simula el episodio completo, iniciar + terminar, para el barrido y la evaluacion."
    estado, contexto = iniciar_episodio(interfaz, linea, despeje, norm["escalas_estado"])
    if estado is None:
        return {"linea": linea, "despeje": despeje, "accion": accion, "R": None,
                "error": contexto["error"]}
    resultado = terminar_episodio(interfaz, contexto, accion, norm["referencias_M"],
                                  guardar_senales, verificar)
    resultado.update(estado=estado, estado_crudo=contexto["estado_crudo"], error="")
    return resultado

def ejecutar_episodio_fijo(interfaz, tamano, linea, despeje, accion, referencias, guardar_senales=False, verificar=False):
    "Episodio del enfoque fijo: el tamano y los parametros se fijan ANTES de la falla, y se simula todo de una vez. El despeje se detecta sobre los resultados."
    resultado = {"tamano": tamano, "linea": linea, "despeje": despeje, "accion": accion, "error": ""}
    interfaz.limpiar()
    interfaz.fijar_tamano(tamano)
    interfaz.preparar_escenario(linea, despeje)
    interfaz.fijar_parametros({**cfg.PARAMETROS_BASE, **cfg.PARAMETROS_FIJOS, **(accion or {})})

    if not interfaz.iniciar():
        resultado["error"] = "condiciones iniciales"
        interfaz.limpiar()
        return resultado
    divergio = not interfaz.simular_hasta(cfg.T_FIN)

    if divergio:
        R, detalle = sn.recompensa(None, None, referencias, divergio=True)
    else:
        t, datos = interfaz.leer_resultados(interfaz.senales_episodio())
        deteccion = sn.detectar_falla(t, datos["vmeas"])
        if not deteccion["valida"]:
            resultado["error"] = "deteccion en los resultados"
            interfaz.limpiar()
            return resultado
        t_d = round(deteccion["t_despeje"] + cfg.RETARDO_DECISION, 6)
        terminos = sn.terminos_recompensa(t, datos, deteccion, t_d)
        resultado_terminacion = sn.terminacion(t, datos, t_d)
        if referencias is not None:
            R, detalle = sn.recompensa(terminos, resultado_terminacion, referencias)
            # Robustez (despeje mas lento que los normales): solo se exige sobrevivir.
            # Si no termino, la recompensa es solo el desempeno, sin penalizaciones normativas.
            if despeje > cfg.RANGO_DESPEJE_FIJO[1] + 1e-9 and not detalle.get("terminado"):
                R = -detalle["desempeno"]
                detalle = {**detalle, "costo": detalle["desempeno"], "solo_robustez": True}
        else:
            R, detalle = None, {}
        resultado.update(t_d=t_d, deteccion=deteccion, terminos=terminos, terminacion=resultado_terminacion)
        if guardar_senales:
            resultado["senales"] = (t, datos)
        if verificar and accion:
            t_v, extra = interfaz.leer_resultados(interfaz.senales_verificacion())
            efectivos = sn.parametros_efectivos(t_v, extra, t_d)
            resultado["parametros_efectivos"] = efectivos
            resultado["accion_verificada"] = all(
                abs(efectivos[nombre] - valor) <= 0.02 * abs(valor) for nombre, valor in accion.items())

    resultado.update(R=R, detalle=detalle, divergio=divergio)
    interfaz.limpiar()
    return resultado