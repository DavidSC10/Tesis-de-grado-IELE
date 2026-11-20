"""
Nombre del Módulo: episodio.py
Descripción: Archivo donde se simula una falla completa con un juego de parametros fijo, desde el inicio hasta el final. Se
    utiliza en la normalizacion, en Optuna, en el entorno de RL y en la evaluacion.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import configuracion as cfg
import senales as sn

PARAMETROS_BASE = {**cfg.BASE_VSM, **cfg.FIJOS_VSM, **cfg.BASE_PLANTA, **cfg.FIJOS_PLANTA}
TOLERANCIA_VERIFICACION = 0.02 # Error relativo aceptado entre lo pedido y lo que uso el modelo

def simular_falla(interfaz, linea, despeje, parametros=None, guardar_senales=False, verificar=False):
    "Funcion que simula una falla completa con los parametros dados sobre la linea base y devuelve sus metricas"
    resultado = {"linea": linea, "despeje": despeje, "parametros": parametros, "error": "", "divergio": False}
    interfaz.limpiar()
    interfaz.preparar_escenario(linea, despeje)
    interfaz.fijar_parametros({**PARAMETROS_BASE, **(parametros or {})})
    senales = {**interfaz.senales_episodio(), **(interfaz.senales_verificacion() if verificar else {})}
    for obj, var in senales.values():
        interfaz.registrar_variable(obj, var)

    #Las lineas de LINEAS_PASO_FINO se simulan solo con el paso fino. En las demas, si no converge con el paso normal se repite con el fino, y al final se deja el paso como estaba.
    paso_original = interfaz.cominc.GetAttribute("dtgrd")
    pasos = (cfg.PASO_FINO,) if linea in cfg.LINEAS_PASO_FINO else (paso_original, cfg.PASO_FINO)
    try:
        for paso in pasos:
            interfaz.app.ResetCalculation()
            interfaz.cominc.SetAttribute("dtgrd", paso)
            if not interfaz.iniciar():
                resultado["error"] = "condiciones iniciales"
                return resultado
            if interfaz.simular_hasta(cfg.T_FIN):
                resultado["paso"] = paso
                break
        else:
            resultado["divergio"] = True
            return resultado
    finally:
        interfaz.cominc.SetAttribute("dtgrd", paso_original)

    t, datos = interfaz.leer_resultados(senales)
    deteccion = sn.detectar_falla(t, datos["vmeas"])
    if not deteccion["valida"]:
        resultado["error"] = "deteccion de la falla"
        return resultado
    resultado.update(deteccion=deteccion, metricas=sn.metricas_fisicas(t, datos, deteccion))
    if guardar_senales:
        resultado["senales"] = (t, datos)

    #Verificacion de que los parametros pedidos si se aplicaron, solo si la falla no termino antes.
    if verificar and parametros and not resultado["metricas"]["terminado"]:
        extra = {nombre: datos[nombre] for nombre in interfaz.senales_verificacion()}
        efectivos = sn.parametros_efectivos(t, extra, deteccion["t_despeje"] + cfg.RETARDO_METRICAS)
        efectivos.update(interfaz.leer_parametros([n for n in ("Ki", "Kq") if n in parametros]))
        resultado["parametros_efectivos"] = efectivos
        resultado["verificada"] = all(abs(efectivos[n] - v) <= TOLERANCIA_VERIFICACION*abs(v) for n, v in parametros.items() if n in efectivos)
    return resultado

#Prueba con Line13 y 100 ms, con la linea base y con otro ajuste.
if __name__ == "__main__":
    from interfaz_pf import InterfazPF
    interfaz = InterfazPF()
    try:
        for parametros in (None, {"Ta": 8, "Dp": 15, "wc": 0.4, "Ki": 2.5, "Kq": 0.15}):
            r = simular_falla(interfaz, "Line13", 0.1, parametros, verificar=True)
            nombre = parametros if parametros else "la linea base"
            if r["error"] or r["divergio"]:
                print(f"Con {nombre} no se pudo evaluar: {r['error'] or 'la simulacion diverge'}")
                continue
            m = r["metricas"]
            print(f"Con {nombre}: zeta de {100*m['zeta']:.2f} % a {m['f_modo']:.3f} Hz, tension minima {m['v_min']:.3f} pu, "
                  f"reactiva saturada {m['tiempo_q_saturada']:.2f} s. Cumple todo: {'si' if m['cumple_todo'] else 'no'}")
            if parametros:
                print("   Parametros efectivos:", ", ".join(f"{n} {v:.3f}" for n, v in r["parametros_efectivos"].items()),
                      f"y la verificacion dio {'bien' if r['verificada'] else 'mal'}")
    finally:
        interfaz.restaurar_base()