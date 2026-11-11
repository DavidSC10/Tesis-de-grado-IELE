"""
Nombre del Módulo: senales.py
Descripción: Archivo donde se convierten las senales que entrega PowerFactory en los numeros que necesita la tesis: la deteccion
    de la falla, el amortiguamiento del modo entre areas, los indicadores, las metricas y la terminacion del episodio. Utiliza
    los datos que lee la funcion leer_resultados de interfaz_pf.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import numpy as np
import configuracion as cfg

def quitar_repetidos(t, x):
    "Funcion que elimina los tiempos repetidos, ya que PF guarda 2 datos con el mismo tiempo en cada evento"
    conservar = np.append(np.diff(t) > 1e-9, True)
    return t[conservar], x[conservar]

def detectar_falla(t, v):
    "Funcion que detecta la falla y la apertura de la linea con base en la tension en el punto de conexion"
    v_prefalla = float(np.interp(cfg.T_PREFALLA, *quitar_repetidos(t, v)))
    resultado = {"valida": False, "t_inicio": None, "t_despeje": None, "salto": None, "v_prefalla": v_prefalla, "v_min": None}

    #Permite observar cuando la tension esta debajo del umbral
    bajo_umbral = np.where((t > 0) & (v < cfg.UMBRAL_FALLA))[0]
    if len(bajo_umbral) == 0:
        return resultado
    i_inicio = bajo_umbral[0]

    #Evidencia cuando la tension supera el umbral despues de la falla
    indices = np.arange(len(t))
    en_ventana = np.where((indices > i_inicio) & (t <= t[i_inicio] + cfg.VENTANA_DESPEJE))[0]
    if len(en_ventana) == 0:
        return resultado
    saltos = v[en_ventana] - v[en_ventana - 1]
    k = int(np.argmax(saltos))
    if saltos[k] < cfg.SALTO_MINIMO:
        return resultado
    i_despeje = en_ventana[k]

    resultado.update(valida=True, t_inicio=float(t[i_inicio]), t_despeje=float(t[i_despeje]), salto=float(saltos[k]),
                     v_min=float(np.min(v[i_inicio:i_despeje])))
    return resultado

def velocidad_coi(datos, generadores):
    "Funcion que calcula la velocidad del centro de inercia de unos generadores [pu]. Se pondera por H ya que todos son de 900 MVA"
    inercias = [cfg.INERCIAS_H[g] for g in generadores]
    suma = sum(h*datos[f"vel_{g}"] for h, g in zip(inercias, generadores))
    return suma/sum(inercias)

def frecuencia_coi(datos):
    "Funcion que calcula la frecuencia del centro de inercia del sistema [Hz]"
    return cfg.F_NOMINAL*velocidad_coi(datos, cfg.GENERADORES)

def delta_w12(datos):
    "Funcion que calcula la diferencia de velocidades entre los centros de inercia de las dos areas [pu]"
    return velocidad_coi(datos, cfg.AREA_1) - velocidad_coi(datos, cfg.AREA_2)

def rocof(t, f):
    "Funcion que calcula el RoCoF [Hz/s] con una ventana de 500 ms"
    t_u, f_u = quitar_repetidos(t, f)
    f_atras = np.interp(t_u - cfg.VENTANA_ROCOF, t_u, f_u)
    return t_u, (f_u - f_atras)/cfg.VENTANA_ROCOF

def valor_en(t, x, instante):
    "Funcion que devuelve el valor de una senal en un instante, sin los tiempos repetidos"
    return float(np.interp(instante, *quitar_repetidos(t, x)))

def _integral(tt, y):
    "Funcion que calcula la integral de y con la regla del trapecio"
    return float(np.sum((y[1:] + y[:-1])/2*np.diff(tt)))

def rms(t, x, t_desde, ponderado=False):
    "Funcion que calcula el RMS de la senal desde t_desde hasta el final (ponderado por el tiempo si se pide)"
    t_u, x_u = quitar_repetidos(t, x)
    m = t_u >= t_desde
    tt, xx = t_u[m], x_u[m]
    peso = (tt - t_desde) if ponderado else np.ones_like(tt)
    return float(np.sqrt(_integral(tt, peso*xx**2)/_integral(tt, peso)))

def promedio(t, y, t_desde):
    "Funcion que calcula el promedio en el tiempo de la senal desde t_desde hasta el final"
    t_u, y_u = quitar_repetidos(t, y)
    m = t_u >= t_desde
    tt, yy = t_u[m], y_u[m]
    return _integral(tt, yy)/(tt[-1] - tt[0])

def modos(t, x, t_desde, dt=0.05, umbral=1e-3, orden_max=12):
    "Funcion que calcula todos los modos de la senal con el metodo Matrix Pencil"
    #Senal con paso uniforme y sin su valor medio.
    t_u, x_u = quitar_repetidos(t, x)
    tt = np.arange(t_desde, t_u[-1], dt)
    y = np.interp(tt, t_u, x_u)
    y = y - np.mean(y)
    N = len(y)
    L = N // 3

    #Matriz de Hankel y su SVD: el numero de modos.
    Y = np.array([y[i:i + L + 1] for i in range(N - L)])
    _, s, Vh = np.linalg.svd(Y, full_matrices=False)
    M = int(min(orden_max, np.sum(s > umbral*s[0])))
    V = Vh.conj().T[:, :M]

    #Polos, amplitudes y energia de cada modo.
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1, :]) @ V[1:, :])
    polos = np.log(z.astype(complex))/dt
    Z = np.vander(z, N, increasing=True).T
    R = np.linalg.lstsq(Z, y.astype(complex), rcond=None)[0]
    error = float(np.linalg.norm(y - np.real(Z @ R))/np.linalg.norm(y))
    f = np.abs(np.imag(polos))/(2*np.pi)
    with np.errstate(invalid="ignore"): # El polo en cero da 0/0, pero queda fuera de las bandas
        zeta = -np.real(polos)/np.abs(polos)
    energia = np.abs(R)**2*np.sum(np.abs(Z)**2, axis=0)
    return f, zeta, energia, error, M

def modo_en_banda(t, x, t_desde, banda):
    "Funcion que elige el modo critico de una banda: entre los que tienen energia apreciable, el de menor amortiguamiento"
    f, zeta, energia, error, M = modos(t, x, t_desde)
    en_banda = np.where((f >= banda[0]) & (f <= banda[1]))[0]
    if len(en_banda) == 0:
        return {"valida": False, "f": None, "zeta": None, "error_ajuste": error, "orden": M}
    apreciables = en_banda[energia[en_banda] >= cfg.FRACCION_ENERGIA*energia[en_banda].max()]
    k = apreciables[np.argmin(zeta[apreciables])]
    return {"valida": True, "f": float(f[k]), "zeta": float(zeta[k]), "error_ajuste": error, "orden": M}

def modo_dominante(t, x, t_desde):
    "Funcion que devuelve el modo entre areas, que es el que se evalua con el criterio del zeta"
    return modo_en_banda(t, x, t_desde, cfg.BANDA_MODO)

def modo_lento(t, x, t_desde):
    "Funcion que devuelve el modo lento de frecuencia, que solo se reporta"
    return modo_en_banda(t, x, t_desde, cfg.BANDA_MODO_LENTO)

def _tramo(t, x, t_desde):
    "Funcion que devuelve la senal sin tiempos repetidos desde t_desde hasta el final"
    t_u, x_u = quitar_repetidos(t, x)
    return t_u[t_u >= t_desde], x_u[t_u >= t_desde]

def pico_rocof_generadores(t, datos, t_desde):
    "Funcion que devuelve el mayor RoCoF de los generadores sincronos desde t_desde [Hz/s]"
    pico = 0
    for g in cfg.GENERADORES:
        t_g, rocof_g = rocof(t, cfg.F_NOMINAL*datos[f"vel_{g}"])
        pico = max(pico, float(np.max(np.abs(rocof_g[t_g >= t_desde]))))
    return pico

def indicadores(t, datos, deteccion):
    "Funcion que calcula los 7 indicadores del desempeno de una falla, sin normalizar"
    t_despeje = deteccion["t_despeje"]
    t_m = t_despeje + cfg.RETARDO_METRICAS
    t_r, rocof_coi = rocof(t, frecuencia_coi(datos))
    v_prefalla = valor_en(t, datos["v_barra"], cfg.T_PREFALLA)
    _, v = _tramo(t, datos["v_barra"], t_despeje)
    t_q, q = _tramo(t, datos["qcmd"], deteccion["t_inicio"])
    saturada = (np.abs(q) >= cfg.LIMITE_Q - 1e-3).astype(float) # Se deja un margen porque casi nunca da el limite exacto
    _, i = _tramo(t, datos["corriente"], t_m)
    return {"rms_w": rms(t, datos["w"], t_m), "rms_rocof": rms(t_r, rocof_coi, t_m),
            "rms_dw12": rms(t, delta_w12(datos), t_m, ponderado=True), "rms_dv": rms(t, datos["v_barra"] - v_prefalla, t_m),
            "tiempo_q_saturada": _integral(t_q, saturada), "caida_v": v_prefalla - float(v.min()),
            "corriente_relativa": float(i.max())/cfg.LIMITE_CORRIENTE}

def terminacion(t, datos, t_desde):
    "Funcion que define si el episodio termina antes de tiempo, por frecuencia o por perdida de sincronismo"
    t_u, f_u = quitar_repetidos(t, frecuencia_coi(datos))
    angulos = np.array([quitar_repetidos(t, datos[f"ang_{g}"])[1] for g in cfg.GENERADORES])
    dif_angulos = angulos.max(axis=0) - angulos.min(axis=0)

    m = t_u >= t_desde
    fuera_f = m & ((f_u < cfg.F_MIN_TERMINACION) | (f_u > cfg.F_MAX_TERMINACION))
    sin_sincronismo = m & (dif_angulos > cfg.ANGULO_MAX)
    resultado = {"terminado": False, "causa": None, "instante": None, "f_min": float(f_u[m].min()), "f_max": float(f_u[m].max()),
                 "dif_angulo_max": float(dif_angulos[m].max())}

    for causa, mascara in (("frecuencia", fuera_f), ("sincronismo", sin_sincronismo)):
        if mascara.any():
            instante = float(t_u[np.argmax(mascara)])
            if resultado["instante"] is None or instante < resultado["instante"]:
                resultado.update(terminado=True, causa=causa, instante=instante)
    return resultado

def metricas_fisicas(t, datos, deteccion):
    "Funcion que calcula los indicadores, el amortiguamiento y si cumple cada criterio en una falla"
    t_despeje = deteccion["t_despeje"]
    t_m = t_despeje + cfg.RETARDO_METRICAS
    term = terminacion(t, datos, t_m)
    if term["terminado"]: # Si perdio el sincronismo no tiene sentido medir los modos
        modo = lento = {"valida": False, "f": None, "zeta": None, "error_ajuste": None}
    else:
        modo, lento = modo_dominante(t, delta_w12(datos), t_m), modo_lento(t, delta_w12(datos), t_m)

    _, v = _tramo(t, datos["v_barra"], t_despeje)
    _, v_despues = _tramo(t, datos["v_barra"], t_despeje + cfg.T_V_POSFALLA)
    r = {**indicadores(t, datos, deteccion), "pico_rocof": pico_rocof_generadores(t, datos, t_m), "v_min": float(v.min()),
         "zeta": modo["zeta"], "f_modo": modo["f"], "error_ajuste": modo["error_ajuste"],
         "zeta_lento": lento["zeta"], "f_lento": lento["f"], "v_700ms": valor_en(t, datos["v_barra"], t_despeje + cfg.T_V_POSFALLA),
         "v_min_despues_700ms": float(v_despues.min()), "f_min": term["f_min"], "f_max": term["f_max"],
         "sincronismo": not (term["terminado"] and term["causa"] == "sincronismo"), "terminado": term["terminado"],
         "causa": term["causa"], "instante": term["instante"]}

    #Bandas de operacion, promedio en el tiempo del exceso al cuadrado.
    t_f, f = _tramo(t, frecuencia_coi(datos), t_m)
    t_v, v_m = _tramo(t, datos["v_barra"], t_m)
    exceso_f = np.maximum(0, np.abs(f - cfg.F_NOMINAL) - cfg.BANDA_F)/cfg.BANDA_F
    exceso_v = np.maximum(0, np.abs(v_m - 1) - cfg.BANDA_V)/cfg.BANDA_V
    r["p_banda_f"] = _integral(t_f, exceso_f**2)/(t_f[-1] - t_f[0])
    r["p_banda_v"] = _integral(t_v, exceso_v**2)/(t_v[-1] - t_v[0])

    #Cumplimiento de cada criterio.
    r["cumple_zeta"] = modo["valida"] and modo["zeta"] >= cfg.ZETA_MINIMA
    r["cumple_rocof"] = r["pico_rocof"] <= cfg.LIMITE_ROCOF
    r["cumple_v_700"] = r["v_min_despues_700ms"] >= cfg.LIMITE_V_POSFALLA
    r["cumple_corriente"] = r["corriente_relativa"] <= 1
    r["cumple_frecuencia"] = cfg.F_MIN_TERMINACION <= r["f_min"] and r["f_max"] <= cfg.F_MAX_TERMINACION
    r["cumple_todo"] = all(r[c] for c in ("cumple_zeta", "cumple_rocof", "cumple_v_700", "cumple_corriente",
                                          "cumple_frecuencia", "sincronismo"))
    return r

def penalizacion_zeta(zeta):
    "Funcion que calcula la penalizacion del zeta: escalon bajo el minimo + pendiente lineal + cuadratica del deficit"
    if zeta is None or zeta >= cfg.ZETA_MINIMA:
        return 0
    deficit = min(1, (cfg.ZETA_MINIMA - zeta)/cfg.ZETA_MINIMA)
    return 1 + cfg.PENDIENTE_ZETA*deficit + deficit**2

def costo_falla(resultado, referencias):
    "Funcion que calcula el costo J de una falla, desempeno normalizado mas penalizaciones, o C_DIV si termino antes"
    if resultado["error"] or resultado["divergio"] or resultado["metricas"]["terminado"]:
        return cfg.C_DIV, {"terminado": True}
    m = resultado["metricas"]

    #Desempeno normalizado por los valores M.
    J = {nombre: m[nombre]/referencias[nombre] for nombre in cfg.PESOS}
    desempeno = sum(cfg.PESOS[nombre]*J[nombre] for nombre in cfg.PESOS)

    #Penalizaciones, cero mientras se cumple cada limite.
    p_rocof = (max(0, m["pico_rocof"] - cfg.LIMITE_ROCOF)/cfg.LIMITE_ROCOF)**2
    p_corriente = max(0, m["corriente_relativa"] - 1)**2
    p_v = (max(0, cfg.LIMITE_V_POSFALLA - m["v_min_despues_700ms"])/cfg.LIMITE_V_POSFALLA)**2
    p_zeta = penalizacion_zeta(m["zeta"])
    criterios = p_rocof + p_corriente + p_v + p_zeta
    bandas = m["p_banda_f"] + m["p_banda_v"]

    costo = desempeno + cfg.LAMBDA_FUERTE*criterios + cfg.LAMBDA_MODERADO*bandas
    detalle = {"terminado": False, **{f"J_{nombre}": valor for nombre, valor in J.items()}, "desempeno": desempeno,
               "p_zeta": p_zeta, "criterios": criterios, "bandas": bandas, "costo": costo}
    return costo, detalle

def costo_paso(resultados, referencias):
    "Funcion que calcula la J de un paso, el promedio del costo de sus fallas"
    return float(sum(costo_falla(r, referencias)[0] for r in resultados)/len(resultados))

def parametros_efectivos(t, extra, t_d, ventana=(0.5, 4)):
    "Funcion que estima los Ta, Dp y wc que realmente uso el modelo despues de t_d"
    t_u = quitar_repetidos(t, extra["Pfric"])[0]
    serie = {nombre: quitar_repetidos(t, valores)[1] for nombre, valores in extra.items()}
    m = (t_u >= t_d + ventana[0]) & (t_u <= t_d + ventana[1])

    def ajuste(y, x):
        x, y = x[m], y[m]
        return float(np.sum(x*y)/np.sum(x*x))

    return {"Dp": ajuste(serie["Pfric"], serie["damp"]), "Ta": ajuste(serie["s_w"], np.gradient(serie["delta_w"], t_u)),
            "wc": ajuste(serie["damp"], np.gradient(serie["filt_w"], t_u))}

def tiempos_escalon(t, x):
    "Funcion que calcula los tiempos de respuesta inicial y de establecimiento ante un escalon, segun el Anexo 1 del Acuerdo CNO 2245"
    t, x = quitar_repetidos(t, x)
    x0, xf = float(np.interp(cfg.T_ESCALON - 0.01, t, x)), float(x[-1])
    delta = xf - x0
    banda = cfg.BANDA_ESCALON*abs(delta)
    ts, xs = t[t >= cfg.T_ESCALON], x[t >= cfg.T_ESCALON]
    fuera_ini = np.where(np.abs(xs - x0) > banda)[0] # Cuando sale de la banda alrededor del valor inicial
    fuera_fin = np.where(np.abs(xs - xf) > banda)[0] # La ultima vez que esta fuera de la banda del valor final
    final = xs[ts >= cfg.T_FIN_ESCALON - 5]
    return {"x0": x0, "xf": xf, "delta": delta, "tr": float(ts[fuera_ini[0]] - cfg.T_ESCALON) if len(fuera_ini) else None,
            "te": float(ts[fuera_fin[-1] + 1] - cfg.T_ESCALON) if len(fuera_fin) else 0,
            "sobreimpulso": max(0, float(np.max(np.sign(delta)*(xs - xf))))/abs(delta),
            "oscilacion_final": float(final.max() - final.min())/abs(delta)}

#Prueba con una simulacion real de la linea base, Line13 con 100 ms.
if __name__ == "__main__":
    from interfaz_pf import InterfazPF
    interfaz = InterfazPF()
    interfaz.restaurar_base()
    senales = {**interfaz.senales_episodio(), **interfaz.senales_verificacion()}
    for obj, var in senales.values():
        interfaz.registrar_variable(obj, var)
    interfaz.iniciar()
    interfaz.simular_hasta(cfg.T_FIN)
    t, datos = interfaz.leer_resultados(senales)

    deteccion = detectar_falla(t, datos["vmeas"])
    r = metricas_fisicas(t, datos, deteccion)
    print(f"Falla detectada de {deteccion['t_inicio']:.3f} a {deteccion['t_despeje']:.3f} s")
    print(f"Modo entre areas de {r['f_modo']:.3f} Hz con zeta de {100*r['zeta']:.2f} %, modo lento de {r['f_lento']:.3f} Hz "
          f"con zeta de {100*r['zeta_lento']:.2f} %")
    print(f"RMS de w {r['rms_w']:.6f} pu, RMS del RoCoF {r['rms_rocof']:.4f} Hz/s, RMS ponderado de delta w12 {r['rms_dw12']:.6f} pu "
          f"y RMS de la desviacion de tension {r['rms_dv']:.5f} pu")
    print(f"Reactiva saturada {r['tiempo_q_saturada']:.2f} s, caida de tension {r['caida_v']:.4f} pu y corriente "
          f"{r['corriente_relativa']:.3f} del limite")
    print(f"RoCoF maximo {r['pico_rocof']:.2f} Hz/s, tension minima {r['v_min']:.3f} pu y desde los 700 ms "
          f"{r['v_min_despues_700ms']:.3f} pu. Cumple todo: {'si' if r['cumple_todo'] else 'no'}")

    extra = {nombre: datos[nombre] for nombre in interfaz.senales_verificacion()}
    efectivos = parametros_efectivos(t, extra, deteccion["t_despeje"] + cfg.RETARDO_METRICAS)
    print("Parametros efectivos:", ", ".join(f"{n} {v:.3f} (pedido {cfg.BASE_VSM[n]})" for n, v in efectivos.items()))