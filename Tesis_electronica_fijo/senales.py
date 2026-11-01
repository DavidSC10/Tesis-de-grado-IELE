"""
Nombre del Módulo: senales.py
Descripción: Archivo donde se convierten las senales que entrega PowerFactory en los numeros que necesita la tesis: la deteccion
    de la falla, el amortiguamiento del modo entre areas, la recompensa, las metricas y la terminacion del episodio. Utiliza
    los datos que lee la funcion leer_resultados de interfaz_pf.
Autor: David Santiago Carmona Espejo
Fecha: Octubre 2026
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

def estado(t, datos, deteccion):
    "Funcion que calcula las 8 senales del sistema en t_d, sin normalizar, y el instante t_d"
    t_d = deteccion["t_despeje"] + cfg.RETARDO_DECISION
    t_rocof, rocof_vsm = rocof(t, cfg.F_NOMINAL*datos["frec_vsm"])
    s = {"w": valor_en(t, datos["w"], t_d), "df": valor_en(t, datos["frec_vsm"], t_d) - 1,
         "rocof": float(np.interp(t_d, t_rocof, rocof_vsm)),
         "ddelta": valor_en(t, datos["angulo_vsm"], t_d) - valor_en(t, datos["angulo_vsm"], cfg.T_PREFALLA),
         "dp": valor_en(t, datos["pmeas"] - datos["pcmd"], t_d), "dv": valor_en(t, datos["vmeas"], t_d) - deteccion["v_prefalla"],
         "dw12": valor_en(t, delta_w12(datos), t_d), "caida": deteccion["v_prefalla"] - deteccion["v_min"]}
    return s, t_d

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
    zeta = -np.real(polos)/np.abs(polos)
    energia = np.abs(R)**2*np.sum(np.abs(Z)**2, axis=0)
    return f, zeta, energia, error, M

def modo_dominante(t, x, t_desde, banda=(0.1, 0.8), fraccion_energia=0.1):
    "Funcion que elige el modo critico de la banda: entre los que tienen energia apreciable, el de menor amortiguamiento"
    f, zeta, energia, error, M = modos(t, x, t_desde)
    en_banda = np.where((f >= banda[0]) & (f <= banda[1]))[0]
    if len(en_banda) == 0:
        return {"valida": False, "f": None, "zeta": None, "error_ajuste": error, "orden": M}
    apreciables = en_banda[energia[en_banda] >= fraccion_energia*energia[en_banda].max()]
    k = apreciables[np.argmin(zeta[apreciables])]
    return {"valida": True, "f": float(f[k]), "zeta": float(zeta[k]), "error_ajuste": error, "orden": M}

def promedio(t, y, t_desde):
    "Funcion que calcula el promedio en el tiempo de la senal desde t_desde hasta el final"
    t_u, y_u = quitar_repetidos(t, y)
    m = t_u >= t_desde
    tt, yy = t_u[m], y_u[m]
    return _integral(tt, yy)/(tt[-1] - tt[0])

def penalizacion_zeta(zeta):
    "Funcion que calcula la penalizacion del zeta: escalon bajo el umbral + pendiente lineal + cuadratica del deficit"
    if zeta is None or zeta >= cfg.UMBRAL_ZETA_ESCALON:
        return 0
    deficit = max(0, cfg.ZETA_MINIMA - zeta)/cfg.ZETA_MINIMA
    return 1 + cfg.PENDIENTE_ZETA*deficit + deficit**2

def terminos_recompensa(t, datos, deteccion, t_d):
    "Funcion que calcula los RMS de la recompensa (sin normalizar) y las penalizaciones normalizadas (exceso/limite)"
    f_coi = frecuencia_coi(datos)
    t_r, rocof_coi = rocof(t, f_coi)

    #Terminos de desempeno (se divide por M cuando existe normalizacion)
    rms_w = rms(t, datos["w"], t_d)
    rms_rocof = rms(t_r, rocof_coi, t_d)
    rms_dw12 = rms(t, delta_w12(datos), t_d, ponderado=True)

    #Penalizacion de RoCoF, el mayor valor entre los generadores desde t_d
    pico_rocof = 0
    for g in cfg.GENERADORES:
        t_g, rocof_g = rocof(t, cfg.F_NOMINAL*datos[f"vel_{g}"])
        pico_rocof = max(pico_rocof, float(np.max(np.abs(rocof_g[t_g >= t_d]))))
    p_rocof = (max(0, pico_rocof - cfg.LIMITE_ROCOF)/cfg.LIMITE_ROCOF)**2

    #Corriente desde t_d.
    t_i, i_u = quitar_repetidos(t, datos["corriente"])
    pico_i = float(np.max(i_u[t_i >= t_d]))
    p_corriente = (max(0, pico_i - cfg.LIMITE_CORRIENTE)/cfg.LIMITE_CORRIENTE)**2

    #Tension 700 ms despues del despeje.
    v_700 = valor_en(t, datos["vmeas"], deteccion["t_despeje"] + cfg.T_V_POSFALLA)
    p_v_posfalla = (max(0, cfg.LIMITE_V_POSFALLA - v_700)/cfg.LIMITE_V_POSFALLA)**2

    #Bandas, promedio en el tiempo del exceso al cuadrado.
    exceso_f = np.maximum(0, np.abs(f_coi - cfg.F_NOMINAL) - cfg.BANDA_F)/cfg.BANDA_F
    exceso_v = np.maximum(0, np.abs(datos["vmeas"] - 1) - cfg.BANDA_V)/cfg.BANDA_V
    p_banda_f = promedio(t, exceso_f**2, t_d)
    p_banda_v = promedio(t, exceso_v**2, t_d)

    #Amortiguamiento del modo entre areas.
    modo = modo_dominante(t, delta_w12(datos), t_d)
    zeta = modo["zeta"] if modo["valida"] else None
    p_zeta = penalizacion_zeta(zeta)

    return {"rms_w": rms_w, "rms_rocof": rms_rocof, "rms_dw12": rms_dw12, "p_rocof": p_rocof, "p_corriente": p_corriente,
            "p_v_posfalla": p_v_posfalla, "p_banda_f": p_banda_f, "p_banda_v": p_banda_v, "pico_rocof_gen": pico_rocof,
            "pico_corriente": pico_i, "v_700ms": v_700, "p_zeta": p_zeta, "zeta": zeta}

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

def metricas_fisicas(t, datos, t_despeje, t_d, con_bess=True):
    "Funcion que calcula las metricas fisicas de un episodio desde t_d y si cumple cada criterio"
    v = datos["v_barra"]
    f_coi = frecuencia_coi(datos)
    t_f, f_u = quitar_repetidos(t, f_coi)
    m = t_f >= t_d

    modo = modo_dominante(t, delta_w12(datos), t_d) # Amortiguamiento del modo entre areas

    pico_rocof = 0 # RoCoF maximo de los generadores
    for g in cfg.GENERADORES:
        t_g, rocof_g = rocof(t, cfg.F_NOMINAL*datos[f"vel_{g}"])
        pico_rocof = max(pico_rocof, float(np.max(np.abs(rocof_g[t_g >= t_d]))))

    fuera = (np.abs(f_u - cfg.F_NOMINAL) > cfg.BANDA_F).astype(float) # Fuera de 59,8 a 60,2 Hz
    tiempo_fuera_f = _integral(t_f[m], fuera[m])

    term = terminacion(t, datos, t_d)
    if term["terminado"]:
        modo = {"valida": False, "zeta": None, "f": None, "error_ajuste": None}
    r = {"zeta": modo["zeta"], "f_modo": modo["f"], "error_ajuste": modo["error_ajuste"], "pico_rocof_gen": pico_rocof,
         "v_700ms": valor_en(t, v, t_despeje + cfg.T_V_POSFALLA), "f_min": float(f_u[m].min()), "f_max": float(f_u[m].max()),
         "tiempo_fuera_banda_f": tiempo_fuera_f,
         "pico_corriente": float(np.max(quitar_repetidos(t, datos["corriente"])[1][t_f >= t_d])) if con_bess else None,
         "sincronismo": not (term["terminado"] and term["causa"] == "sincronismo"),
         "terminado": term["terminado"], "causa": term["causa"]}

    #Cumplimiento de cada criterio.
    r["cumple_zeta"] = modo["valida"] and modo["zeta"] >= cfg.ZETA_MINIMA
    r["cumple_rocof"] = pico_rocof <= cfg.LIMITE_ROCOF
    r["cumple_v_700"] = r["v_700ms"] >= cfg.LIMITE_V_POSFALLA
    r["cumple_corriente"] = (r["pico_corriente"] <= cfg.LIMITE_CORRIENTE) if con_bess else True
    r["cumple_frecuencia"] = cfg.F_MIN_TERMINACION <= r["f_min"] and r["f_max"] <= cfg.F_MAX_TERMINACION
    r["cumple_todo"] = all(r[c] for c in ("cumple_zeta", "cumple_rocof", "cumple_v_700", "cumple_corriente",
                                          "cumple_frecuencia", "sincronismo"))
    return r

def recompensa(terminos, resultado_terminacion, referencias, divergio=False):
    "Funcion que calcula la recompensa de una falla y el detalle de cada termino"
    #Si termino antes de tiempo, el castigo C_div.
    if divergio or resultado_terminacion["terminado"]:
        causa = "divergencia" if divergio else resultado_terminacion["causa"]
        R = None if cfg.C_DIV is None else -cfg.C_DIV
        return R, {"terminado": True, "causa": causa}

    #Desempeno normalizado por los valores M.
    J = {nombre: terminos[f"rms_{nombre}"]/referencias[nombre] for nombre in cfg.PESOS}
    desempeno = sum(cfg.PESOS[nombre]*J[nombre] for nombre in cfg.PESOS)

    #Penalizaciones (ya normalizadas).
    penal_fuerte = (cfg.LAMBDA_FUERTE*(terminos["p_rocof"] + terminos["p_corriente"] + terminos["p_v_posfalla"])
                    + cfg.LAMBDA_ZETA*terminos["p_zeta"])
    penal_moderada = cfg.LAMBDA_MODERADO*(terminos["p_banda_f"] + terminos["p_banda_v"])

    costo = desempeno + penal_fuerte + penal_moderada
    detalle = {"terminado": False, **{f"J_{nombre}": valor for nombre, valor in J.items()}, "desempeno": desempeno,
               "penal_fuerte": penal_fuerte, "penal_moderada": penal_moderada, "costo": costo}
    return -costo, detalle

def normalizar_estado(estado_crudo, escalas):
    "Funcion que normaliza el estado con sus escalas, en el orden de configuracion"
    vector = np.array([estado_crudo[nombre]/escalas[nombre] for nombre in cfg.ORDEN_ESTADO], dtype=np.float32)
    return np.clip(vector, -cfg.RECORTE_ESTADO, cfg.RECORTE_ESTADO)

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

#Prueba de la recompensa con la penalizacion del zeta.
if __name__ == "__main__":
    import json
    with open(cfg.carpeta_tamano(cfg.TAMANO_REFERENCIA) / "normalizacion.json", encoding="utf-8") as archivo:
        referencias = json.load(archivo)["referencias_M"]

    #La penalizacion con valores conocidos.
    for zeta in (0.12, 0.08, 0.0796, 0.0794, 0.06, 0.03):
        p = penalizacion_zeta(zeta)
        print(f"zeta = {100*zeta:.2f} %, penalizacion = {p:.4f}, por lambda = {cfg.LAMBDA_ZETA*p:.3f}")

    #Los episodios guardados de la linea base (Line1 con 89 ms y Line13 con 100 ms).
    for linea in ("Line1", "Line13"):
        archivo = np.load(cfg.CARPETA_RESULTADOS / f"prueba_{linea}.npz")
        t = archivo["t"]
        datos = {nombre: archivo[nombre] for nombre in archivo.files if nombre != "t"}
        deteccion = detectar_falla(t, datos["vmeas"])
        _, t_d = estado(t, datos, deteccion)
        terminos = terminos_recompensa(t, datos, deteccion, t_d)
        R, detalle = recompensa(terminos, terminacion(t, datos, t_d), referencias)
        print(f"\n{linea}: zeta = {100*terminos['zeta']:.2f} %, p_zeta = {terminos['p_zeta']:.4f}, R = {R:.4f}")
        for nombre, valor in detalle.items():
            print(f"   {nombre} = {valor}")