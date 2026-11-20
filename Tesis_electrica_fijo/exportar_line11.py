"""
Nombre del Módulo: exportar_line11.py
Descripción: Archivo temporal que simula Line11 con 100 ms con la linea base y con el agente, y guarda delta w12 y la senal de
    cada modo que encuentra Matrix Pencil, para graficar por que el estimador reporta un zeta alto en esa falla.
Autor: David Santiago Carmona Espejo
Fecha: Noviembre 2026
"""
import numpy as np
import pandas as pd
import configuracion as cfg
import senales as sn
from episodio import simular_falla
from evaluar import ajustes_por_metodo

CARPETA = cfg.CARPETA_RESULTADOS / "line11"
LINEA, DESPEJE = "Line11", 0.1
BANDA_REVISION = (0.05, 1.5) # Mas ancha que la del criterio, para ver todos los modos [Hz]

def descomponer(t, x, t_desde, dt=0.05, umbral=1e-3, orden_max=12):
    "Funcion que repite el Matrix Pencil de senales.modos y ademas devuelve lo necesario para separar la senal de cada modo"
    t_u, x_u = sn.quitar_repetidos(t, x)
    tt = np.arange(t_desde, t_u[-1], dt)
    y = np.interp(tt, t_u, x_u)
    y = y - np.mean(y)
    N = len(y)
    L = N // 3
    Y = np.array([y[i:i + L + 1] for i in range(N - L)])
    _, s, Vh = np.linalg.svd(Y, full_matrices=False)
    M = int(min(orden_max, np.sum(s > umbral*s[0])))
    V = Vh.conj().T[:, :M]
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1, :]) @ V[1:, :])
    polos = np.log(z.astype(complex))/dt
    Z = np.vander(z, N, increasing=True).T
    R = np.linalg.lstsq(Z, y.astype(complex), rcond=None)[0]
    return tt, y, polos, Z, R

if __name__ == "__main__":
    from interfaz_pf import InterfazPF
    interfaz = InterfazPF()
    ajustes = ajustes_por_metodo()
    CARPETA.mkdir(parents=True, exist_ok=True)
    malla = np.arange(0, cfg.T_FIN, 0.01)
    senales, resumen = {"t": malla}, []
    try:
        for metodo in ("linea_base", "agente"):
            r = simular_falla(interfaz, LINEA, DESPEJE, ajustes[metodo], guardar_senales=True)
            t, datos = r["senales"]
            dw = sn.delta_w12(datos)
            senales[metodo] = np.interp(malla, *sn.quitar_repetidos(t, dw))

            #Senal de cada modo dentro de la banda de revision.
            tt, y, polos, Z, R = descomponer(t, dw, r["deteccion"]["t_despeje"] + cfg.RETARDO_METRICAS)
            f, zeta = np.imag(polos)/(2*np.pi), -np.real(polos)/np.abs(polos)
            energia = np.abs(R)**2*np.sum(np.abs(Z)**2, axis=0)
            en_banda = (f >= cfg.BANDA_MODO[0]) & (f <= cfg.BANDA_MODO[1])
            maximo = energia[en_banda].max()
            tabla = {"t": tt, "senal": y, "reconstruida": np.real(Z @ R)}
            print(f"\nLine11 con 100 ms y {metodo}, el estimador eligio el modo de {r['metricas']['f_modo']:.3f} Hz con zeta de "
                  f"{100*r['metricas']['zeta']:.2f} %")
            for k in np.argsort(f):
                if not BANDA_REVISION[0] <= f[k] <= BANDA_REVISION[1]: # Solo los polos de frecuencia positiva y en la banda
                    continue
                tabla[f"modo {f[k]:.3f} Hz"] = 2*np.real(R[k]*Z[:, k])
                fraccion = energia[k]/maximo if en_banda[k] else None
                estado = "fuera de la banda" if not en_banda[k] else ("cuenta" if fraccion >= cfg.FRACCION_ENERGIA else "se descarta")
                resumen.append({"ajuste": metodo, "f": f[k], "zeta": zeta[k], "fraccion_energia": fraccion, "estado": estado,
                                "elegido": abs(f[k] - r["metricas"]["f_modo"]) < 1e-6})
                print(f"   Modo de {f[k]:.3f} Hz con zeta de {100*zeta[k]:.2f} %, " + (f"tiene el {100*fraccion:.1f} % de la energia del mayor y "
                      if fraccion is not None else "") + estado)
            pd.DataFrame(tabla).to_csv(CARPETA / f"modos_{metodo}.csv", index=False, sep=";", decimal=",")
    finally:
        interfaz.restaurar_base()
    pd.DataFrame(senales).to_csv(CARPETA / "senales_line11.csv", index=False, sep=";", decimal=",")
    pd.DataFrame(resumen).to_csv(CARPETA / "resumen_modos_line11.csv", index=False, sep=";", decimal=",")
    print("\nLos archivos quedaron en resultados\\line11")