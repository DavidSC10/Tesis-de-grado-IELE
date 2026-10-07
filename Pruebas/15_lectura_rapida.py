"""
15_lectura_rapida.py (temporal)
Prueba dos formas mas rapidas de leer el archivo de resultados y las compara
con la lectura actual (valor por valor). No modifica ningun archivo de la tesis.
  A) GetColumnValues: leer una columna completa de una vez (puede no existir en esta version).
  B) Exportar a CSV con ComRes (nombres de parametros no verificados): solo se inspecciona.
"""
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica"))
import configuracion as cfg
from interfaz_pf import InterfazPF
from episodio import detectar_despeje_en_linea

interfaz = InterfazPF()
res = interfaz.resultados
try:
    # Un episodio completo, sin limpiar al final (para tener resultados que leer)
    interfaz.limpiar()
    interfaz.preparar_escenario("Line13", 0.100)
    interfaz.fijar_parametros({**cfg.PARAMETROS_BASE, **cfg.PARAMETROS_FIJOS})
    interfaz.iniciar()
    t_desp, _ = detectar_despeje_en_linea(interfaz)
    t_d = round(t_desp + cfg.RETARDO_DECISION, 6)
    interfaz.simular_hasta(t_d)
    interfaz.aplicar_accion({"Ta": 9.0, "Dp": 20.0, "wc": 1.0}, t_d)
    interfaz.simular_hasta(cfg.T_FIN)

    # Referencia: lectura actual
    senales = interfaz.senales_episodio()
    a = time.perf_counter()
    t_ref, datos_ref = interfaz.leer_resultados(senales)
    print(f"Lectura actual: {time.perf_counter() - a:.3f} s | filas = {len(t_ref)} | senales = {len(datos_ref)}")

    # ------------------------------------------------------------ A) GetColumnValues
    print("\n=== A) GetColumnValues ===")
    res.Load()
    try:
        col = res.FindColumn(interfaz.planta, cfg.VAR_VMEAS)
        salida = res.GetColumnValues(col)
        print("   La funcion existe. Tipo de salida:", type(salida),
              "| primeros elementos:", str(salida)[:120])

        def extraer(s):
            # Algunas funciones de PowerFactory devuelven [codigo_error, valores]
            if isinstance(s, (list, tuple)) and len(s) == 2 and isinstance(s[0], int):
                return np.array(s[1], dtype=float)
            return np.array(s, dtype=float)

        a = time.perf_counter()
        datos_rap = {nombre: extraer(res.GetColumnValues(res.FindColumn(obj, var)))
                     for nombre, (obj, var) in senales.items()}
        duracion = time.perf_counter() - a
        print(f"   Tiempo para las {len(datos_rap)} senales: {duracion:.3f} s")
        for nombre in senales:
            ref, rap = datos_ref[nombre], datos_rap[nombre]
            if len(ref) != len(rap):
                print(f"   {nombre:10s}: DISTINTO numero de filas ({len(rap)} frente a {len(ref)})")
            else:
                print(f"   {nombre:10s}: diferencia maxima = {np.max(np.abs(ref - rap)):.2e}")
        try:
            t_rap = extraer(res.GetColumnValues(-1))
            print(f"   Tiempo (columna -1): diferencia maxima = {np.max(np.abs(t_ref - t_rap)):.2e}")
        except Exception as error:
            print("   La columna de tiempo (-1) no se pudo leer asi:", error)
    except Exception as error:
        print("   GetColumnValues no esta disponible o fallo:", error)
    finally:
        res.Release()

    # ------------------------------------------------------------ B) Exportar con ComRes
    print("\n=== B) Exportar a CSV con ComRes (solo inspeccion) ===")
    ruta = Path(cfg.CARPETA_RESULTADOS) / "prueba_exportacion.csv"
    try:
        comres = interfaz.app.GetFromStudyCase("ComRes")
        for atributo, valor in (("pResult", res), ("iopt_exp", 6), ("f_name", str(ruta)), ("iopt_csel", 0)):
            try:
                comres.SetAttribute(atributo, valor)
                print(f"   {atributo} = {valor} -> aceptado")
            except Exception as error:
                print(f"   {atributo} -> no aceptado: {error}")
        a = time.perf_counter()
        codigo = comres.Execute()
        print(f"   Execute -> {codigo} | tiempo = {time.perf_counter() - a:.3f} s")
        if ruta.exists():
            lineas = ruta.read_text(encoding="latin-1").splitlines()
            print(f"   Archivo creado: {len(lineas)} lineas. Primeras 3 (recortadas):")
            for linea in lineas[:3]:
                print("     ", linea[:200])
        else:
            print("   No se creo el archivo.")
    except Exception as error:
        print("   La exportacion fallo:", error)
finally:
    interfaz.restaurar_base()
    print("\nProyecto restaurado.")