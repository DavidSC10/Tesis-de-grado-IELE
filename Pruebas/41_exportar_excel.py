"""
41_exportar_excel.py
Genera resultados_enfoque_fijo.xlsx con todas las tablas de la evaluacion (no usa PowerFactory).
"""
import sys
import json
from pathlib import Path
import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from evaluar_fijo import CARPETA, leer_metricas, cumplimiento, grupos, cumple_fila
from barrido import cumple_zeta

SALIDA = CARPETA / "resultados_enfoque_fijo.xlsx"
VERDE, ROJO = PatternFill("solid", fgColor="C6EFCE"), PatternFill("solid", fgColor="FFC7CE")

# ---------- Las tablas ----------
esc = leer_metricas()
esc["cumple_escenario"] = esc.apply(lambda f: None if f["metodo"] == "sin_bess" else cumple_fila(f), axis=1)
esc["conjunto_linea"] = esc["linea_vista"].map({True: "entrenamiento", False: "prueba"})
esc["zeta_%"] = (100 * esc["zeta"]).round(2)

dim = cumplimiento(esc).sort_values(["tamano", "metodo"])
dim["zeta_min_%"] = (100 * dim["zeta_min"]).round(2)

filas = []
sin = esc[esc["metodo"] != "sin_bess"]
for (metodo, tamano, conjunto), g in sin.groupby(["metodo", "tamano", "conjunto_linea"]):
    n, r = g[~g["robustez"]], g[g["robustez"]]
    zmin = n.loc[~n["terminado"], "zeta"].min()
    filas.append({"metodo": metodo, "tamano": int(tamano), "conjunto_linea": conjunto,
                  "cumple": bool(cumple_zeta(zmin)) and not n["terminado"].any()
                            and n["v_700ms"].min() >= 0.8 and not r["terminado"].any(),
                  "zeta_min_%": round(100 * zmin, 2) if pd.notna(zmin) else None,
                  "terminaciones_150": int(r["terminado"].sum()), "escenarios_150": len(r),
                  "lineas_que_terminan": ", ".join(r.loc[r["terminado"], "linea"])})
conj = pd.DataFrame(filas).sort_values(["metodo", "tamano", "conjunto_linea"])

grp = grupos(esc).reset_index()

tol = leer_metricas(CARPETA / "tolerancia.csv")
tol["variante"] = pd.read_csv(CARPETA / "tolerancia.csv", sep=";", decimal=",", dtype=str)["variante"]
tol["cumple_escenario"] = tol.apply(cumple_fila, axis=1)
det = []
for (metodo, tamano, variante), g in tol.groupby(["metodo", "tamano", "variante"]):
    n, r = g[~g["robustez"]], g[g["robustez"]]
    det.append({"metodo": metodo, "tamano": int(tamano), "variante": variante, **{p: g[p].iloc[0] for p in cfg.ORDEN_ACCION},
                "cumple": bool(g["cumple_escenario"].all()),
                "zeta_min_%": round(100 * n.loc[~n["terminado"], "zeta"].min(), 2),
                "lineas_que_terminan_150": ", ".join(r.loc[r["terminado"], "linea"])})
tol_det = pd.DataFrame(det)
tol_res = (tol_det[tol_det["variante"] != "base"].groupby(["metodo", "tamano"])["cumple"].sum()
           .astype(int).rename("variaciones_que_cumplen_de_6").reset_index())

opt = []
for tamano in sorted(set(cfg.TAMANOS_FIJO_ENTRENAMIENTO + cfg.TAMANOS_FIJO_PRUEBA)):
    archivo = cfg.carpeta_tamano(tamano) / "ajuste_fijo_optuna.json"
    if archivo.exists():
        d = json.load(open(archivo, encoding="utf-8"))
        opt.append({"tamano": tamano, **d["parametros"], "R_promedio": d["R_promedio"],
                     "zeta_min_%": round(100 * d["mejor_zeta_min_normal"], 2),
                     "perdidas_150_en_busqueda": d["mejor_perdidas_150"], "intentos": d["n_intentos"]})
optuna = pd.DataFrame(opt)

archivo_ex = cfg.CARPETA_RESULTADOS / "agente_fijo" / "semilla_0" / "examenes.csv"
examenes = pd.read_csv(archivo_ex, sep=";", decimal=",") if archivo_ex.exists() else pd.DataFrame()

leeme = pd.DataFrame({"Contenido": [
    "Enfoque fijo: un ajuste (Ta, Dp, wc) por tamano del BESS, igual para todas las fallas.",
    f"Tamanos de entrenamiento del agente: {cfg.TAMANOS_FIJO_ENTRENAMIENTO}",
    f"Tamanos de prueba (no vistos): {cfg.TAMANOS_FIJO_PRUEBA}",
    f"Lineas de entrenamiento: {cfg.LINEAS_ENTRENAMIENTO} | Lineas de prueba: {cfg.LINEAS_PRUEBA}",
    "Despejes: 80, 90 y 100 ms (normales) y 150 ms (robustez).",
    "Cumple: zeta >= 8,0 % (una cifra decimal), V a 700 ms >= 0,8 pu e I <= 1,5 pu en los normales;"
    " y ninguna terminacion con 150 ms. El RoCoF se reporta aparte.",
    "Tolerancia: variaciones del ajuste (Dp +-5 %, Ta +-1 s, wc +-0,1) en las 6 lineas con 90 y 150 ms.",
    "Hojas: Dimensionamiento, Por conjunto, Grupos, Escenarios, Tolerancia resumen, Tolerancia detalle, "
    "Optuna, Examenes agente."]})

# ---------- Escribir y dar formato ----------
hojas = {"Leeme": leeme, "Dimensionamiento": dim, "Por conjunto": conj, "Grupos": grp, "Escenarios": esc,
         "Tolerancia resumen": tol_res, "Tolerancia detalle": tol_det, "Optuna": optuna, "Examenes agente": examenes}
with pd.ExcelWriter(SALIDA, engine="openpyxl") as escritor:
    for nombre, df in hojas.items():
        df.to_excel(escritor, sheet_name=nombre, index=False)
        hoja = escritor.sheets[nombre]
        hoja.freeze_panes = "A2"
        for celda in hoja[1]:
            celda.font = Font(bold=True)
        for i, columna in enumerate(df.columns, start=1):
            ancho = max(len(str(columna)), *(len(str(v)) for v in df[columna].head(200))) if len(df) else len(str(columna))
            hoja.column_dimensions[get_column_letter(i)].width = min(ancho + 2, 60)
            if str(columna).startswith("cumple"):
                for fila in range(2, len(df) + 2):
                    valor = hoja.cell(row=fila, column=i).value
                    if valor is True:
                        hoja.cell(row=fila, column=i).fill = VERDE
                    elif valor is False:
                        hoja.cell(row=fila, column=i).fill = ROJO
print(f"Excel guardado en: {SALIDA}")