"""
32_acciones_internas.py
Comprueba si el agente fijo quedo "atrapado" en la zona plana del margen:
muestra, para cada tamano, la accion interna (-1 a +1) de cada parametro, el valor antes del recorte
y el valor aplicado. No usa PowerFactory.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tesis_electronica_fijo"))
import configuracion as cfg
from stable_baselines3 import SAC
from entorno import EntornoBESS
from entorno_fijo import estado_tamano

carpeta = cfg.CARPETA_RESULTADOS / "agente_fijo" / "semilla_0"
m = cfg.MARGEN_ACCION


def antes_del_recorte(nombre, a):
    """Valor del parametro con el rango ampliado por el margen, ANTES de recortar."""
    lo, hi = cfg.RANGOS_ACCION[nombre]
    ancho = hi - lo
    lo_amp, hi_amp = lo - m * ancho, hi + m * ancho
    return lo_amp + (a + 1) / 2 * (hi_amp - lo_amp)


# Umbral de la zona plana: a partir de esta accion interna (en valor absoluto) el valor se recorta
umbral = 1 / (1 + 2 * m)
print(f"Margen = {m} -> zona plana para |accion interna| > {umbral:.3f}\n")

# 1) El ultimo bloque disponible, para todos los tamanos
bloques = sorted(carpeta.glob("agente_bloque_*.zip"))
modelo = SAC.load(bloques[-1], device="cpu")
print(f"=== {bloques[-1].name}: accion interna -> antes del recorte -> aplicado ===")
tamanos = sorted(set(cfg.TAMANOS_FIJO_ENTRENAMIENTO + cfg.TAMANOS_FIJO_PRUEBA))
for tamano in tamanos:
    accion, _ = modelo.predict(estado_tamano(tamano), deterministic=True)
    aplicado = EntornoBESS.accion_fisica(accion)
    partes = []
    for i, nombre in enumerate(cfg.ORDEN_ACCION):
        plana = "PLANA" if abs(accion[i]) > umbral else "     "
        partes.append(f"{nombre}: {accion[i]:+.3f} -> {antes_del_recorte(nombre, accion[i]):6.2f} -> "
                      f"{aplicado[nombre]:5.2f} {plana}")
    print(f"   {tamano:4d} MVA | " + " | ".join(partes))

# 2) La evolucion de 550 MVA, bloque por bloque
print("\n=== 550 MVA, bloque por bloque (acciones internas) ===")
for archivo in bloques:
    accion, _ = SAC.load(archivo, device="cpu").predict(estado_tamano(550), deterministic=True)
    print(f"   {archivo.stem} | " + " | ".join(f"{n}: {accion[i]:+.3f}" for i, n in enumerate(cfg.ORDEN_ACCION)))