"""
experimentos.py
===============
Ejecución de las 30 corridas independientes por (problema, Pf) y resumen
estadístico.

Semillas: la corrida k (k = 0..29) usa semilla = SEMILLA_BASE + k. Las MISMAS 30
semillas se usan para cada Pf (números aleatorios comunes), lo que permite una
comparación pareada entre valores de Pf; dentro de cada configuración las
corridas son independientes entre sí (semillas distintas).
"""

import pickle
import time
from multiprocessing import Pool
from typing import Dict, List

import numpy as np

from estructuras import ProblemaOptimizacion, ResultadoCorrida, ResumenExperimento
from problemas import PROBLEMAS
from woa_jerarquias import ejecutar_woa_jerarquias

VALORES_PF = (0.2, 0.45, 0.8)
NUMERO_CORRIDAS = 30
SEMILLA_BASE = 2024


def resumir_corridas(corridas: List[ResultadoCorrida]) -> ResumenExperimento:
    """Calcula las estadísticas de un conjunto de corridas.

    Promedio, desviación estándar muestral (ddof=1), mejor, peor y mediana se
    calculan solo sobre las corridas factibles. La ejecución mediana se obtiene
    ordenando todas las corridas por (no factible, violación, f) y tomando la
    posición n//2.
    """
    resumen = ResumenExperimento(
        nombre_problema=corridas[0].nombre_problema,
        probabilidad_pf=corridas[0].probabilidad_pf,
        corridas=list(corridas),
    )
    valores_factibles = np.array([c.mejor_valor_objetivo for c in corridas if c.es_factible])
    resumen.corridas_factibles = int(len(valores_factibles))
    if len(valores_factibles) > 0:
        resumen.promedio_objetivo = float(np.mean(valores_factibles))
        resumen.desviacion_estandar_objetivo = (
            float(np.std(valores_factibles, ddof=1)) if len(valores_factibles) > 1 else 0.0
        )
        resumen.mejor_objetivo = float(np.min(valores_factibles))
        resumen.peor_objetivo = float(np.max(valores_factibles))
        resumen.mediana_objetivo = float(np.median(valores_factibles))
    resumen.promedio_factibles_ultima_generacion = float(
        np.mean([c.factibles_ultima_generacion for c in corridas])
    )
    indices_ordenados = sorted(
        range(len(corridas)),
        key=lambda i: (not corridas[i].es_factible, corridas[i].mejor_violacion,
                       corridas[i].mejor_valor_objetivo),
    )
    resumen.indice_corrida_mediana = indices_ordenados[len(corridas) // 2]
    return resumen


def _ejecutar_una_corrida(argumentos):
    """Función de nivel de módulo (pickleable) para multiprocessing."""
    nombre_corto, probabilidad_pf, semilla, numero_ballenas, numero_iteraciones = argumentos
    return ejecutar_woa_jerarquias(
        PROBLEMAS[nombre_corto], probabilidad_pf, semilla, numero_ballenas, numero_iteraciones
    )


def ejecutar_experimento(
    problema: ProblemaOptimizacion,
    probabilidad_pf: float,
    numero_corridas: int = NUMERO_CORRIDAS,
    numero_ballenas: int = 30,
    numero_iteraciones: int = 500,
    numero_procesos: int = 1,
    semilla_base: int = SEMILLA_BASE,
) -> ResumenExperimento:
    """Ejecuta `numero_corridas` corridas de un problema con un Pf dado."""
    tareas = [
        (problema.nombre_corto, probabilidad_pf, semilla_base + k, numero_ballenas,
         numero_iteraciones)
        for k in range(numero_corridas)
    ]
    if numero_procesos > 1:
        with Pool(processes=numero_procesos) as piscina:
            corridas = piscina.map(_ejecutar_una_corrida, tareas)
    else:
        corridas = [_ejecutar_una_corrida(t) for t in tareas]
    return resumir_corridas(corridas)


def ejecutar_todos_los_experimentos(
    nombres_problemas=None,
    valores_pf=VALORES_PF,
    numero_corridas: int = NUMERO_CORRIDAS,
    numero_ballenas: int = 30,
    numero_iteraciones: int = 500,
    numero_procesos: int = 1,
    semilla_base: int = SEMILLA_BASE,
) -> Dict[str, Dict[float, ResumenExperimento]]:
    """Ejecuta todos los experimentos; devuelve resultados[nombre_corto][pf]."""
    if nombres_problemas is None:
        nombres_problemas = list(PROBLEMAS.keys())
    resultados = {}
    for nombre in nombres_problemas:
        resultados[nombre] = {}
        for pf in valores_pf:
            inicio = time.perf_counter()
            print(f"[{nombre}] Pf={pf} : {numero_corridas} corridas...", flush=True)
            resumen = ejecutar_experimento(
                PROBLEMAS[nombre], pf, numero_corridas, numero_ballenas,
                numero_iteraciones, numero_procesos, semilla_base,
            )
            resultados[nombre][pf] = resumen
            print(
                f"[{nombre}] Pf={pf} listo en {time.perf_counter() - inicio:.1f}s | "
                f"factibles={resumen.corridas_factibles}/{numero_corridas} | "
                f"mejor={resumen.mejor_objetivo:.6f} promedio={resumen.promedio_objetivo:.6f}",
                flush=True,
            )
    return resultados


def ejecutar_una_corrida(nombre_problema: str, probabilidad_pf: float, semilla: int,
                         numero_ballenas: int = 30, numero_iteraciones: int = 500) -> dict:
    """API cómoda para una GUI: lanza UNA ejecución y devuelve un diccionario con
    claves: resultado (ResultadoCorrida), historial_mejor (f del mejor por generación),
    historial_mejor_es_factible, porcentaje_factibles (0-100 por generación),
    mejor_x, mejor_f, mejor_g (vector g_i(x)), es_factible."""
    problema = PROBLEMAS[nombre_problema]
    r = ejecutar_woa_jerarquias(problema, probabilidad_pf, semilla, numero_ballenas,
                                numero_iteraciones)
    return {
        "resultado": r,
        "historial_mejor": r.historial_mejor_generacion_objetivo,
        "historial_mejor_es_factible": r.historial_mejor_generacion_es_factible,
        "porcentaje_factibles": r.historial_proporcion_factible * 100.0,
        "mejor_x": r.mejor_solucion,
        "mejor_f": r.mejor_valor_objetivo,
        "mejor_g": np.asarray(problema.funcion_restricciones(r.mejor_solucion)),
        "es_factible": r.es_factible,
    }


def guardar_resultados_pickle(resultados, ruta: str) -> str:
    """Guarda los resultados en un archivo pickle."""
    with open(ruta, "wb") as archivo:
        pickle.dump(resultados, archivo)
    return ruta


def cargar_resultados_pickle(ruta: str):
    """Carga resultados guardados con guardar_resultados_pickle."""
    with open(ruta, "rb") as archivo:
        return pickle.load(archivo)
