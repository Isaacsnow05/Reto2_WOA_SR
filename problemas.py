"""Los dos problemas: resorte de compresión y viga soldada."""

from typing import Dict

import numpy as np

from estructuras import ProblemaOptimizacion


# valor grande por si se divide entre cero
VALOR_PENALIZACION_GRANDE = 1e10


def calcular_violacion(valores_restricciones: np.ndarray) -> float:
    """phi(x): qué tanto se rompen las restricciones. Si es 0, la solución es factible."""
    # solo cuentan las que se rompen (g > 0)
    violaciones_positivas = np.maximum(0.0, np.asarray(valores_restricciones, dtype=float))
    return float(np.sum(violaciones_positivas ** 2))


# ---- Resorte ----
# x = [diametro del alambre, diametro medio, numero de espiras]

LIMITES_INFERIORES_RESORTE = np.array([0.05, 0.25, 2.0])
LIMITES_SUPERIORES_RESORTE = np.array([2.0, 1.30, 15.0])


def objetivo_resorte(x: np.ndarray) -> float:
    """f(x) del resorte: el peso, (N + 2) * D * d^2."""
    diametro_alambre = x[0]
    diametro_medio_espira = x[1]
    numero_espiras = x[2]
    return float((numero_espiras + 2.0) * diametro_medio_espira * diametro_alambre ** 2)


def restricciones_resorte(x: np.ndarray) -> np.ndarray:
    """Las 4 restricciones g(x) del resorte (deben ser <= 0)."""
    diametro_alambre = x[0]
    diametro_medio_espira = x[1]
    numero_espiras = x[2]

    # g1: deflexión mínima
    restriccion_deflexion_minima = 1.0 - (
        diametro_medio_espira ** 3 * numero_espiras
    ) / (71785.0 * diametro_alambre ** 4)

    # g2: esfuerzo cortante (cuidando que no se divida entre cero)
    denominador_esfuerzo_cortante = 12566.0 * (
        diametro_medio_espira * diametro_alambre ** 3 - diametro_alambre ** 4
    )
    if denominador_esfuerzo_cortante == 0.0:
        restriccion_esfuerzo_cortante = VALOR_PENALIZACION_GRANDE
    else:
        restriccion_esfuerzo_cortante = (
            (4.0 * diametro_medio_espira ** 2 - diametro_alambre * diametro_medio_espira)
            / denominador_esfuerzo_cortante
            + 1.0 / (5108.0 * diametro_alambre ** 2)
            - 1.0
        )

    # g3: frecuencia
    restriccion_frecuencia_oleaje = 1.0 - (
        140.45 * diametro_alambre
    ) / (diametro_medio_espira ** 2 * numero_espiras)

    # g4: diámetro exterior
    restriccion_diametro_exterior = (diametro_alambre + diametro_medio_espira) / 1.5 - 1.0

    return np.array([
        restriccion_deflexion_minima,
        restriccion_esfuerzo_cortante,
        restriccion_frecuencia_oleaje,
        restriccion_diametro_exterior,
    ], dtype=float)


# ---- Viga soldada ----
# x = [grosor de soldadura, largo de soldadura, altura de la barra, grosor de la barra]

CARGA_P = 6000.0                    # Carga aplicada (lb)
LONGITUD_L = 14.0                   # Longitud en voladizo (pulg)
MODULO_ELASTICIDAD_E = 30e6         # Módulo de elasticidad (psi)
MODULO_CORTANTE_G = 12e6            # Módulo de cortante (psi)
ESFUERZO_CORTANTE_MAX = 13600.0     # Esfuerzo cortante permisible (psi)
ESFUERZO_NORMAL_MAX = 30000.0       # Esfuerzo normal permisible (psi)
DEFLEXION_MAX = 0.25                # Deflexión máxima permisible (pulg)

LIMITES_INFERIORES_VIGA = np.array([0.1, 0.1, 0.1, 0.1])
LIMITES_SUPERIORES_VIGA = np.array([2.0, 10.0, 10.0, 2.0])


def calcular_esfuerzos_viga(x: np.ndarray) -> Dict[str, float]:
    """Calcula tau, sigma, delta y Pc, que usan las restricciones de la viga."""
    espesor_soldadura = x[0]
    longitud_soldadura = x[1]
    altura_viga = x[2]
    espesor_viga = x[3]

    # tau prima
    tau_prima = CARGA_P / (np.sqrt(2.0) * espesor_soldadura * longitud_soldadura)

    # M
    momento_flector = CARGA_P * (LONGITUD_L + longitud_soldadura / 2.0)

    # R
    radio_polar = np.sqrt(
        longitud_soldadura ** 2 / 4.0
        + ((espesor_soldadura + altura_viga) / 2.0) ** 2
    )

    # J
    momento_polar_inercia = 2.0 * (
        np.sqrt(2.0) * espesor_soldadura * longitud_soldadura
        * (longitud_soldadura ** 2 / 12.0 + ((espesor_soldadura + altura_viga) / 2.0) ** 2)
    )

    # tau biprima
    tau_biprima = momento_flector * radio_polar / momento_polar_inercia

    # tau total (con x2/(2R), el enunciado tenia 1/(2R) y estaba mal)
    esfuerzo_cortante_total = np.sqrt(
        tau_prima ** 2
        + 2.0 * tau_prima * tau_biprima * longitud_soldadura / (2.0 * radio_polar)
        + tau_biprima ** 2
    )

    # sigma
    esfuerzo_normal = 6.0 * CARGA_P * LONGITUD_L / (espesor_viga * altura_viga ** 2)

    # delta
    deflexion = 4.0 * CARGA_P * LONGITUD_L ** 3 / (
        MODULO_ELASTICIDAD_E * altura_viga ** 3 * espesor_viga
    )

    # Pc
    carga_pandeo_critica = (
        4.013 * MODULO_ELASTICIDAD_E
        * np.sqrt(altura_viga ** 2 * espesor_viga ** 6 / 36.0) / LONGITUD_L ** 2
    ) * (
        1.0 - altura_viga / (2.0 * LONGITUD_L)
        * np.sqrt(MODULO_ELASTICIDAD_E / (4.0 * MODULO_CORTANTE_G))
    )

    return {
        "tau_prima": float(tau_prima),
        "tau_biprima": float(tau_biprima),
        "esfuerzo_cortante_total": float(esfuerzo_cortante_total),
        "sigma": float(esfuerzo_normal),
        "delta": float(deflexion),
        "carga_pandeo_critica": float(carga_pandeo_critica),
    }


def objetivo_viga(x: np.ndarray) -> float:
    """f(x) de la viga: el costo de fabricación."""
    espesor_soldadura = x[0]
    longitud_soldadura = x[1]
    altura_viga = x[2]
    espesor_viga = x[3]
    return float(
        1.10471 * espesor_soldadura ** 2 * longitud_soldadura
        + 0.04811 * altura_viga * espesor_viga * (14.0 + longitud_soldadura)
    )


def restricciones_viga(x: np.ndarray) -> np.ndarray:
    """Las 7 restricciones g(x) de la viga (deben ser <= 0)."""
    espesor_soldadura = x[0]
    longitud_soldadura = x[1]
    altura_viga = x[2]
    espesor_viga = x[3]

    esfuerzos = calcular_esfuerzos_viga(x)

    restriccion_esfuerzo_cortante = esfuerzos["esfuerzo_cortante_total"] - ESFUERZO_CORTANTE_MAX
    restriccion_esfuerzo_normal = esfuerzos["sigma"] - ESFUERZO_NORMAL_MAX
    restriccion_geometria = espesor_soldadura - espesor_viga
    restriccion_costo = (
        0.10471 * espesor_soldadura ** 2
        + 0.04811 * altura_viga * espesor_viga * (14.0 + longitud_soldadura)
        - 5.0
    )
    restriccion_espesor_minimo = 0.125 - espesor_soldadura
    restriccion_deflexion = esfuerzos["delta"] - DEFLEXION_MAX
    restriccion_pandeo = CARGA_P - esfuerzos["carga_pandeo_critica"]

    return np.array([
        restriccion_esfuerzo_cortante,
        restriccion_esfuerzo_normal,
        restriccion_geometria,
        restriccion_costo,
        restriccion_espesor_minimo,
        restriccion_deflexion,
        restriccion_pandeo,
    ], dtype=float)


# los dos problemas con sus limites y optimos conocidos

PROBLEMA_RESORTE = ProblemaOptimizacion(
    nombre="Resorte de compresión",
    nombre_corto="resorte",
    nombres_variables=["t1 (d)", "t2 (D)", "t3 (N)"],
    limites_inferiores=LIMITES_INFERIORES_RESORTE,
    limites_superiores=LIMITES_SUPERIORES_RESORTE,
    funcion_objetivo=objetivo_resorte,
    funcion_restricciones=restricciones_resorte,
    valor_optimo_referencia=0.012665,
    solucion_referencia=np.array([0.051690, 0.356750, 11.287126]),
)

PROBLEMA_VIGA = ProblemaOptimizacion(
    nombre="Viga soldada (WBD)",
    nombre_corto="viga",
    nombres_variables=["x1 (h)", "x2 (l)", "x3 (t)", "x4 (b)"],
    limites_inferiores=LIMITES_INFERIORES_VIGA,
    limites_superiores=LIMITES_SUPERIORES_VIGA,
    funcion_objetivo=objetivo_viga,
    funcion_restricciones=restricciones_viga,
    valor_optimo_referencia=1.724852,
    solucion_referencia=np.array([0.205730, 3.470489, 9.036624, 0.205730]),
)

PROBLEMAS = {"resorte": PROBLEMA_RESORTE, "viga": PROBLEMA_VIGA}


def evaluar_solucion(problema: ProblemaOptimizacion, x: np.ndarray):
    """Calcula f(x) y phi(x) de una solución."""
    valor_objetivo = problema.funcion_objetivo(x)
    violacion = calcular_violacion(problema.funcion_restricciones(x))
    return float(valor_objetivo), float(violacion)


# prueba rapida: evaluar los optimos conocidos

if __name__ == "__main__":
    for problema_actual in (PROBLEMA_RESORTE, PROBLEMA_VIGA):
        print("=" * 60)
        print(f"Problema: {problema_actual.nombre}")
        print(f"Referencia f* = {problema_actual.valor_optimo_referencia}")
        solucion = problema_actual.solucion_referencia
        valor_objetivo_ref, violacion_ref = evaluar_solucion(problema_actual, solucion)
        restricciones_ref = problema_actual.funcion_restricciones(solucion)
        print(f"x = {solucion}")
        print(f"f(x) = {valor_objetivo_ref:.6f}")
        for indice_restriccion, valor_restriccion in enumerate(restricciones_ref, start=1):
            print(f"  g{indice_restriccion} = {valor_restriccion: .6e}")
        print(f"phi(x) = {violacion_ref:.6e}")

    print("=" * 60)
    print("Esfuerzos de la viga en la referencia:")
    for clave_esfuerzo, valor_esfuerzo in calcular_esfuerzos_viga(PROBLEMA_VIGA.solucion_referencia).items():
        print(f"  {clave_esfuerzo} = {valor_esfuerzo:.6f}")
