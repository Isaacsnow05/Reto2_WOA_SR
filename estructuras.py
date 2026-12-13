"""
estructuras.py
==============
Contrato de datos compartido por todos los módulos del Reto 2.

Define las estructuras que viajan entre:
    problemas.py       -> ProblemaOptimizacion
    woa_jerarquias.py  -> ResultadoCorrida
    experimentos.py    -> ResumenExperimento
    graficas.py / tablas.py (solo leen estas estructuras)
"""

from dataclasses import dataclass, field
from typing import Callable, List

import numpy as np


@dataclass
class ProblemaOptimizacion:
    """Describe un problema de optimización con restricciones g_i(x) <= 0."""

    nombre: str                                   # Nombre legible, p. ej. "Resorte de compresión"
    nombre_corto: str                             # Clave corta: "resorte" o "viga"
    nombres_variables: List[str]                  # p. ej. ["t1 (d)", "t2 (D)", "t3 (N)"]
    limites_inferiores: np.ndarray                # Límite inferior de cada variable
    limites_superiores: np.ndarray                # Límite superior de cada variable
    funcion_objetivo: Callable[[np.ndarray], float]           # f(x)
    funcion_restricciones: Callable[[np.ndarray], np.ndarray]  # vector [g_1(x), ..., g_m(x)]
    valor_optimo_referencia: float                # Mejor valor conocido en la literatura
    solucion_referencia: np.ndarray               # Vector x asociado al valor de referencia

    @property
    def numero_variables(self) -> int:
        """Número de variables de decisión del problema."""
        return len(self.limites_inferiores)


@dataclass
class ResultadoCorrida:
    """Resultado de UNA ejecución independiente del WOA con Jerarquías Estocásticas."""

    nombre_problema: str                  # nombre_corto del problema
    probabilidad_pf: float                # Pf usada en el ordenamiento estocástico
    semilla: int                          # Semilla del generador aleatorio
    mejor_solucion: np.ndarray            # Mejor vector encontrado (reglas de factibilidad)
    mejor_valor_objetivo: float           # f(mejor_solucion)
    mejor_violacion: float                # phi(mejor_solucion); 0.0 si es factible
    es_factible: bool                     # True si mejor_violacion == 0
    # Historiales con longitud (iteraciones + 1): índice 0 = población inicial
    historial_mejor_objetivo: np.ndarray       # f del mejor histórico en cada generación
    historial_mejor_es_factible: np.ndarray    # bool: ¿el mejor histórico era factible?
    historial_proporcion_factible: np.ndarray  # fracción [0, 1] de ballenas factibles
    factibles_ultima_generacion: int      # Nº de ballenas factibles en la última generación
    tamano_poblacion: int                 # Nº de ballenas
    tiempo_segundos: float                # Tiempo de cómputo de la corrida
    # Mejor individuo DE CADA GENERACIÓN (reglas de Deb dentro de la población actual).
    # Es la curva que se grafica: muestra cuándo el mejor de la población es no factible.
    historial_mejor_generacion_objetivo: np.ndarray = None
    historial_mejor_generacion_es_factible: np.ndarray = None


@dataclass
class ResumenExperimento:
    """Estadísticas de las 30 corridas de una combinación (problema, Pf)."""

    nombre_problema: str
    probabilidad_pf: float
    corridas: List[ResultadoCorrida] = field(default_factory=list)
    promedio_objetivo: float = float("nan")        # Media de mejor_valor_objetivo (corridas factibles)
    desviacion_estandar_objetivo: float = float("nan")
    mejor_objetivo: float = float("nan")
    peor_objetivo: float = float("nan")
    mediana_objetivo: float = float("nan")
    corridas_factibles: int = 0                    # Corridas que terminaron con solución factible
    promedio_factibles_ultima_generacion: float = float("nan")
    indice_corrida_mediana: int = -1               # Índice en `corridas` de la ejecución mediana

    @property
    def corrida_mediana(self) -> ResultadoCorrida:
        """Devuelve la corrida mediana (la que se grafica en convergencia y % de factibles)."""
        return self.corridas[self.indice_corrida_mediana]
