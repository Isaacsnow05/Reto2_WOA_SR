"""Algoritmo de ballenas (WOA) con Jerarquías Estocásticas para manejar las restricciones."""

import time
from typing import Optional

import numpy as np

from estructuras import ProblemaOptimizacion, ResultadoCorrida
from problemas import evaluar_solucion


def ordenamiento_estocastico(
    valores_objetivo,
    violaciones,
    probabilidad_pf: float,
    generador_aleatorio: np.random.Generator,
    numero_barridos: Optional[int] = None,
) -> np.ndarray:
    """Jerarquías estocásticas: ordena la población de mejor a peor (burbuja con Pf)."""
    valores = [float(v) for v in valores_objetivo]
    phis = [float(v) for v in violaciones]
    tamano = len(valores)
    indices_ordenados = list(range(tamano))
    if numero_barridos is None:
        numero_barridos = tamano
    if tamano < 2:
        return np.array(indices_ordenados, dtype=int)

    for _ in range(numero_barridos):
        hubo_intercambio = False
        # un numero u para cada comparacion
        numeros_u = generador_aleatorio.random(tamano - 1).tolist()
        for j in range(tamano - 1):
            izquierdo = indices_ordenados[j]
            derecho = indices_ordenados[j + 1]
            violacion_izquierdo = phis[izquierdo]
            violacion_derecho = phis[derecho]
            if (violacion_izquierdo == 0.0 and violacion_derecho == 0.0) or numeros_u[j] < probabilidad_pf:
                # se compara por f
                derecho_es_mejor = valores[derecho] < valores[izquierdo]
            else:
                # se compara por phi
                derecho_es_mejor = violacion_derecho < violacion_izquierdo
            if derecho_es_mejor:
                indices_ordenados[j], indices_ordenados[j + 1] = derecho, izquierdo
                hubo_intercambio = True
        if not hubo_intercambio:
            break
    return np.array(indices_ordenados, dtype=int)


def es_mejor_por_factibilidad(objetivo_a: float, violacion_a: float,
                              objetivo_b: float, violacion_b: float) -> bool:
    """Reglas de Deb: regresa True si A es mejor que B (solo para guardar el mejor histórico)."""
    a_es_factible = violacion_a == 0.0
    b_es_factible = violacion_b == 0.0
    if a_es_factible and b_es_factible:
        return objetivo_a < objetivo_b
    if a_es_factible != b_es_factible:
        return a_es_factible
    return violacion_a < violacion_b


def ejecutar_woa_jerarquias(
    problema: ProblemaOptimizacion,
    probabilidad_pf: float,
    semilla: int,
    numero_ballenas: int = 30,
    numero_iteraciones: int = 500,
    constante_espiral_b: float = 1.0,
) -> ResultadoCorrida:
    """Corre una vez el WOA con Jerarquías Estocásticas."""
    generador_aleatorio = np.random.default_rng(semilla)
    inicio = time.perf_counter()

    limites_inferiores = np.asarray(problema.limites_inferiores, dtype=float)
    limites_superiores = np.asarray(problema.limites_superiores, dtype=float)
    numero_variables = problema.numero_variables

    def evaluar_poblacion(posiciones):
        """Calcula f(x) y phi(x) de cada ballena."""
        valores = np.empty(len(posiciones))
        violaciones_locales = np.empty(len(posiciones))
        for i in range(len(posiciones)):
            valores[i], violaciones_locales[i] = evaluar_solucion(problema, posiciones[i])
        return valores, violaciones_locales

    # poblacion inicial al azar dentro de los limites
    posiciones_ballenas = limites_inferiores + generador_aleatorio.random(
        (numero_ballenas, numero_variables)
    ) * (limites_superiores - limites_inferiores)
    valores_objetivo, violaciones = evaluar_poblacion(posiciones_ballenas)

    # mejor solucion encontrada (solo para reportarla, no cambia la busqueda)
    mejor_solucion = posiciones_ballenas[0].copy()
    mejor_valor = float(valores_objetivo[0])
    mejor_violacion = float(violaciones[0])

    def actualizar_mejor(posiciones, valores, phis):
        """Guarda la mejor solución encontrada hasta ahora."""
        nonlocal mejor_solucion, mejor_valor, mejor_violacion
        for i in range(len(posiciones)):
            if es_mejor_por_factibilidad(valores[i], phis[i], mejor_valor, mejor_violacion):
                mejor_solucion = posiciones[i].copy()
                mejor_valor = float(valores[i])
                mejor_violacion = float(phis[i])

    actualizar_mejor(posiciones_ballenas, valores_objetivo, violaciones)

    historial_mejor_objetivo = np.empty(numero_iteraciones + 1)
    historial_mejor_es_factible = np.empty(numero_iteraciones + 1, dtype=bool)
    historial_proporcion_factible = np.empty(numero_iteraciones + 1)

    historial_mejor_generacion_objetivo = np.empty(numero_iteraciones + 1)
    historial_mejor_generacion_es_factible = np.empty(numero_iteraciones + 1, dtype=bool)

    def registrar(indice):
        """Guarda los datos de esta generación para las gráficas."""
        historial_mejor_objetivo[indice] = mejor_valor
        historial_mejor_es_factible[indice] = mejor_violacion == 0.0
        mascara_factibles = violaciones == 0.0
        historial_proporcion_factible[indice] = float(np.mean(mascara_factibles))
        # mejor de esta generacion: menor f entre los factibles, o menor phi si no hay factibles
        if np.any(mascara_factibles):
            historial_mejor_generacion_objetivo[indice] = float(np.min(valores_objetivo[mascara_factibles]))
            historial_mejor_generacion_es_factible[indice] = True
        else:
            indice_menor_violacion = int(np.argmin(violaciones))
            historial_mejor_generacion_objetivo[indice] = float(valores_objetivo[indice_menor_violacion])
            historial_mejor_generacion_es_factible[indice] = False

    registrar(0)

    for iteracion in range(numero_iteraciones):
        # a baja de 2 a 0
        coeficiente_a = 2.0 - 2.0 * iteracion / numero_iteraciones
        # a2 baja de -1 a -2, sirve para sacar l
        coeficiente_a2 = -1.0 - iteracion / numero_iteraciones

        # el lider es el primero despues de ordenar con jerarquias estocasticas
        indices_lider = ordenamiento_estocastico(
            valores_objetivo, violaciones, probabilidad_pf, generador_aleatorio
        )
        lider = posiciones_ballenas[indices_lider[0]]

        # r1 y r2 son por ballena y por variable; p y l uno por ballena
        aleatorios_r1 = generador_aleatorio.random((numero_ballenas, numero_variables))
        aleatorios_r2 = generador_aleatorio.random((numero_ballenas, numero_variables))
        probabilidad_p = generador_aleatorio.random(numero_ballenas)
        parametro_l = generador_aleatorio.uniform(coeficiente_a2, 1.0, numero_ballenas)
        indices_aleatorios = generador_aleatorio.integers(0, numero_ballenas, numero_ballenas)

        # A = 2*a*r1 - a,  C = 2*r2
        vector_A = (2.0 * coeficiente_a * aleatorios_r1 - coeficiente_a)
        vector_C = (2.0 * aleatorios_r2)
        # p y l en columna para usarlos en todas las variables de la ballena
        probabilidad_p_columna = probabilidad_p[:, None]
        parametro_l_columna = parametro_l[:, None]
        ballena_aleatoria = posiciones_ballenas[indices_aleatorios]

        # buscar presa: p < 0.5 y |A| >= 1 (se mueve hacia una ballena al azar)
        distancia_exploracion = np.abs(vector_C * ballena_aleatoria - posiciones_ballenas)
        nuevas_exploracion = ballena_aleatoria - vector_A * distancia_exploracion
        # rodear presa: p < 0.5 y |A| < 1 (se acerca al lider)
        distancia_a_presa = np.abs(vector_C * lider - posiciones_ballenas)
        nuevas_acorralamiento = lider - vector_A * distancia_a_presa
        # espiral: p >= 0.5
        distancia_espiral = np.abs(lider - posiciones_ballenas)
        nuevas_espiral = (
            distancia_espiral * np.exp(constante_espiral_b * parametro_l_columna)
            * np.cos(2.0 * np.pi * parametro_l_columna) + lider
        )

        usar_espiral = probabilidad_p_columna >= 0.5
        usar_exploracion = (~usar_espiral) & (np.abs(vector_A) >= 1.0)
        posiciones_hijos = np.where(
            usar_espiral,
            nuevas_espiral,
            np.where(usar_exploracion, nuevas_exploracion, nuevas_acorralamiento),
        )
        posiciones_hijos = np.clip(posiciones_hijos, limites_inferiores, limites_superiores)
        valores_hijos, violaciones_hijos = evaluar_poblacion(posiciones_hijos)

        # revisar si algun hijo es mejor que el mejor guardado
        actualizar_mejor(posiciones_hijos, valores_hijos, violaciones_hijos)

        # juntamos padres e hijos, ordenamos y nos quedamos con los mejores 30 (mu+lambda)
        posiciones_unidas = np.vstack((posiciones_ballenas, posiciones_hijos))
        valores_unidos = np.concatenate((valores_objetivo, valores_hijos))
        violaciones_unidas = np.concatenate((violaciones, violaciones_hijos))
        indices_ordenados = ordenamiento_estocastico(
            valores_unidos, violaciones_unidas, probabilidad_pf, generador_aleatorio
        )[:numero_ballenas]
        posiciones_ballenas = posiciones_unidas[indices_ordenados]
        valores_objetivo = valores_unidos[indices_ordenados]
        violaciones = violaciones_unidas[indices_ordenados]

        registrar(iteracion + 1)

    return ResultadoCorrida(
        nombre_problema=problema.nombre_corto,
        probabilidad_pf=probabilidad_pf,
        semilla=semilla,
        mejor_solucion=mejor_solucion,
        mejor_valor_objetivo=mejor_valor,
        mejor_violacion=mejor_violacion,
        es_factible=mejor_violacion == 0.0,
        historial_mejor_objetivo=historial_mejor_objetivo,
        historial_mejor_es_factible=historial_mejor_es_factible,
        historial_proporcion_factible=historial_proporcion_factible,
        factibles_ultima_generacion=int(np.sum(violaciones == 0.0)),
        tamano_poblacion=numero_ballenas,
        tiempo_segundos=time.perf_counter() - inicio,
        historial_mejor_generacion_objetivo=historial_mejor_generacion_objetivo,
        historial_mejor_generacion_es_factible=historial_mejor_generacion_es_factible,
    )
