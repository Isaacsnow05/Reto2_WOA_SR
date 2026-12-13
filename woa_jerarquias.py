"""
woa_jerarquias.py
=================
Algoritmo de Optimización de la Ballena (WOA, Mirjalili & Lewis 2016) con manejo
de restricciones mediante Jerarquías Estocásticas (Stochastic Ranking,
Runarsson & Yao 2000).
"""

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
    """Ordenamiento estocástico (burbuja estocástica) de Runarsson & Yao (2000).

    Devuelve los índices ordenados del mejor al peor. En cada barrido se
    comparan pares adyacentes: si ambos son factibles (phi == 0) o si un número
    u ~ U(0,1) es menor que Pf, se compara por la función objetivo f; en caso
    contrario se compara por la violación phi. Se intercambia cuando el de la
    derecha es mejor. Si un barrido completo no produce intercambios, termina.

    Parámetros:
        valores_objetivo: f de cada individuo.
        violaciones: phi de cada individuo.
        probabilidad_pf: probabilidad de comparar por f cuando hay infactibles.
        generador_aleatorio: np.random.Generator de la corrida.
        numero_barridos: barridos máximos (por defecto, el tamaño de la lista).
    """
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
        # Un número aleatorio por comparación, generado de una sola vez (rápido)
        numeros_u = generador_aleatorio.random(tamano - 1).tolist()
        for j in range(tamano - 1):
            izquierdo = indices_ordenados[j]
            derecho = indices_ordenados[j + 1]
            violacion_izquierdo = phis[izquierdo]
            violacion_derecho = phis[derecho]
            if (violacion_izquierdo == 0.0 and violacion_derecho == 0.0) or numeros_u[j] < probabilidad_pf:
                # Comparación por función objetivo
                derecho_es_mejor = valores[derecho] < valores[izquierdo]
            else:
                # Comparación por violación de restricciones
                derecho_es_mejor = violacion_derecho < violacion_izquierdo
            if derecho_es_mejor:
                indices_ordenados[j], indices_ordenados[j + 1] = derecho, izquierdo
                hubo_intercambio = True
        if not hubo_intercambio:
            break
    return np.array(indices_ordenados, dtype=int)


def es_mejor_por_factibilidad(objetivo_a: float, violacion_a: float,
                              objetivo_b: float, violacion_b: float) -> bool:
    """Reglas de Deb: ¿es la solución A mejor que la solución B?

    Factible vence a infactible; entre dos factibles gana el menor f; entre dos
    infactibles gana la menor violación phi. Solo se usa para llevar el registro
    del mejor histórico X* reportado (no guía la selección del algoritmo).
    """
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
    """Ejecuta UNA corrida del WOA con Jerarquías Estocásticas.

    Integración de SR: tras generar un hijo por ballena, se unen padres e hijos
    (2N individuos), se aplica el ordenamiento estocástico con Pf y se conservan
    los N primeros (selección de supervivientes mu+lambda, análoga a la selección
    (mu,lambda) de Runarsson & Yao). Además, el líder X* que guía el movimiento es
    el primero del ordenamiento estocástico de la población actual. Así Pf afecta
    a toda la población y no solo al líder.

    Justificación de parámetros (valores por defecto: 30 ballenas, 500 iteraciones,
    b = 1, p = 0.5): 30 ballenas y 500 iteraciones (15 000 evaluaciones de hijos) son un
    presupuesto habitual en la literatura de WOA para problemas de 3-4 variables; b = 1
    y p = 0.5 son los valores del artículo original de Mirjalili & Lewis (2016), que
    reparten por igual el acorralamiento y la espiral; a baja linealmente de 2 a 0.
    Pf = {0.2, 0.45, 0.8} son los valores pedidos; Runarsson & Yao recomiendan Pf ~ 0.45.

    Nota sobre A y C: r1 y r2 se muestrean por ballena Y por dimensión, así que
    A y C son vectores y |A_j| decide la rama (exploración si |A_j| >= 1,
    acorralamiento si |A_j| < 1) en cada dimensión j; p y l son escalares por
    ballena (la espiral se elige para todo el vector). Con A y C escalares (como en
    el código original de Mirjalili) la búsqueda se estancó en la viga soldada
    (promedio ~3.7 frente a ~1.74 con la versión por dimensión).
    """
    generador_aleatorio = np.random.default_rng(semilla)
    inicio = time.perf_counter()

    limites_inferiores = np.asarray(problema.limites_inferiores, dtype=float)
    limites_superiores = np.asarray(problema.limites_superiores, dtype=float)
    numero_variables = problema.numero_variables

    def evaluar_poblacion(posiciones):
        """Evalúa f(x) y phi(x) de cada fila de `posiciones`; devuelve (valores, violaciones)."""
        valores = np.empty(len(posiciones))
        violaciones_locales = np.empty(len(posiciones))
        for i in range(len(posiciones)):
            valores[i], violaciones_locales[i] = evaluar_solucion(problema, posiciones[i])
        return valores, violaciones_locales

    # --- Inicialización uniforme dentro de los límites ---
    posiciones_ballenas = limites_inferiores + generador_aleatorio.random(
        (numero_ballenas, numero_variables)
    ) * (limites_superiores - limites_inferiores)
    valores_objetivo, violaciones = evaluar_poblacion(posiciones_ballenas)

    # Mejor histórico X* (reglas de Deb), solo para reportar
    mejor_solucion = posiciones_ballenas[0].copy()
    mejor_valor = float(valores_objetivo[0])
    mejor_violacion = float(violaciones[0])

    def actualizar_mejor(posiciones, valores, phis):
        """Actualiza el mejor histórico X* con las reglas de Deb (solo para reportar)."""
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
        """Guarda en los historiales el estado de la generación `indice` (0 = inicial)."""
        historial_mejor_objetivo[indice] = mejor_valor
        historial_mejor_es_factible[indice] = mejor_violacion == 0.0
        mascara_factibles = violaciones == 0.0
        historial_proporcion_factible[indice] = float(np.mean(mascara_factibles))
        # Mejor de la generación actual (reglas de Deb): menor f entre los factibles;
        # si no hay factibles, el de menor violación.
        if np.any(mascara_factibles):
            historial_mejor_generacion_objetivo[indice] = float(np.min(valores_objetivo[mascara_factibles]))
            historial_mejor_generacion_es_factible[indice] = True
        else:
            indice_menor_violacion = int(np.argmin(violaciones))
            historial_mejor_generacion_objetivo[indice] = float(valores_objetivo[indice_menor_violacion])
            historial_mejor_generacion_es_factible[indice] = False

    registrar(0)

    for iteracion in range(numero_iteraciones):
        # Ec. (2.3) Mirjalili & Lewis 2016: a decrece linealmente de 2 a 0
        coeficiente_a = 2.0 - 2.0 * iteracion / numero_iteraciones
        # a2 decrece de -1 a -2 (l ~ U[a2, 1]), como en el código original
        coeficiente_a2 = -1.0 - iteracion / numero_iteraciones

        # El líder es el primero del ordenamiento estocástico de la población actual
        indices_lider = ordenamiento_estocastico(
            valores_objetivo, violaciones, probabilidad_pf, generador_aleatorio
        )
        lider = posiciones_ballenas[indices_lider[0]]

        # r1 y r2 por ballena y por dimensión; p y l por ballena
        aleatorios_r1 = generador_aleatorio.random((numero_ballenas, numero_variables))
        aleatorios_r2 = generador_aleatorio.random((numero_ballenas, numero_variables))
        probabilidad_p = generador_aleatorio.random(numero_ballenas)
        parametro_l = generador_aleatorio.uniform(coeficiente_a2, 1.0, numero_ballenas)
        indices_aleatorios = generador_aleatorio.integers(0, numero_ballenas, numero_ballenas)

        # Ec. (2.3)-(2.4): A = 2 a r1 - a ; C = 2 r2
        vector_A = (2.0 * coeficiente_a * aleatorios_r1 - coeficiente_a)
        vector_C = (2.0 * aleatorios_r2)
        # Se convierten p y l en columnas para aplicarlos a todas las dimensiones de cada ballena
        probabilidad_p_columna = probabilidad_p[:, None]
        parametro_l_columna = parametro_l[:, None]
        ballena_aleatoria = posiciones_ballenas[indices_aleatorios]

        # Fase 1: exploración (p < 0.5 y |A| >= 1), Ec. (2.7)-(2.8)
        distancia_exploracion = np.abs(vector_C * ballena_aleatoria - posiciones_ballenas)
        nuevas_exploracion = ballena_aleatoria - vector_A * distancia_exploracion
        # Fase 2: acorralamiento de la presa (p < 0.5 y |A| < 1), Ec. (2.1)-(2.2)
        distancia_a_presa = np.abs(vector_C * lider - posiciones_ballenas)
        nuevas_acorralamiento = lider - vector_A * distancia_a_presa
        # Fase 3: espiral (p >= 0.5), Ec. (2.5)-(2.6)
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

        # Mejor histórico con todos los hijos evaluados (reglas de Deb)
        actualizar_mejor(posiciones_hijos, valores_hijos, violaciones_hijos)

        # Selección de supervivientes (mu+lambda) con ordenamiento estocástico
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
