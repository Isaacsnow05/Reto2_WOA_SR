"""
tablas.py
=========
Tablas de resultados del Reto 2 (WOA + Jerarquías Estocásticas):
    imprimir_tabla_consola  -> tabla alineada en consola, una por problema
    generar_tabla_latex     -> tabla LaTeX (booktabs) guardada en un .tex
    guardar_resultados_csv  -> una fila por corrida, con la mejor solución

Solo usa la librería estándar y las estructuras de estructuras.py.
"""

import csv
import math
import os

from estructuras import ProblemaOptimizacion, ResumenExperimento

ENCABEZADOS_CONSOLA = [
    "Pf", "Promedio f", "Desv. est.", "Mejor", "Peor", "Mediana",
    "Corridas factibles (k/30)", "Factibles última gen. (promedio de ballenas)", "Óptimo ref.",
]


def _es_finito(valor) -> bool:
    """Indica si el valor numérico es finito (no NaN ni infinito)."""
    try:
        return math.isfinite(float(valor))
    except (TypeError, ValueError):
        return False


def _formato_decimal(valor, decimales: int = 6) -> str:
    """Formatea un número con una cantidad fija de decimales; 'N/D' si no es finito."""
    if not _es_finito(valor):
        return "N/D"
    return f"{float(valor):.{decimales}f}"


def _formato_cientifico(valor) -> str:
    """Formatea un número en notación científica con 3 decimales en la mantisa."""
    if not _es_finito(valor):
        return "N/D"
    return f"{float(valor):.3e}"


def _claves_ordenadas(resultados: dict, problemas: dict) -> list:
    """Devuelve las claves de problema en el orden de `problemas`, seguidas de las restantes."""
    claves = [clave for clave in problemas if clave in resultados]
    claves += [clave for clave in resultados if clave not in claves]
    return claves


def _nombre_y_optimo(clave: str, problemas: dict):
    """Devuelve el nombre legible del problema y su óptimo de referencia (NaN si no existe)."""
    problema = problemas.get(clave)
    if problema is None:
        return clave, float("nan")
    return problema.nombre, float(problema.valor_optimo_referencia)


def _imprimir_tabla_alineada(encabezados: list, filas: list) -> None:
    """Imprime una tabla de texto con columnas alineadas al ancho máximo de cada una."""
    anchos = [len(encabezado) for encabezado in encabezados]
    for fila in filas:
        for indice, celda in enumerate(fila):
            anchos[indice] = max(anchos[indice], len(celda))

    def formatear_fila(celdas):
        """Une las celdas de una fila en una cadena alineada según `anchos`; regresa str."""
        # La primera columna se alinea a la izquierda; las demás a la derecha
        partes = [celdas[0].ljust(anchos[0])]
        partes += [celda.rjust(ancho) for celda, ancho in zip(celdas[1:], anchos[1:])]
        return "  ".join(partes)

    print(formatear_fila(encabezados))
    print("-" * (sum(anchos) + 2 * (len(anchos) - 1)))
    for fila in filas:
        print(formatear_fila(fila))


def imprimir_tabla_consola(resultados: dict, problemas: dict) -> None:
    """
    Imprime en consola, por problema, una tabla con las estadísticas de cada Pf.

    `resultados` es dict[nombre_corto -> dict[Pf -> ResumenExperimento]] y
    `problemas` es dict[nombre_corto -> ProblemaOptimizacion] (para nombre y óptimo).
    """
    for clave in _claves_ordenadas(resultados, problemas):
        nombre, optimo = _nombre_y_optimo(clave, problemas)
        filas = []
        for pf in sorted(resultados[clave]):
            resumen: ResumenExperimento = resultados[clave][pf]
            total_corridas = len(resumen.corridas)
            filas.append([
                f"{resumen.probabilidad_pf:g}",
                _formato_decimal(resumen.promedio_objetivo),
                _formato_cientifico(resumen.desviacion_estandar_objetivo),
                _formato_decimal(resumen.mejor_objetivo),
                _formato_decimal(resumen.peor_objetivo),
                _formato_decimal(resumen.mediana_objetivo),
                f"{resumen.corridas_factibles}/{total_corridas}",
                _formato_decimal(resumen.promedio_factibles_ultima_generacion, 2),
                _formato_decimal(optimo),
            ])
        print(f"\nProblema: {nombre}")
        _imprimir_tabla_alineada(ENCABEZADOS_CONSOLA, filas)
    print()


def _escapar_latex(texto: str) -> str:
    """Escapa los caracteres especiales de LaTeX en un texto plano."""
    reemplazos = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(reemplazos.get(caracter, caracter) for caracter in texto)


def _formato_latex_cientifico(valor) -> str:
    """Notación científica en modo matemático, p. ej. $1.234\\times10^{-5}$."""
    if not _es_finito(valor):
        return "N/D"
    mantisa, exponente = f"{float(valor):.3e}".split("e")
    return f"${mantisa}\\times10^{{{int(exponente)}}}$"


def generar_tabla_latex(resultados: dict, problemas: dict, ruta_salida: str) -> str:
    """
    Genera una tabla LaTeX (table + tabular con booktabs), una fila por (problema, Pf).

    El nombre del problema aparece solo en la primera fila de cada bloque y el mejor
    promedio de cada problema va en negritas. El texto se guarda en `ruta_salida`
    y también se devuelve.
    """
    lineas = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        "\\caption{Resultados de 30 corridas independientes del WOA con Jerarquías "
        "Estocásticas por problema y valor de $P_f$. En negritas, el mejor promedio "
        "de cada problema.}",
        "\\label{tab:resultados}",
        "\\begin{tabular}{llrrrrrcrr}",
        "\\toprule",
        "Problema & $P_f$ & Promedio $f$ & Desv. est. & Mejor & Peor & Mediana & "
        "Factibles (k/30) & Factibles última gen. & Óptimo ref. \\\\",
        "\\midrule",
    ]

    for indice_bloque, clave in enumerate(_claves_ordenadas(resultados, problemas)):
        nombre, optimo = _nombre_y_optimo(clave, problemas)
        resumenes = resultados[clave]
        pfs = sorted(resumenes)

        # Mejor promedio del problema (se ignoran promedios no finitos)
        promedios_validos = [(resumenes[pf].promedio_objetivo, pf) for pf in pfs
                             if _es_finito(resumenes[pf].promedio_objetivo)]
        pf_mejor = min(promedios_validos)[1] if promedios_validos else None

        if indice_bloque > 0:
            lineas.append("\\midrule")

        for indice_fila, pf in enumerate(pfs):
            resumen = resultados[clave][pf]
            total_corridas = len(resumen.corridas)

            promedio_txt = _formato_decimal(resumen.promedio_objetivo)
            if pf == pf_mejor:
                promedio_txt = f"\\textbf{{{promedio_txt}}}"

            celdas = [
                _escapar_latex(nombre) if indice_fila == 0 else "",
                f"{resumen.probabilidad_pf:g}",
                promedio_txt,
                _formato_latex_cientifico(resumen.desviacion_estandar_objetivo),
                _formato_decimal(resumen.mejor_objetivo),
                _formato_decimal(resumen.peor_objetivo),
                _formato_decimal(resumen.mediana_objetivo),
                f"{resumen.corridas_factibles}/{total_corridas}",
                _formato_decimal(resumen.promedio_factibles_ultima_generacion, 2),
                _formato_decimal(optimo),
            ]
            lineas.append(" & ".join(celdas) + " \\\\")

    lineas += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    texto_latex = "\n".join(lineas) + "\n"

    os.makedirs(os.path.dirname(os.path.abspath(ruta_salida)), exist_ok=True)
    with open(ruta_salida, "w", encoding="utf-8") as archivo:
        archivo.write(texto_latex)
    return texto_latex


def guardar_resultados_csv(resultados: dict, ruta_salida: str) -> str:
    """
    Guarda un CSV con una fila por corrida: problema, Pf, semilla, mejor valor objetivo,
    violación, factibilidad, factibles en la última generación, tiempo y las variables
    de la mejor solución (x1..xn). Devuelve la ruta del archivo.
    """
    # Número máximo de variables entre todos los problemas, para el encabezado
    numero_variables = 0
    for resumenes in resultados.values():
        for resumen in resumenes.values():
            for corrida in resumen.corridas:
                numero_variables = max(numero_variables, len(corrida.mejor_solucion))

    encabezados = [
        "problema", "pf", "semilla", "mejor_valor_objetivo", "mejor_violacion",
        "es_factible", "factibles_ultima_generacion", "tiempo_segundos",
    ] + [f"x{indice}" for indice in range(1, numero_variables + 1)]

    os.makedirs(os.path.dirname(os.path.abspath(ruta_salida)), exist_ok=True)
    with open(ruta_salida, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(encabezados)
        for clave, resumenes in resultados.items():
            for pf in sorted(resumenes):
                for corrida in resumenes[pf].corridas:
                    variables = [float(valor) for valor in corrida.mejor_solucion]
                    # Rellena con celdas vacías si el problema tiene menos variables
                    variables += [""] * (numero_variables - len(variables))
                    escritor.writerow([
                        clave,
                        corrida.probabilidad_pf,
                        corrida.semilla,
                        corrida.mejor_valor_objetivo,
                        corrida.mejor_violacion,
                        corrida.es_factible,
                        corrida.factibles_ultima_generacion,
                        corrida.tiempo_segundos,
                    ] + variables)
    return ruta_salida
