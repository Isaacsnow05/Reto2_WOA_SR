"""Tablas de resultados: en consola, en LaTeX y en CSV."""

import csv
import math
import os

from estructuras import ProblemaOptimizacion, ResumenExperimento

ENCABEZADOS_CONSOLA = [
    "Pf", "Promedio f", "Desv. est.", "Mejor", "Peor", "Mediana",
    "Corridas factibles (k/30)", "Factibles última gen. (promedio de ballenas)", "Óptimo ref.",
]


def _es_finito(valor) -> bool:
    """Revisa que el número no sea NaN ni infinito."""
    try:
        return math.isfinite(float(valor))
    except (TypeError, ValueError):
        return False


def _formato_decimal(valor, decimales: int = 6) -> str:
    """Escribe un número con 6 decimales."""
    if not _es_finito(valor):
        return "N/D"
    return f"{float(valor):.{decimales}f}"


def _formato_cientifico(valor) -> str:
    """Escribe un número en notación científica."""
    if not _es_finito(valor):
        return "N/D"
    return f"{float(valor):.3e}"


def _claves_ordenadas(resultados: dict, problemas: dict) -> list:
    """Orden en que salen los problemas en la tabla."""
    claves = [clave for clave in problemas if clave in resultados]
    claves += [clave for clave in resultados if clave not in claves]
    return claves


def _nombre_y_optimo(clave: str, problemas: dict):
    """Nombre del problema y su óptimo conocido."""
    problema = problemas.get(clave)
    if problema is None:
        return clave, float("nan")
    return problema.nombre, float(problema.valor_optimo_referencia)


def _imprimir_tabla_alineada(encabezados: list, filas: list) -> None:
    """Imprime una tabla con las columnas alineadas."""
    anchos = [len(encabezado) for encabezado in encabezados]
    for fila in filas:
        for indice, celda in enumerate(fila):
            anchos[indice] = max(anchos[indice], len(celda))

    def formatear_fila(celdas):
        """Arma una fila de la tabla."""
        partes = [celdas[0].ljust(anchos[0])]
        partes += [celda.rjust(ancho) for celda, ancho in zip(celdas[1:], anchos[1:])]
        return "  ".join(partes)

    print(formatear_fila(encabezados))
    print("-" * (sum(anchos) + 2 * (len(anchos) - 1)))
    for fila in filas:
        print(formatear_fila(fila))


def imprimir_tabla_consola(resultados: dict, problemas: dict) -> None:
    """Imprime en la terminal la tabla de resultados."""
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
    """Cambia los caracteres que LaTeX no acepta tal cual."""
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
    """Notación científica para LaTeX."""
    if not _es_finito(valor):
        return "N/D"
    mantisa, exponente = f"{float(valor):.3e}".split("e")
    return f"${mantisa}\\times10^{{{int(exponente)}}}$"


def generar_tabla_latex(resultados: dict, problemas: dict, ruta_salida: str) -> str:
    """Genera la tabla de resultados en LaTeX para el reporte."""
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

        # mejor promedio, para ponerlo en negritas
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
    """Guarda un CSV con una fila por corrida."""
    # la viga tiene 4 variables y el resorte 3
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
                    # el resorte deja vacia la columna x4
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
