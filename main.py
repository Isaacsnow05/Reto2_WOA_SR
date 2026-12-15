"""Archivo principal: corre los experimentos y genera tablas y gráficas."""

import argparse
import os
import sys

import numpy as np


def leer_argumentos(lista_argumentos=None):
    """Lee las opciones de la terminal (--corridas, --iteraciones, etc.)."""
    analizador = argparse.ArgumentParser(
        description="Reto 2: WOA con Jerarquías Estocásticas (resorte y viga soldada)"
    )
    analizador.add_argument("--corridas", type=int, default=30)
    analizador.add_argument("--ballenas", type=int, default=30)
    analizador.add_argument("--iteraciones", type=int, default=500)
    analizador.add_argument("--procesos", type=int, default=os.cpu_count() or 1)
    analizador.add_argument("--semilla-base", type=int, default=2024)
    analizador.add_argument("--carpeta-salida", type=str, default="resultados")
    analizador.add_argument("--problemas", nargs="+", choices=["resorte", "viga"],
                            default=["resorte", "viga"])
    analizador.add_argument("--sin-graficas", action="store_true")
    analizador.add_argument("--cargar", type=str, default=None,
                            help="Ruta a un .pkl para regraficar sin recalcular")
    argumentos, _desconocidos = analizador.parse_known_args(lista_argumentos)
    return argumentos


def imprimir_mejores_soluciones(resultados, problemas):
    """Imprime la mejor solución de cada problema y la compara con el óptimo conocido."""
    print("\n=== Mejores soluciones encontradas ===")
    for nombre, por_pf in resultados.items():
        problema = problemas[nombre]
        mejor = None
        for resumen in por_pf.values():
            for corrida in resumen.corridas:
                if not corrida.es_factible:
                    continue
                if mejor is None or corrida.mejor_valor_objetivo < mejor.mejor_valor_objetivo:
                    mejor = corrida
        print(f"\n{problema.nombre}")
        if mejor is None:
            print("  Ninguna corrida factible.")
            continue
        restricciones = np.asarray(problema.funcion_restricciones(mejor.mejor_solucion))
        error_relativo = (abs(mejor.mejor_valor_objetivo - problema.valor_optimo_referencia)
                          / abs(problema.valor_optimo_referencia) * 100.0)
        print(f"  Pf = {mejor.probabilidad_pf}, semilla = {mejor.semilla}")
        for etiqueta, valor in zip(problema.nombres_variables, mejor.mejor_solucion):
            print(f"  {etiqueta} = {valor:.8f}")
        print(f"  f(x) = {mejor.mejor_valor_objetivo:.8f}   phi = {mejor.mejor_violacion:.3e}")
        print("  g_i(x) = " + ", ".join(f"{g:.6f}" for g in restricciones))
        print(f"  Óptimo de referencia = {problema.valor_optimo_referencia:.8f}  "
              f"error relativo = {error_relativo:.4f} %")


def ejecutar_programa(lista_argumentos=None):
    """Corre todo el programa."""
    argumentos = leer_argumentos(lista_argumentos)
    from problemas import PROBLEMAS
    from experimentos import (ejecutar_todos_los_experimentos, guardar_resultados_pickle,
                              cargar_resultados_pickle)

    carpeta = argumentos.carpeta_salida
    os.makedirs(carpeta, exist_ok=True)

    if argumentos.cargar:
        resultados = cargar_resultados_pickle(argumentos.cargar)
    else:
        resultados = ejecutar_todos_los_experimentos(
            nombres_problemas=argumentos.problemas,
            numero_corridas=argumentos.corridas,
            numero_ballenas=argumentos.ballenas,
            numero_iteraciones=argumentos.iteraciones,
            numero_procesos=argumentos.procesos,
            semilla_base=argumentos.semilla_base,
        )
        ruta_pickle = guardar_resultados_pickle(resultados, os.path.join(carpeta, "resultados.pkl"))
        print(f"Resultados guardados en {ruta_pickle}")

    problemas = {nombre: PROBLEMAS[nombre] for nombre in resultados}

    # importamos aqui para que funcione aunque no este matplotlib
    from tablas import imprimir_tabla_consola, generar_tabla_latex, guardar_resultados_csv
    imprimir_tabla_consola(resultados, problemas)
    print("Tabla LaTeX:", generar_tabla_latex(resultados, problemas,
                                              os.path.join(carpeta, "tabla_resultados.tex")))
    print("CSV:", guardar_resultados_csv(resultados, os.path.join(carpeta, "resultados.csv")))

    if not argumentos.sin_graficas:
        import matplotlib
        # si no hay pantalla (linux sin interfaz) guardamos las graficas sin mostrarlas
        if (sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
                and "google.colab" not in sys.modules):
            matplotlib.use("Agg")
        from graficas import (graficar_convergencia, graficar_proporcion_factible,
                              graficar_proporcion_comparada)
        for nombre_problema, resumenes_por_pf in resultados.items():
            problema_actual = problemas[nombre_problema]
            print("Gráfica:", graficar_convergencia(resumenes_por_pf, problema_actual, carpeta))
            print("Gráfica:", graficar_proporcion_factible(resumenes_por_pf, problema_actual, carpeta))
            print("Gráfica:", graficar_proporcion_comparada(resumenes_por_pf, problema_actual, carpeta))

    imprimir_mejores_soluciones(resultados, problemas)
    return resultados


if __name__ == "__main__":
    ejecutar_programa()
