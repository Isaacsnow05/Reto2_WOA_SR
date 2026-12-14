"""
figuras_articulo.py
===================
Genera las figuras del artículo que no produce graficas.py:

    boxplot_costos.png            Figura 1: distribución del f final de las corridas factibles
    historico_promedio.png        Figura 4: mejor histórico promedio con banda intercuartil
    proporcion_factible_panel.png Figura 5: panel 2x3 de proporción factible (corrida mediana)
    convergencia_{resorte,viga}.png          Figuras 2 y 3: convergencia de la corrida mediana
    proporcion_comparada_{resorte,viga}.png  Figuras 6 y 7: % factible de los tres Pf

Las últimas cuatro son versiones compactas (sin título, leyenda interior) de las de
graficas.py, pensadas para una columna del artículo.

Lee resultados/resultados.pkl (en la raíz del proyecto) y escribe en articulo/figuras/.

Uso (desde cualquier carpeta):
    python articulo/figuras_articulo.py [ruta_pkl] [carpeta_salida]
"""

import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

CARPETA_ARTICULO = os.path.dirname(os.path.abspath(__file__))
RAIZ_PROYECTO = os.path.dirname(CARPETA_ARTICULO)
# Permite importar estructuras.py (necesario para deserializar el pkl) y graficas.py
if RAIZ_PROYECTO not in sys.path:
    sys.path.insert(0, RAIZ_PROYECTO)

from graficas import (COLOR_FACTIBLE, COLOR_NO_FACTIBLE, DPI_FIGURAS,  # noqa: E402
                      color_por_pf, estilo_por_pf)

RUTA_PKL_DEFECTO = os.path.join(RAIZ_PROYECTO, "resultados", "resultados.pkl")
CARPETA_SALIDA_DEFECTO = os.path.join(CARPETA_ARTICULO, "figuras")
NOMBRES_PROBLEMAS = {"resorte": "Resorte de compresión", "viga": "Viga soldada"}
OPTIMOS_REFERENCIA = {"resorte": 0.012665, "viga": 1.724852}
PFS = (0.2, 0.45, 0.8)


def cargar_resultados(ruta_pkl: str) -> dict:
    """Carga el diccionario {problema: {Pf: ResumenExperimento}} guardado en un pickle."""
    with open(ruta_pkl, "rb") as archivo:
        return pickle.load(archivo)


def _guardar(figura, carpeta: str, nombre: str) -> str:
    """Guarda la figura en PNG (mismo dpi que graficas.py), la cierra y devuelve la ruta."""
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, nombre)
    figura.savefig(ruta, dpi=DPI_FIGURAS, bbox_inches="tight")
    plt.close(figura)
    return ruta


def figura_boxplot_costos(resultados: dict, carpeta: str) -> str:
    """
    Figura 1: boxplot del f final de las corridas factibles por Pf, con un panel por
    problema, escala logarítmica, línea punteada en f* y la fracción de corridas
    factibles en la etiqueta de cada caja.
    """
    figura, ejes = plt.subplots(1, 2, figsize=(10, 4.6))
    for eje, nombre in zip(ejes, ("resorte", "viga")):
        datos, etiquetas, colores = [], [], []
        for pf in PFS:
            resumen = resultados[nombre][pf]
            valores = [c.mejor_valor_objetivo for c in resumen.corridas if c.es_factible]
            datos.append(valores)
            etiquetas.append(f"$P_f$={pf:g}\n({len(valores)}/{len(resumen.corridas)} fact.)")
            colores.append(color_por_pf(pf))
        caja = eje.boxplot(datos, patch_artist=True, widths=0.6,
                           medianprops=dict(color="black", linewidth=1.6),
                           flierprops=dict(marker="o", markersize=3, markerfacecolor="none"))
        for parche, color in zip(caja["boxes"], colores):
            parche.set_facecolor(color)
            parche.set_alpha(0.45)
        eje.set_xticks(range(1, len(PFS) + 1))
        eje.set_xticklabels(etiquetas, fontsize=8)
        eje.axhline(OPTIMOS_REFERENCIA[nombre], color="gray", linestyle=":", linewidth=1.5,
                    label="$f^*$ de referencia")
        eje.set_yscale("log")
        eje.set_title(NOMBRES_PROBLEMAS[nombre])
        eje.set_ylabel("f(x) final (corridas factibles)")
        eje.grid(True, which="both", axis="y", alpha=0.3)
        eje.legend(loc="upper left", framealpha=0.95)
    figura.tight_layout()
    return _guardar(figura, carpeta, "boxplot_costos.png")


def figura_historico_promedio(resultados: dict, carpeta: str) -> str:
    """
    Figura 4: mejor valor histórico promedio de las 30 corridas por generación
    (historial_mejor_objetivo) con banda entre los percentiles 25 y 75, un panel por
    problema, escala logarítmica y línea punteada en f*.
    """
    figura, ejes = plt.subplots(1, 2, figsize=(10, 4.2))
    for eje, nombre in zip(ejes, ("resorte", "viga")):
        for pf in PFS:
            matriz = np.array([c.historial_mejor_objetivo for c in resultados[nombre][pf].corridas],
                              dtype=float)
            generaciones = np.arange(matriz.shape[1])
            promedio = matriz.mean(axis=0)
            q25, q75 = np.percentile(matriz, [25, 75], axis=0)
            color = color_por_pf(pf)
            eje.fill_between(generaciones, q25, q75, color=color, alpha=0.15, linewidth=0)
            eje.plot(generaciones, promedio, color=color, linestyle=estilo_por_pf(pf),
                     linewidth=1.8, label=f"$P_f$ = {pf:g}")
        eje.axhline(OPTIMOS_REFERENCIA[nombre], color="gray", linestyle=":", linewidth=1.5,
                    label="$f^*$ de referencia")
        eje.set_yscale("log")
        eje.set_xlim(0, matriz.shape[1] - 1)
        eje.set_title(NOMBRES_PROBLEMAS[nombre])
        eje.set_xlabel("Generación")
        eje.set_ylabel("mejor histórico promedio")
        eje.grid(True, which="both", alpha=0.3)
        eje.legend(loc="upper right", framealpha=0.95, fontsize=8)
    figura.tight_layout()
    return _guardar(figura, carpeta, "historico_promedio.png")


def figura_proporcion_factible_panel(resultados: dict, carpeta: str) -> str:
    """
    Figura 5: panel 2x3 (filas = problema, columnas = Pf) con el área apilada del
    porcentaje de ballenas factibles (verde) y no factibles (naranja) por generación
    en la corrida mediana.
    """
    figura, ejes = plt.subplots(2, 3, figsize=(11, 5.4), sharex=True, sharey=True)
    for fila, nombre in enumerate(("resorte", "viga")):
        for columna, pf in enumerate(PFS):
            eje = ejes[fila][columna]
            resumen = resultados[nombre][pf]
            proporcion = np.asarray(resumen.corrida_mediana.historial_proporcion_factible, dtype=float)
            factible = np.clip(proporcion * 100.0, 0.0, 100.0)
            generaciones = np.arange(factible.size)
            eje.stackplot(generaciones, factible, 100.0 - factible,
                          colors=[COLOR_FACTIBLE, COLOR_NO_FACTIBLE])
            eje.set_title(f"{NOMBRES_PROBLEMAS[nombre]}, $P_f$ = {pf:g}", fontsize=9)
            eje.set_xlim(0, factible.size - 1)
            eje.set_ylim(0, 100)
            if fila == 1:
                eje.set_xlabel("Generación")
            if columna == 0:
                eje.set_ylabel("% población")
    manejadores = [Patch(facecolor=COLOR_FACTIBLE, label="Factibles"),
                   Patch(facecolor=COLOR_NO_FACTIBLE, label="No factibles")]
    figura.legend(handles=manejadores, loc="lower center", ncol=2, frameon=False,
                  bbox_to_anchor=(0.5, -0.03))
    figura.tight_layout(rect=[0, 0.05, 1, 1])
    return _guardar(figura, carpeta, "proporcion_factible_panel.png")


def figura_convergencia_compacta(resultados: dict, nombre: str, carpeta: str) -> str:
    """
    Figuras 2 y 3: convergencia del mejor individuo de cada generación en la corrida
    mediana de cada Pf (escala log), marcas x en generaciones no factibles y línea de f*.
    Versión compacta de graficas.graficar_convergencia: sin título y con leyenda interior.
    """
    figura, eje = plt.subplots(figsize=(4.6, 2.7))
    for pf in PFS:
        corrida = resultados[nombre][pf].corrida_mediana
        objetivo = np.asarray(corrida.historial_mejor_generacion_objetivo, dtype=float)
        es_factible = np.asarray(corrida.historial_mejor_generacion_es_factible, dtype=bool)
        generaciones = np.arange(objetivo.size)
        color = color_por_pf(pf)
        eje.plot(generaciones, objetivo, color=color, linestyle=estilo_por_pf(pf), linewidth=1.6,
                 label=f"$P_f$ = {pf:g}")
        indices = np.flatnonzero(~es_factible)[::max(1, objetivo.size // 100)]
        if indices.size:
            eje.scatter(generaciones[indices], objetivo[indices], marker="x", s=14, linewidths=1.0,
                        color=color, zorder=3)
    eje.axhline(OPTIMOS_REFERENCIA[nombre], color="gray", linestyle=":", linewidth=1.3,
                label="$f^*$ de referencia")
    eje.plot([], [], linestyle="none", marker="x", color="#333333", label="mejor no factible (×)")
    eje.set_yscale("log")
    eje.set_xlim(0, objetivo.size - 1)
    eje.set_xlabel("Generación")
    eje.set_ylabel("f(x) del mejor individuo")
    eje.grid(True, which="both", alpha=0.3)
    eje.legend(loc="center right", fontsize=7, framealpha=0.95)
    figura.tight_layout()
    return _guardar(figura, carpeta, f"convergencia_{nombre}.png")


def figura_proporcion_comparada_compacta(resultados: dict, nombre: str, carpeta: str) -> str:
    """
    Figuras 6 y 7: porcentaje de ballenas factibles por generación de los tres Pf
    (corrida mediana) en una sola gráfica compacta, sin título y con leyenda interior.
    """
    figura, eje = plt.subplots(figsize=(4.6, 2.6))
    for pf in PFS:
        proporcion = np.asarray(resultados[nombre][pf].corrida_mediana.historial_proporcion_factible,
                                dtype=float)
        eje.plot(np.arange(proporcion.size), np.clip(proporcion * 100.0, 0, 100),
                 color=color_por_pf(pf), linestyle=estilo_por_pf(pf), linewidth=1.6,
                 label=f"$P_f$ = {pf:g}")
    eje.set_xlim(0, proporcion.size - 1)
    eje.set_ylim(-3, 103)
    eje.set_xlabel("Generación")
    eje.set_ylabel("% de la población factible")
    eje.grid(True, alpha=0.3)
    eje.legend(loc="center right", fontsize=7, framealpha=0.95)
    figura.tight_layout()
    return _guardar(figura, carpeta, f"proporcion_comparada_{nombre}.png")


def generar_todas(ruta_pkl: str = RUTA_PKL_DEFECTO, carpeta: str = CARPETA_SALIDA_DEFECTO) -> list:
    """Genera todas las figuras y devuelve la lista de rutas creadas."""
    resultados = cargar_resultados(ruta_pkl)
    return [figura_boxplot_costos(resultados, carpeta),
            figura_historico_promedio(resultados, carpeta),
            figura_proporcion_factible_panel(resultados, carpeta)] + [
        funcion(resultados, nombre, carpeta)
        for nombre in ("resorte", "viga")
        for funcion in (figura_convergencia_compacta, figura_proporcion_comparada_compacta)]


if __name__ == "__main__":
    ruta_entrada = sys.argv[1] if len(sys.argv) > 1 else RUTA_PKL_DEFECTO
    ruta_salida = sys.argv[2] if len(sys.argv) > 2 else CARPETA_SALIDA_DEFECTO
    for ruta in generar_todas(ruta_entrada, ruta_salida):
        print("Generada:", ruta)
