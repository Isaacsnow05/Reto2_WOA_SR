"""Gráficas de convergencia y de porcentaje de factibles."""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from estructuras import ProblemaOptimizacion, ResumenExperimento

# colores de cada Pf
COLORES_POR_PF = {
    0.2: "#0072B2",   # azul
    0.45: "#E69F00",  # naranja
    0.8: "#CC79A7",   # morado
}
COLOR_POR_DEFECTO = "#444444"
ESTILOS_POR_PF = {
    0.2: "-",
    0.45: "--",
    0.8: "-.",
}
ESTILO_POR_DEFECTO = "-"

COLOR_FACTIBLE = "#009E73"       # verde bluish (Okabe-Ito)
COLOR_NO_FACTIBLE = "#D55E00"    # bermellón (Okabe-Ito)
TOLERANCIA_PF = 1e-9             # tolerancia para comparar Pf como float
DPI_FIGURAS = 200


def _valor_por_pf(probabilidad_pf, diccionario, valor_por_defecto):
    """Busca el valor de un Pf en un diccionario."""
    for clave, valor in diccionario.items():
        if abs(clave - probabilidad_pf) < TOLERANCIA_PF:
            return valor
    return valor_por_defecto


def color_por_pf(probabilidad_pf: float) -> str:
    """Color de la línea de cada Pf."""
    return _valor_por_pf(probabilidad_pf, COLORES_POR_PF, COLOR_POR_DEFECTO)


def estilo_por_pf(probabilidad_pf: float) -> str:
    """Estilo de línea de cada Pf."""
    return _valor_por_pf(probabilidad_pf, ESTILOS_POR_PF, ESTILO_POR_DEFECTO)


def etiqueta_pf(probabilidad_pf: float) -> str:
    """Texto de la leyenda, por ejemplo 'Pf = 0.45'."""
    return f"Pf = {probabilidad_pf:g}"


def _ruta_salida(carpeta_salida: str, nombre_archivo: str) -> str:
    """Crea la carpeta si no existe y regresa la ruta del archivo."""
    os.makedirs(carpeta_salida, exist_ok=True)
    return os.path.join(carpeta_salida, nombre_archivo)


def _guardar_figura(figura, ruta: str) -> str:
    """Guarda la figura en PNG y la cierra."""
    figura.savefig(ruta, dpi=DPI_FIGURAS, bbox_inches="tight")
    plt.close(figura)
    return ruta


def _porcentaje_factible(resumen: ResumenExperimento) -> np.ndarray:
    """Porcentaje de ballenas factibles en cada generación (corrida mediana)."""
    proporcion = np.asarray(resumen.corrida_mediana.historial_proporcion_factible, dtype=float)
    return np.clip(proporcion * 100.0, 0.0, 100.0)


def graficar_convergencia(resumenes_por_pf: dict, problema: ProblemaOptimizacion,
                          carpeta_salida: str) -> str:
    """Gráfica de convergencia de la corrida mediana con los tres Pf."""
    figura, eje = plt.subplots(figsize=(9, 5.5))
    valores_finitos = []

    for pf in sorted(resumenes_por_pf):
        corrida = resumenes_por_pf[pf].corrida_mediana
        # mejor ballena de cada generación
        if corrida.historial_mejor_generacion_objetivo is not None:
            mejor_objetivo = np.asarray(corrida.historial_mejor_generacion_objetivo, dtype=float)
            mejor_es_factible = np.asarray(corrida.historial_mejor_generacion_es_factible, dtype=bool)
        else:
            mejor_objetivo = np.asarray(corrida.historial_mejor_objetivo, dtype=float)
            mejor_es_factible = np.asarray(corrida.historial_mejor_es_factible, dtype=bool)
        generaciones = np.arange(mejor_objetivo.size)
        color = color_por_pf(pf)

        eje.plot(generaciones, mejor_objetivo, color=color, linestyle=estilo_por_pf(pf),
                 linewidth=1.8, zorder=2)

        # x en las generaciones donde el mejor no es factible (no todas, para que se vea bien)
        indices_no_factibles = np.flatnonzero(~mejor_es_factible)
        paso_marcadores = max(1, mejor_objetivo.size // 100)
        indices_no_factibles = indices_no_factibles[::paso_marcadores]
        if indices_no_factibles.size > 0:
            eje.scatter(generaciones[indices_no_factibles], mejor_objetivo[indices_no_factibles],
                        marker="x", s=30, linewidths=1.3, color=color, zorder=3)

        valores_finitos.append(mejor_objetivo[np.isfinite(mejor_objetivo)])

    # linea del optimo conocido
    eje.axhline(problema.valor_optimo_referencia, color="gray", linestyle=":",
                linewidth=1.5, zorder=1)

    # escala log solo si no hay valores negativos
    todos_los_valores = np.concatenate(valores_finitos + [np.array([problema.valor_optimo_referencia],
                                                                   dtype=float)])
    if todos_los_valores.size > 0 and np.all(todos_los_valores > 0):
        eje.set_yscale("log")

    manejadores_leyenda = []
    etiquetas_leyenda = []
    for pf in sorted(resumenes_por_pf):
        manejadores_leyenda.append(Line2D([0], [0], color=color_por_pf(pf),
                                          linestyle=estilo_por_pf(pf), linewidth=1.8))
        etiquetas_leyenda.append(etiqueta_pf(pf))
    manejadores_leyenda.append(Line2D([], [], linestyle="none", marker="x", markersize=8,
                                      markeredgewidth=1.6, color="#333333"))
    etiquetas_leyenda.append("Generación no factible (×)")
    manejadores_leyenda.append(Line2D([0], [0], color="gray", linestyle=":", linewidth=1.5))
    etiquetas_leyenda.append("Óptimo de referencia")

    eje.set_title(f"Convergencia (ejecución mediana) — {problema.nombre}", fontweight="bold")
    eje.set_xlabel("Generación")
    eje.set_ylabel("f(x) del mejor individuo de la generación")
    eje.grid(True, which="both", alpha=0.3)
    # leyenda afuera para que no tape las lineas
    eje.legend(manejadores_leyenda, etiquetas_leyenda, loc="upper left",
               bbox_to_anchor=(1.01, 1.0), framealpha=0.95)

    ruta = _ruta_salida(carpeta_salida, f"convergencia_{problema.nombre_corto}.png")
    return _guardar_figura(figura, ruta)


def graficar_proporcion_factible(resumenes_por_pf: dict, problema: ProblemaOptimizacion,
                                 carpeta_salida: str) -> str:
    """Porcentaje de factibles y no factibles por generación, una gráfica por Pf."""
    pfs_ordenadas = sorted(resumenes_por_pf)
    figura, matriz_ejes = plt.subplots(1, len(pfs_ordenadas), figsize=(5.2 * len(pfs_ordenadas), 4.8),
                                       sharey=True, squeeze=False)
    ejes = matriz_ejes[0]

    for eje, pf in zip(ejes, pfs_ordenadas):
        factible_pct = _porcentaje_factible(resumenes_por_pf[pf])
        no_factible_pct = 100.0 - factible_pct
        generaciones = np.arange(factible_pct.size)

        eje.stackplot(generaciones, factible_pct, no_factible_pct,
                      colors=[COLOR_FACTIBLE, COLOR_NO_FACTIBLE], alpha=0.85)
        eje.set_title(etiqueta_pf(pf), fontweight="bold")
        eje.set_xlabel("Generación")
        eje.set_ylabel("% de la población")
        eje.set_xlim(0, max(generaciones.size - 1, 1))
        eje.set_ylim(0, 100)
        eje.grid(True, alpha=0.3)

    manejadores = [Patch(facecolor=COLOR_FACTIBLE, alpha=0.85, label="Factibles"),
                   Patch(facecolor=COLOR_NO_FACTIBLE, alpha=0.85, label="No factibles")]
    figura.legend(handles=manejadores, loc="lower center", ncol=2, frameon=False,
                  bbox_to_anchor=(0.5, -0.02))
    figura.suptitle(f"Proporción de soluciones factibles/no factibles — {problema.nombre}",
                    fontsize=13, fontweight="bold")
    figura.tight_layout(rect=[0, 0.08, 1, 0.93])

    ruta = _ruta_salida(carpeta_salida, f"proporcion_factible_{problema.nombre_corto}.png")
    return _guardar_figura(figura, ruta)


def graficar_proporcion_comparada(resumenes_por_pf: dict, problema: ProblemaOptimizacion,
                                  carpeta_salida: str) -> str:
    """Porcentaje de factibles de los tres Pf en una sola gráfica."""
    figura, eje = plt.subplots(figsize=(9, 5))
    longitud_maxima = 0

    for pf in sorted(resumenes_por_pf):
        factible_pct = _porcentaje_factible(resumenes_por_pf[pf])
        generaciones = np.arange(factible_pct.size)
        longitud_maxima = max(longitud_maxima, factible_pct.size)
        eje.plot(generaciones, factible_pct, color=color_por_pf(pf), linestyle=estilo_por_pf(pf),
                 linewidth=2.0, label=etiqueta_pf(pf))

    eje.set_title(f"Proporción de soluciones factibles por Pf — {problema.nombre}", fontweight="bold")
    eje.set_xlabel("Generación")
    eje.set_ylabel("% de la población factible")
    eje.set_xlim(0, max(longitud_maxima - 1, 1))
    eje.set_ylim(0, 100)
    eje.grid(True, alpha=0.3)
    eje.legend(loc="lower right", framealpha=0.95)

    ruta = _ruta_salida(carpeta_salida, f"proporcion_comparada_{problema.nombre_corto}.png")
    return _guardar_figura(figura, ruta)
