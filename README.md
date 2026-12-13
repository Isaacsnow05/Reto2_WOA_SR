# Reto 2 — Manejo de restricciones en optimización continua (WOA + Jerarquías Estocásticas)

<!-- Autores: completar -->

Proyecto de la materia Algoritmos Bioinspirados (ESCOM-IPN). Se implementa el algoritmo de optimización por ballenas (WOA) con el manejo de restricciones por **Jerarquías Estocásticas** (Stochastic Ranking) y se evalúa sobre dos problemas de ingeniería con restricciones: el resorte de compresión y la viga soldada.

## Algoritmo

**WOA (Whale Optimization Algorithm)** de Mirjalili & Lewis (2016). Cada ballena es una solución candidata. En cada generación, el parámetro `a` decrece linealmente de 2 a 0 y controla la fase de exploración (|A| ≥ 1, se toma una ballena aleatoria como referencia) o de explotación (|A| < 1, se rodea a la mejor solución o se sigue una espiral logarítmica con probabilidad 1/2). Los movimientos se aplican a la población y después los valores fuera de los límites se recortan a la frontera. El **líder** `X*` que guía el acorralamiento y la espiral es el primer individuo del ordenamiento estocástico de la población actual.

> **Detalle de implementación:** `r1` y `r2` se muestrean por ballena **y por dimensión**, por lo que `A` y `C` son vectores y `|A_j|` decide entre exploración y acorralamiento en cada dimensión `j`; `p` y `l` son escalares por ballena. Con `A` escalar (como en el código original de Mirjalili) la viga soldada se estancaba en f ≈ 3.7.

**Manejo de restricciones con Stochastic Ranking** (Runarsson & Yao, 2000). La población se ordena con un algoritmo de burbuja estocástica de hasta `n` pasadas (`n` = tamaño de la lista; termina antes si una pasada no hace intercambios). En cada comparación entre dos individuos vecinos se usa un número aleatorio `u ∈ [0, 1)`: si ambos son factibles, o si `u < P_f`, se compara por función objetivo; en otro caso se compara por violación total de restricciones `φ(x)`. El parámetro `P_f` (0.2, 0.45 o 0.8 en los experimentos) regula cuánto pesa la función objetivo frente a la factibilidad: valores altos favorecen la búsqueda por objetivo y valores bajos, la factibilidad.

**Selección μ+λ.** La población de padres (μ) y la de hijos generados por WOA (λ) se unen, se ordenan con Stochastic Ranking y se conservan las μ primeras. Como el orden es estocástico, `P_f` decide qué sobrevive: con `P_f` alto pueden sobrevivir soluciones no factibles de bajo `f` en lugar de las factibles.

**Mejor histórico.** La mejor solución reportada de cada corrida se elige con las reglas de factibilidad (Deb): una solución factible siempre supera a una no factible, entre dos factibles gana la de menor objetivo y entre dos no factibles la de menor `φ`. Este registro no influye en la búsqueda.

**Curva de convergencia.** Se grafica, para la ejecución mediana, el `f` del mejor individuo **de cada generación** (reglas de Deb dentro de la población). Las generaciones en las que ese individuo es no factible se marcan con `×`.

## Problemas

### Resorte de compresión (3 variables, 4 restricciones)

Variables $x = (d, D, N)$, donde $d$ es el diámetro del alambre, $D$ el diámetro medio de la espira y $N$ el número de espiras activas.

$$
\min_{x} \; f(x) = (N + 2)\, D\, d^{2}
$$

Restricciones $g_i(x) \le 0$:

$$
\begin{aligned}
g_1(x) &= 1 - \frac{D^{3} N}{71785\, d^{4}} \le 0 \\
g_2(x) &= \frac{4D^{2} - dD}{12566\,(D d^{3} - d^{4})} + \frac{1}{5108\, d^{2}} - 1 \le 0 \\
g_3(x) &= 1 - \frac{140.45\, d}{D^{2} N} \le 0 \\
g_4(x) &= \frac{D + d}{1.5} - 1 \le 0
\end{aligned}
$$

Límites: $0.05 \le d \le 2$, $0.25 \le D \le 1.3$, $2 \le N \le 15$.

Valor óptimo de referencia: $f^{*} \approx 0.012665$.

### Viga soldada (4 variables, 7 restricciones)

Variables $x = (h, l, t, b)$: altura de la soldadura, longitud de la soldadura, espesor de la barra y ancho de la barra.

$$
\min_{x} \; f(x) = 1.10471\, h^{2} l + 0.04811\, t\, b\, (14 + l)
$$

Restricciones (con $\tau(x)$ el esfuerzo cortante en la soldadura, $\sigma(x)$ el esfuerzo normal en la barra, $\delta(x)$ la deflexión de la punta y $P_c(x)$ la carga de pandeo):

$$
\begin{aligned}
g_1(x) &= \tau(x) - 13600 \le 0 \\
g_2(x) &= \sigma(x) - 30000 \le 0, \qquad \sigma(x) = \frac{504000}{t^{2} b} \\
g_3(x) &= h - b \le 0 \\
g_4(x) &= 0.10471\, h^{2} + 0.04811\, t\, b\,(14 + l) - 5 \le 0 \\
g_5(x) &= 0.125 - h \le 0 \\
g_6(x) &= \delta(x) - 0.25 \le 0, \qquad \delta(x) = \frac{65856000}{30\times10^{6}\, b\, t^{3}} \\
g_7(x) &= 6000 - P_c(x) \le 0
\end{aligned}
$$

Las expresiones completas de $\tau(x)$ y $P_c(x)$ están en Coello (2000) y se implementan en `problemas.py`.

Límites: $0.1 \le h \le 2$, $0.1 \le l \le 10$, $0.1 \le t \le 10$, $0.1 \le b \le 2$.

Valor óptimo de referencia: $f^{*} \approx 1.724852$.

## Estructura del repositorio

| Archivo | Contenido |
|---|---|
| `estructuras.py` | Clases `ProblemaOptimizacion`, `ResultadoCorrida` y `ResumenExperimento` compartidas por todos los módulos. |
| `problemas.py` | Funciones objetivo, restricciones, límites y óptimos de referencia de los dos problemas. |
| `woa_jerarquias.py` | Implementación del WOA con Stochastic Ranking y selección μ+λ. |
| `experimentos.py` | Ejecución de las corridas independientes para cada combinación (problema, Pf) y cálculo de estadísticas. |
| `graficas.py` | Figuras de convergencia y de proporción de soluciones factibles. |
| `tablas.py` | Tabla en consola, tabla LaTeX (booktabs) y CSV con todas las corridas. |
| `main.py` | Punto de entrada: línea de comandos, ejecución, guardado y gráficas. |
| `resultados/` | Carpeta de salida generada por `main.py` (por defecto). |

## Instalación

```bash
pip install -r requirements.txt
```

Dependencias: `numpy` (≥ 1.21) y `matplotlib` (≥ 3.5). No se requieren otras librerías.

## Ejecución local

```bash
python main.py                                  # 30 corridas, Pf ∈ {0.2, 0.45, 0.8}, ambos problemas
python main.py --corridas 5 --iteraciones 200   # prueba rápida
python main.py --problemas resorte
python main.py --cargar resultados/resultados.pkl   # regraficar sin recalcular
```

Opciones:

| Opción | Valor por defecto | Descripción |
|---|---|---|
| `--corridas` | 30 | Número de corridas independientes por (problema, Pf). |
| `--ballenas` | 30 | Tamaño de la población. |
| `--iteraciones` | 500 | Número de generaciones. |
| `--procesos` | núcleos de la CPU | Procesos en paralelo para las corridas. |
| `--semilla-base` | 2024 | Semilla base para la reproducibilidad. |
| `--carpeta-salida` | `resultados` | Carpeta donde se guardan los archivos generados. |
| `--problemas` | ambos | `{resorte,viga}`; se pueden elegir uno o los dos. |
| `--sin-graficas` | desactivada | No genera las figuras. |
| `--cargar RUTA` | — | Carga un `resultados.pkl` previo y regenera tablas y figuras sin recalcular. |

## Ejecución en Google Colab

```python
!git clone <URL_DEL_REPOSITORIO>
%cd <carpeta>
!pip install -r requirements.txt
!python main.py
```

Para mostrar las imágenes generadas en la misma celda:

```python
from IPython.display import Image, display
display(Image("resultados/convergencia_resorte.png"))
display(Image("resultados/convergencia_viga.png"))
```

## Parámetros del WOA y estadísticas

### Parámetros del WOA (justificación)
- 30 ballenas y 500 iteraciones (15 000 evaluaciones) es un presupuesto habitual para problemas de 3–4 variables.
- b = 1 y p = 0.5 son los valores del WOA original (Mirjalili & Lewis, 2016); el parámetro `a` decrece linealmente de 2 a 0.
- Pf ∈ {0.2, 0.45, 0.8} según el enunciado (Runarsson & Yao recomiendan Pf ≈ 0.45).
- 30 ejecuciones independientes por (problema, Pf) con semillas 2024..2053 (las mismas para cada Pf); cada corrida usa su propio generador aleatorio. Cumple las 20 de la práctica y las ≥30 del artículo.

### Estadísticas reportadas
- Promedio y desviación estándar se calculan sobre las corridas cuya mejor solución final es factible.
- "# factibles" es el promedio de ballenas factibles en la última generación.
- `ejecutar_woa_jerarquias(..., constante_espiral_b=1.0)` permite cambiar b (la GUI lo usa).

## Interfaz gráfica

Lanzar con:

```bash
python gui.py
```

Requiere `tkinter` (incluido en Python estándar) y `matplotlib`. La ventana permite:

- Configurar problema (resorte / viga soldada), Pf (0.2, 0.45, 0.8 o un valor propio), tamaño de población, iteraciones, parámetro `b` de la espiral y semilla (valores por defecto: Pf = 0.45, 30 ballenas, 500 iteraciones, b = 1, semilla 2024).
- **Ejecutar**: una corrida en un hilo aparte (la ventana no se congela; los botones se deshabilitan mientras corre).
- **Comparar Pf**: ejecuta los tres Pf con la misma semilla y los superpone.
- Pestañas: convergencia del mejor individuo por generación (marcas `x` rojas donde es no factible, escala log opcional), % de factibles vs no factibles por generación, detalle de resultados (x, f(x), cada g_i con CUMPLE/VIOLA, phi(x), factibilidad) y "Experimento completo" (tabla de `resultados/resultados.csv` y botón para abrir los PNG de `resultados/`).

Nota: un valor de `b` distinto de 1.0 se aplica sin modificar `woa_jerarquias.py`, recompilando en memoria su función con ese valor.

## Archivos de salida

Se guardan en la carpeta indicada con `--carpeta-salida` (por defecto `resultados/`):

- `resultados.pkl`: todos los resultados (permite regraficar con `--cargar`).
- `resultados.csv`: una fila por corrida, con la semilla, el mejor valor objetivo, la violación, la factibilidad, el tiempo y las variables de la mejor solución.
- `tabla_resultados.tex`: tabla LaTeX con booktabs lista para incluir en el reporte.
- `convergencia_*.png`: convergencia del mejor f(x) de la ejecución mediana, por problema.
- `proporcion_factible_*.png`: área apilada de la proporción de soluciones factibles y no factibles por generación, una subgráfica por Pf.
- `proporcion_comparada_*.png`: proporción de soluciones factibles de los tres Pf en una sola gráfica.

## Reproducibilidad

La corrida `k` usa la semilla `semilla_base + k`. Para cada valor de Pf se usan las mismas semillas, de modo que las diferencias entre Pf se deben al parámetro y no al azar. Con los mismos argumentos, los resultados son idénticos en ejecuciones distintas.

## Referencias

- Mirjalili, S., & Lewis, A. (2016). The Whale Optimization Algorithm. *Advances in Engineering Software*, 95, 51–67.
- Runarsson, T. P., & Yao, X. (2000). Stochastic ranking for constrained evolutionary optimization. *IEEE Transactions on Evolutionary Computation*, 4(3), 284–294.
- Coello Coello, C. A. (2000). Use of a self-adaptive penalty approach for engineering optimization problems. *Computers in Industry*, 41(2), 113–127. (Problemas de viga soldada y resorte de compresión.)
