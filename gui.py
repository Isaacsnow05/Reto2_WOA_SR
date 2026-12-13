"""
gui.py
======
Interfaz gráfica (tkinter + matplotlib) para el WOA con Jerarquías Estocásticas.

Uso:  python gui.py

Permite configurar el problema (resorte / viga soldada), Pf, población,
iteraciones, parámetro b de la espiral y semilla; ejecutar una corrida o
comparar los tres Pf, y ver convergencia, proporción de factibles y el detalle
de la mejor solución. Incluye una pestaña para consultar resultados/resultados.csv.
"""

import csv
import os
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

import woa_jerarquias
from problemas import PROBLEMAS
from woa_jerarquias import ejecutar_woa_jerarquias

CARPETA_BASE = os.path.dirname(os.path.abspath(__file__))
CARPETA_RESULTADOS = os.path.join(CARPETA_BASE, "resultados")
VALORES_PF = [0.2, 0.45, 0.8]
COLORES_PF = {0.2: "tab:blue", 0.45: "tab:green", 0.8: "tab:orange"}
NOMBRES_PROBLEMAS = {"Resorte de compresión": "resorte", "Viga soldada (WBD)": "viga"}

# Valores por defecto del proyecto
DEFECTO_PF = 0.45
DEFECTO_BALLENAS = 30
DEFECTO_ITERACIONES = 500
DEFECTO_B = 1.0
DEFECTO_SEMILLA = 2024


# ---------------------------------------------------------------------------
# Lógica de cálculo (independiente de la ventana)
# ---------------------------------------------------------------------------

def ejecutar_una_corrida(clave_problema: str, pf: float, semilla: int,
                         ballenas: int, iteraciones: int, constante_b: float = DEFECTO_B):
    """Ejecuta UNA corrida del WOA y devuelve un ResultadoCorrida."""
    problema = PROBLEMAS[clave_problema]
    return ejecutar_woa_jerarquias(problema, pf, semilla, numero_ballenas=ballenas,
                                   numero_iteraciones=iteraciones,
                                   constante_espiral_b=float(constante_b))


def detalle_solucion(clave_problema: str, resultado):
    """Calcula g_i(x), cumplimiento por restricción y phi(x) de la mejor solución.

    Devuelve un diccionario con 'variables' (nombre, valor), 'f', 'g' (lista de
    (indice, valor, cumple)), 'phi' y 'factible'.
    """
    problema = PROBLEMAS[clave_problema]
    x = np.asarray(resultado.mejor_solucion, dtype=float)
    g = np.asarray(problema.funcion_restricciones(x), dtype=float)
    return {
        "variables": list(zip(problema.nombres_variables, x)),
        "f": float(resultado.mejor_valor_objetivo),
        "g": [(i + 1, float(v), bool(v <= 0.0)) for i, v in enumerate(g)],
        "phi": float(resultado.mejor_violacion),
        "factible": bool(resultado.es_factible),
    }


def leer_csv_resultados(ruta: str):
    """Lee un CSV y devuelve (encabezados, filas). Lanza OSError si no se puede abrir."""
    with open(ruta, newline="", encoding="utf-8") as archivo:
        lector = csv.reader(archivo)
        encabezados = next(lector, [])
        filas = list(lector)
    return encabezados, filas


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------

class PanelGrafica(ttk.Frame):
    """Marco con una figura de matplotlib, su lienzo y su barra de herramientas."""

    def __init__(self, padre):
        """Crea la figura y la incrusta en el marco."""
        super().__init__(padre)
        self.figura = Figure(figsize=(7, 4.5), dpi=100)
        self.lienzo = FigureCanvasTkAgg(self.figura, master=self)
        barra = NavigationToolbar2Tk(self.lienzo, self, pack_toolbar=False)
        barra.update()
        barra.pack(side="bottom", fill="x")
        self.lienzo.get_tk_widget().pack(side="top", fill="both", expand=True)

    def redibujar(self):
        """Refresca el lienzo tras modificar la figura."""
        self.figura.tight_layout()
        self.lienzo.draw_idle()


class AplicacionWOA(ttk.Frame):
    """Ventana principal: configuración, ejecución en hilo y pestañas de resultados."""

    def __init__(self, raiz):
        """Construye todos los widgets de la aplicación."""
        super().__init__(raiz, padding=6)
        self.raiz = raiz
        self.pack(fill="both", expand=True)
        self.resultados = []        # lista de ResultadoCorrida de la última ejecución
        self.clave_problema = "resorte"
        self.ocupado = False
        self._construir_configuracion()
        self._construir_pestanas()
        self.estado = tk.StringVar(value="Listo.")
        ttk.Label(self, textvariable=self.estado, relief="sunken", anchor="w").pack(fill="x", pady=(4, 0))

    # ----- construcción -----
    def _construir_configuracion(self):
        """Crea el panel de configuración, botones y barra de progreso."""
        marco = ttk.LabelFrame(self, text="Configuración", padding=6)
        marco.pack(fill="x")
        self.var_problema = tk.StringVar(value="Resorte de compresión")
        self.var_pf = tk.StringVar(value=str(DEFECTO_PF))
        self.var_ballenas = tk.StringVar(value=str(DEFECTO_BALLENAS))
        self.var_iter = tk.StringVar(value=str(DEFECTO_ITERACIONES))
        self.var_b = tk.StringVar(value=str(DEFECTO_B))
        self.var_semilla = tk.StringVar(value=str(DEFECTO_SEMILLA))
        self.var_log = tk.BooleanVar(value=False)

        campos = [
            ("Problema", ttk.Combobox(marco, textvariable=self.var_problema, state="readonly",
                                      values=list(NOMBRES_PROBLEMAS), width=22)),
            ("Pf", ttk.Combobox(marco, textvariable=self.var_pf, values=[str(p) for p in VALORES_PF], width=6)),
            ("Población", ttk.Spinbox(marco, textvariable=self.var_ballenas, from_=4, to=1000, width=7)),
            ("Iteraciones", ttk.Spinbox(marco, textvariable=self.var_iter, from_=1, to=100000, width=7)),
            ("b (espiral)", ttk.Entry(marco, textvariable=self.var_b, width=7)),
            ("Semilla", ttk.Entry(marco, textvariable=self.var_semilla, width=9)),
        ]
        self.widgets_config = []
        for columna, (texto, widget) in enumerate(campos):
            ttk.Label(marco, text=texto).grid(row=0, column=columna, padx=4, sticky="w")
            widget.grid(row=1, column=columna, padx=4, sticky="w")
            self.widgets_config.append(widget)
        self.chk_log = ttk.Checkbutton(marco, text="Escala log", variable=self.var_log, command=self._redibujar)
        self.chk_log.grid(row=1, column=len(campos), padx=8)
        self.btn_ejecutar = ttk.Button(marco, text="Ejecutar", command=self.ejecutar)
        self.btn_ejecutar.grid(row=1, column=len(campos) + 1, padx=4)
        self.btn_comparar = ttk.Button(marco, text="Comparar Pf", command=self.comparar)
        self.btn_comparar.grid(row=1, column=len(campos) + 2, padx=4)
        self.progreso = ttk.Progressbar(marco, mode="indeterminate", length=120)
        self.progreso.grid(row=1, column=len(campos) + 3, padx=8)

    def _construir_pestanas(self):
        """Crea el Notebook con las cuatro pestañas."""
        self.cuaderno = ttk.Notebook(self)
        self.cuaderno.pack(fill="both", expand=True, pady=(6, 0))
        self.panel_conv = PanelGrafica(self.cuaderno)
        self.panel_prop = PanelGrafica(self.cuaderno)
        self.cuaderno.add(self.panel_conv, text="Convergencia")
        self.cuaderno.add(self.panel_prop, text="Factibles vs infactibles")

        marco_res = ttk.Frame(self.cuaderno)
        self.texto = tk.Text(marco_res, font=("Consolas", 11), wrap="none", state="disabled")
        barra = ttk.Scrollbar(marco_res, command=self.texto.yview)
        self.texto.configure(yscrollcommand=barra.set)
        barra.pack(side="right", fill="y")
        self.texto.pack(fill="both", expand=True)
        self.texto.tag_configure("ok", foreground="#1a7f37")
        self.texto.tag_configure("mal", foreground="#c62828")
        self.texto.tag_configure("titulo", font=("Consolas", 11, "bold"))
        self.cuaderno.add(marco_res, text="Resultados")

        marco_exp = ttk.Frame(self.cuaderno)
        superior = ttk.Frame(marco_exp)
        superior.pack(fill="x", pady=4)
        ttk.Button(superior, text="Cargar resultados.csv", command=self.cargar_csv).pack(side="left", padx=4)
        ttk.Button(superior, text="Abrir gráficas PNG", command=self.abrir_graficas).pack(side="left", padx=4)
        self.etq_csv = ttk.Label(superior, text="")
        self.etq_csv.pack(side="left", padx=8)
        self.arbol = ttk.Treeview(marco_exp, show="headings")
        sy = ttk.Scrollbar(marco_exp, orient="vertical", command=self.arbol.yview)
        sx = ttk.Scrollbar(marco_exp, orient="horizontal", command=self.arbol.xview)
        self.arbol.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        sy.pack(side="right", fill="y")
        sx.pack(side="bottom", fill="x")
        self.arbol.pack(fill="both", expand=True)
        self.cuaderno.add(marco_exp, text="Experimento completo")
        if os.path.exists(os.path.join(CARPETA_RESULTADOS, "resultados.csv")):
            self.cargar_csv(silencioso=True)

    # ----- ejecución -----
    def _leer_parametros(self):
        """Lee y valida los campos. Devuelve un dict o lanza ValueError con mensaje claro."""
        try:
            pf = float(self.var_pf.get().replace(",", "."))
            ballenas = int(self.var_ballenas.get())
            iteraciones = int(self.var_iter.get())
            constante_b = float(self.var_b.get().replace(",", "."))
            semilla = int(self.var_semilla.get())
        except ValueError:
            raise ValueError("Revise los campos: Pf y b deben ser numéricos; población, "
                             "iteraciones y semilla, enteros.")
        if not 0.0 <= pf <= 1.0:
            raise ValueError("Pf debe estar en [0, 1].")
        if ballenas < 2 or iteraciones < 1:
            raise ValueError("Población >= 2 e iteraciones >= 1.")
        if semilla < 0:
            raise ValueError("La semilla debe ser un entero no negativo.")
        return dict(clave=NOMBRES_PROBLEMAS[self.var_problema.get()], pf=pf, ballenas=ballenas,
                    iteraciones=iteraciones, b=constante_b, semilla=semilla)

    def _fijar_ocupado(self, ocupado: bool):
        """Habilita o deshabilita los controles y la barra de progreso."""
        self.ocupado = ocupado
        estado = "disabled" if ocupado else "normal"
        self.btn_ejecutar.configure(state=estado)
        self.btn_comparar.configure(state=estado)
        for w in self.widgets_config:
            w.configure(state="disabled" if ocupado else ("readonly" if w is self.widgets_config[0] else "normal"))
        if ocupado:
            self.progreso.start(12)
        else:
            self.progreso.stop()

    def ejecutar(self):
        """Lanza una única corrida en un hilo."""
        self._lanzar([None])

    def comparar(self):
        """Lanza tres corridas (Pf = 0.2, 0.45, 0.8) con la misma semilla."""
        self._lanzar(VALORES_PF)

    def _lanzar(self, lista_pf):
        """Valida parámetros y arranca el hilo de cálculo."""
        if self.ocupado:
            return
        try:
            p = self._leer_parametros()
        except ValueError as e:
            messagebox.showerror("Parámetros inválidos", str(e))
            return
        lista = [p["pf"] if pf is None else pf for pf in lista_pf]
        self._fijar_ocupado(True)
        self.estado.set(f"Ejecutando {len(lista)} corrida(s)...")
        threading.Thread(target=self._trabajo, args=(p, lista), daemon=True).start()

    def _trabajo(self, p, lista_pf):
        """Cuerpo del hilo: ejecuta las corridas y avisa al hilo principal."""
        try:
            salida = []
            for k, pf in enumerate(lista_pf, 1):
                self.raiz.after(0, self.estado.set, f"Corrida {k}/{len(lista_pf)} (Pf = {pf})...")
                salida.append(ejecutar_una_corrida(p["clave"], pf, p["semilla"], p["ballenas"],
                                                   p["iteraciones"], p["b"]))
            self.raiz.after(0, self._terminar, p, salida, None)
        except Exception as e:  # se muestra en el hilo principal
            self.raiz.after(0, self._terminar, p, [], e)

    def _terminar(self, p, resultados, error):
        """Hilo principal: restaura controles y muestra resultados o el error."""
        self._fijar_ocupado(False)
        if error is not None:
            self.estado.set("Error en la ejecución.")
            messagebox.showerror("Error", f"Falló la ejecución:\n{error}")
            return
        self.resultados = resultados
        self.clave_problema = p["clave"]
        t = sum(r.tiempo_segundos for r in resultados)
        self.estado.set(f"Terminado: {len(resultados)} corrida(s) en {t:.2f} s.")
        self._redibujar()
        self._mostrar_resultados()

    # ----- gráficas y texto -----
    def _redibujar(self):
        """Dibuja convergencia y proporción de factibles con los resultados actuales."""
        if not self.resultados:
            return
        problema = PROBLEMAS[self.clave_problema]
        fig = self.panel_conv.figura
        fig.clear()
        ax = fig.add_subplot(111)
        for r in self.resultados:
            y = np.asarray(r.historial_mejor_generacion_objetivo
                           if r.historial_mejor_generacion_objetivo is not None
                           else r.historial_mejor_objetivo, dtype=float)
            fac = np.asarray(r.historial_mejor_generacion_es_factible
                             if r.historial_mejor_generacion_es_factible is not None
                             else r.historial_mejor_es_factible, dtype=bool)
            gens = np.arange(len(y))
            color = COLORES_PF.get(r.probabilidad_pf, "tab:purple")
            ax.plot(gens, y, color=color, lw=1.5, label=f"Pf = {r.probabilidad_pf}")
            if np.any(~fac):
                ax.plot(gens[~fac], y[~fac], "x", color="red", ms=5, label="Mejor no factible"
                        if r is self.resultados[0] else None)
        ax.axhline(problema.valor_optimo_referencia, color="gray", ls="--", lw=1,
                   label=f"Óptimo ref. = {problema.valor_optimo_referencia}")
        if self.var_log.get():
            ax.set_yscale("log")
        ax.set_xlabel("Generación")
        ax.set_ylabel("f(x) del mejor individuo")
        ax.set_title(f"Convergencia - {problema.nombre}")
        ax.grid(alpha=0.3)
        ax.legend()
        self.panel_conv.redibujar()

        fig = self.panel_prop.figura
        fig.clear()
        n = len(self.resultados)
        for i, r in enumerate(self.resultados):
            ax = fig.add_subplot(1, n, i + 1)
            pf_ = np.asarray(r.historial_proporcion_factible, dtype=float) * 100.0
            g = np.arange(len(pf_))
            ax.stackplot(g, pf_, 100.0 - pf_, colors=["tab:green", "tab:red"],
                         labels=["Factibles", "No factibles"], alpha=0.8)
            ax.set_ylim(0, 100)
            ax.set_xlim(0, len(pf_) - 1)
            ax.set_xlabel("Generación")
            ax.set_ylabel("% de la población")
            ax.set_title(f"Pf = {r.probabilidad_pf}")
            if i == 0:
                ax.legend(loc="lower right")
        self.panel_prop.redibujar()

    def _escribir(self, texto, etiqueta=None):
        """Añade texto al cuadro de resultados."""
        self.texto.insert("end", texto, etiqueta)

    def _mostrar_resultados(self):
        """Rellena la pestaña Resultados con el detalle de cada corrida."""
        problema = PROBLEMAS[self.clave_problema]
        self.texto.configure(state="normal")
        self.texto.delete("1.0", "end")
        for r in self.resultados:
            d = detalle_solucion(self.clave_problema, r)
            self._escribir(f"{problema.nombre}  |  Pf = {r.probabilidad_pf}  |  semilla = {r.semilla}  |  "
                           f"población = {r.tamano_poblacion}  |  {r.tiempo_segundos:.2f} s\n", "titulo")
            self._escribir("Mejor vector x:\n")
            for nombre, valor in d["variables"]:
                self._escribir(f"  {nombre:<10} = {valor:.8f}\n")
            self._escribir(f"f(x)   = {d['f']:.8f}   (referencia {problema.valor_optimo_referencia})\n")
            self._escribir("Restricciones (g_i <= 0):\n")
            for i, v, cumple in d["g"]:
                self._escribir(f"  g{i} = {v: .6e}  ", None)
                self._escribir("CUMPLE\n" if cumple else "VIOLA\n", "ok" if cumple else "mal")
            self._escribir(f"phi(x) = {d['phi']:.6e}\n")
            self._escribir("Factible: ")
            self._escribir("SÍ\n" if d["factible"] else "NO\n", "ok" if d["factible"] else "mal")
            self._escribir(f"Factibles en la última generación: {r.factibles_ultima_generacion}/"
                           f"{r.tamano_poblacion}\n\n")
        self.texto.configure(state="disabled")

    # ----- experimento completo -----
    def cargar_csv(self, silencioso=False):
        """Carga resultados/resultados.csv en el Treeview."""
        ruta = os.path.join(CARPETA_RESULTADOS, "resultados.csv")
        if not os.path.exists(ruta):
            if not silencioso:
                messagebox.showwarning("Sin resultados", f"No existe {ruta}.\nEjecute antes: python main.py")
            return
        try:
            encabezados, filas = leer_csv_resultados(ruta)
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo leer el CSV:\n{e}")
            return
        self.arbol.delete(*self.arbol.get_children())
        self.arbol["columns"] = encabezados
        for c in encabezados:
            self.arbol.heading(c, text=c)
            self.arbol.column(c, width=110, anchor="center")
        for fila in filas:
            self.arbol.insert("", "end", values=fila)
        self.etq_csv.configure(text=f"{len(filas)} filas de {ruta}")

    def abrir_graficas(self):
        """Abre los PNG de resultados/ en el visor del sistema (uno por uno)."""
        if not os.path.isdir(CARPETA_RESULTADOS):
            messagebox.showwarning("Sin resultados", "No existe la carpeta resultados/.")
            return
        pngs = sorted(f for f in os.listdir(CARPETA_RESULTADOS) if f.lower().endswith(".png"))
        if not pngs:
            messagebox.showwarning("Sin gráficas", "No hay archivos PNG en resultados/.")
            return
        try:
            for f in pngs:
                ruta = os.path.join(CARPETA_RESULTADOS, f)
                if sys.platform.startswith("win"):
                    os.startfile(ruta)
                else:
                    import subprocess
                    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", ruta])
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo abrir la imagen:\n{e}")


def principal():
    """Crea la ventana principal y arranca el bucle de eventos."""
    raiz = tk.Tk()
    raiz.title("WOA con Jerarquías Estocásticas - Reto 2")
    raiz.geometry("1100x720")
    raiz.minsize(800, 520)
    AplicacionWOA(raiz)

    def cerrar():
        """Cierra la ventana liberando matplotlib."""
        raiz.quit()
        raiz.destroy()
    raiz.protocol("WM_DELETE_WINDOW", cerrar)
    raiz.mainloop()


if __name__ == "__main__":
    principal()
