#!/bin/sh
# Compila el artículo: pdflatex -> bibtex -> pdflatex -> pdflatex
cd "$(dirname "$0")" || exit 1
pdflatex -interaction=nonstopmode main
bibtex main
pdflatex -interaction=nonstopmode main
pdflatex -interaction=nonstopmode main
