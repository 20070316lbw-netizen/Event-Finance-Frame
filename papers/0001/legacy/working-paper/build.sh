#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
xelatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
cp main.pdf Event-Finance-Frame-Working-Paper.pdf
echo "Built Event-Finance-Frame-Working-Paper.pdf"
