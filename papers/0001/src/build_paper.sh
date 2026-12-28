#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../paper"
out=../.build/paper
mkdir -p "$out"
compile() {
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$out" main.tex > "$out/console.log" || {
    tail -30 "$out/console.log"
    exit 1
  }
}
compile
(cd "$out" && BIBINPUTS="../../paper:${BIBINPUTS:-}" bibtex main)
compile
compile
if grep -q "Rerun to get" "$out/main.log"; then compile; fi
if grep -Ei 'undefined (references|citations)|multiply defined|Warning: (Citation|Reference)|^!' "$out/main.log"; then exit 1; fi
cp "$out/main.pdf" Terminal_Coverage_Is_Not_Path_Safety.pdf
grep 'Output written' "$out/main.log"
