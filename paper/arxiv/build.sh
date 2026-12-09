#!/bin/bash
# Build the arXiv paper and the upload tarball.
#
#   paper/arxiv/build.sh          # final build: refuses if any \pending remains
#   DRAFT=1 paper/arxiv/build.sh  # draft PDF with the red [PENDING] markers
#
# Needs a LaTeX engine; tectonic is used if present (it fetches packages on
# demand), else latexmk. arXiv wants the .bbl alongside the source, so the
# tarball carries main.tex, refs.bib and main.bbl.
set -euo pipefail
cd "$(dirname "$0")"

n=$(grep '\\pending{' main.tex | grep -vc newcommand || true)
if [ "$n" -gt 0 ] && [ "${DRAFT:-0}" != 1 ]; then
    echo "refusing: $n \\pending markers remain in main.tex (DRAFT=1 to build anyway)"
    grep -n '\\pending{' main.tex | grep -v newcommand
    exit 1
fi

if command -v tectonic >/dev/null; then
    tectonic --keep-intermediates main.tex
elif command -v latexmk >/dev/null; then
    latexmk -pdf -interaction=nonstopmode main.tex
else
    echo "no LaTeX engine: install tectonic (brew install tectonic) or TeX Live"
    exit 1
fi

if [ "${DRAFT:-0}" != 1 ]; then
    rm -f arxiv_upload.tar.gz
    tar czf arxiv_upload.tar.gz main.tex refs.bib main.bbl
    echo "wrote main.pdf and arxiv_upload.tar.gz"
else
    echo "wrote main.pdf (DRAFT, contains [PENDING] markers)"
fi
