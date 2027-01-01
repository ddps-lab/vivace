#!/bin/sh
set -eu
cd "$(dirname "$0")"
export SOURCE_DATE_EPOCH=1797724800 FORCE_SOURCE_DATE=1
stage=$(mktemp -d)
trap 'rm -f "$stage"/vivace.aux "$stage"/vivace.log "$stage"/vivace.out "$stage"/vivace.pdf && rmdir "$stage"' EXIT
for pass in 1 2
do
    pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape -output-directory="$stage" vivace.tex
done
if grep -E 'Overfull |Undefined control|LaTeX Warning|pdfTeX warning|Missing character' "$stage/vivace.log"; then
    printf '%s\n' 'Check unresolved references or formatting warnings.' >&2
    exit 1
fi
cp "$stage/vivace.pdf" vivace.pdf
