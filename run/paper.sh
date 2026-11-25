#!/usr/bin/env bash
# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
# Every number, the rows of Tables I to V and Figs. 3 to 5 from paper_results/ (CPU, a few minutes);
# RESULTS=runs bash run/paper.sh reads the runs of steps 02 to 08 instead.
source "$(dirname "$0")/common.sh"
mkdir -p paper_tools/out
$PY paper_tools/paper_numbers.py --json paper_tools/out/numbers.json --tables paper_tools/out/tables.tex \
  | tee paper_tools/out/numbers.txt
$PY paper_tools/figures.py
