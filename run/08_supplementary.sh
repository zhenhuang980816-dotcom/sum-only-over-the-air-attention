#!/usr/bin/env bash
# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
# Table IV, last row (one channel per coherence patch), Table III, answer fusion, and Section VI-C, Qwen2.5-3B with
# T = S selected on the calibration questions.
source "$(dirname "$0")/common.sh"
supplementary e1t5 2
supplementary e5c_5 2
supplementary q3cal 2
$PY scripts/run_supplementary.py select
supplementary q3t5 2
supplementary q3t20 3
