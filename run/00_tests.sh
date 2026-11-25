#!/usr/bin/env bash
# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
# Unit tests on the CPU (no model weights; tests/test_model.py builds a tiny random Qwen2 with transformers).
source "$(dirname "$0")/common.sh"
$PY -m unittest discover -s tests -v
