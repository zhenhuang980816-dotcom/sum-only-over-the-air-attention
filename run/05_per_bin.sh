#!/usr/bin/env bash
# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
# Table II, per-bin column, and Section VI-C: per-bin detection of the scale exchange against the reading without bin
# errors, N = 2 to 50.
source "$(dirname "$0")/common.sh"
experiment cn2 2
experiment cn5 3
experiment cn10 2
experiment cn20 3
experiment cn50 3
