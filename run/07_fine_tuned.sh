#!/usr/bin/env bash
# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
# Table V: block encoding fine-tuned with LoRA (run/03_lora.sh first), T = S = 1.
#   xl*   secure aggregation with the exact sums of its own run (AirAttn and exact replaced by cl*)
#   cl*   AirAttn and exact aggregation; xq1 the closed book of the fine-tuned model
source "$(dirname "$0")/common.sh"
for N in 2 5 10 20; do experiment "xl$N" 6; done
for N in 2 5 10 20; do experiment "cl$N" 3; done
experiment xq1 3
