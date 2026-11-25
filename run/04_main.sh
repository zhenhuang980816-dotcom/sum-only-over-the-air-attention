#!/usr/bin/env bash
# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
# Table II, Fig. 3 and Fig. 4: N = 2 to 50 (training-free block encoding, T = S = 0.6).
#   v4t*  secure aggregation (b = 3 to 12 bits) with the exact sums of its own run
#   c4t*  AirAttn with Md = 1, 2, 4 and exact aggregation, channel draw 1; r1t*, r2t* draws 2 and 3
#   s50   secure aggregation with 3 to 8 bits at N = 50
source "$(dirname "$0")/common.sh"
for N in 2 5 10 20 50; do experiment "v4t$N" 7; done
for N in 2 5 10 20 50; do experiment "c4t$N" 3; done
for N in 2 5 10 20 50; do experiment "r1t$N" 3; done
for N in 2 5 10 20 50; do experiment "r2t$N" 2; done
experiment s50 3
