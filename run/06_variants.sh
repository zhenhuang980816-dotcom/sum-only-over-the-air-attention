#!/usr/bin/env bash
# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
# N = 5: Table III (scale acquisition), Table IV (channel estimation, phase, transmission variants), Fig. 5.
#   x5    1R, Bound, PM, Local (and the variants of the earlier protocol, replaced by c5)
#   x5b   1R and Local referenced at the relevance level l0 / S
#   xq0   closed book from the question only
#   c5    AirAttn variants and SNR sweep, draw 1; r1s5, r2s5 the SNR sweep, draws 2 and 3
#   xg    base of the denominator-gain run (replaced by cg); cg the gain sweep, 100 questions per dataset
source "$(dirname "$0")/common.sh"
experiment x5 3
experiment x5b 3
experiment xq0 3
experiment c5 3
experiment r1s5 3
experiment r2s5 2
experiment xg 1
experiment cg 3
