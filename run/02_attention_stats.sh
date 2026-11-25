#!/usr/bin/env bash
# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
# Calibration attention statistics with five and ten devices (one GPU each, about an hour each on a V100) and the
# identification attack of Table I. Output: $RUNS/attention_stats_n5.npz, $RUNS/attention_stats_n10.npz.
source "$(dirname "$0")/common.sh"
i=0
pids=()
for N in 5 10; do
  [ -s "$RUNS/attention_stats_n$N.npz" ] && continue
  $PY scripts/collect_attention_stats.py --N "$N" --gpu $((i % NGPU)) --out "$RUNS/attention_stats_n$N.npz" \
    > "$RUNS/logs/attention_stats_n$N.log" 2>&1 &
  pids+=($!)
  i=$((i + 1))
  if [ ${#pids[@]} -eq "$NGPU" ]; then wait "${pids[@]}"; pids=(); fi
done
if [ ${#pids[@]} -gt 0 ]; then wait "${pids[@]}"; fi
$PY scripts/identification_attack.py "$RUNS/attention_stats_n5.npz" "$RUNS/attention_stats_n10.npz"
