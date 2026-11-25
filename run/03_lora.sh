#!/usr/bin/env bash
# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
# LoRA fine-tuning of the block encoding (Section VI-F), one process per GPU; the paper used NGPU=3 (the number of
# processes sets the split of the training questions). Output: $RUNS/lora_r16/lora.pt.
source "$(dirname "$0")/common.sh"
[ -s "$RUNS/lora_r16/lora.pt" ] && { echo "[skip] $RUNS/lora_r16"; exit 0; }
$PY -m torch.distributed.run --standalone --nproc_per_node "$NGPU" scripts/finetune_lora.py --out "$RUNS/lora_r16" \
  --max-tokens 4096 > "$RUNS/logs/lora_r16.log" 2>&1
