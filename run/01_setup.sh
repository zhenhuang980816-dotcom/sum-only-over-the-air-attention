#!/usr/bin/env bash
# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
# Downloads the three dev sets from the Hugging Face Hub, checks their SHA-256, converts them into $DATA
# (scripts/prepare_data.py), and downloads Qwen2.5-7B-Instruct and Qwen2.5-3B-Instruct into $WEIGHTS.
source "$(dirname "$0")/common.sh"
RAW="$DATA/raw"
mkdir -p "$RAW"
HF=https://huggingface.co/datasets
while read -r name url sha; do
  [ -s "$RAW/$name" ] || curl -L --fail -o "$RAW/$name" "$url"
  echo "$sha  $RAW/$name" | sha256sum -c -
done <<LIST
hotpot_distractor_validation.parquet $HF/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6
2wiki_validation.parquet $HF/framolfese/2WikiMultihopQA/resolve/main/data/validation-00000-of-00001.parquet 408e2dbb28edc6c8b9ca3ba0c94d4fc7bf17ffb923766593a3a7f546ab4cba59
musique_ans_v1.0_dev.jsonl $HF/bdsaglam/musique/resolve/main/musique_ans_v1.0_dev.jsonl 15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b
LIST
$PY scripts/prepare_data.py "$RAW" "$DATA"
( cd "$DATA" && sha256sum -c - ) <<SUMS
c9d60df13a26aeb87a700c2ccadfd01d6475f891cd324fb89fa2020de943266f  hotpotqa_dev.jsonl
9d7bb02b62cec8bc216adcd8d006eea6f0d39ab52a82bd0c4380bc0dcd1db6cc  2wiki_dev.jsonl
aa0241c97af326b6ee3acf4f48d281a1184ad662dea3f90567f38f324f5bbc42  musique_dev.jsonl
SUMS
for m in Qwen2.5-7B-Instruct Qwen2.5-3B-Instruct; do
  [ -s "$WEIGHTS/$m/config.json" ] || $PY -c "from huggingface_hub import snapshot_download as s; \
s('Qwen/$m', local_dir='$WEIGHTS/$m', allow_patterns=['*.json', '*.safetensors', '*.txt'])"
done
