# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
# Settings and helpers shared by the run scripts (sourced, not run).
#   WEIGHTS  directory with Qwen2.5-7B-Instruct and Qwen2.5-3B-Instruct (default weights/)
#   DATA     converted questions (default data/)
#   RUNS     outputs (default runs/)
#   NGPU     GPUs to use (default 1); the shards of a run go to the GPUs in waves
#   PYTHON   interpreter (default python)
# Every run uses the shard count of the runs behind the paper: the order of the records, which the bootstrap
# resamples by position, follows the shards. A shard that is run again skips the questions it already holds.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export WEIGHTS="${WEIGHTS:-$PWD/weights}" DATA="${DATA:-$PWD/data}" RUNS="${RUNS:-$PWD/runs}"
PY=${PYTHON:-python}
NGPU=${NGPU:-1}
mkdir -p "$RUNS/logs"

# shards SCRIPT_ARGS... -- NSHARDS: run the shards 0..NSHARDS-1 of one run, NGPU at a time
shards () {
  local args=() nsh i pids=() tag
  while [ "$1" != "--" ]; do args+=("$1"); shift; done
  nsh=$2
  tag=$(echo "${args[*]}" | sed 's/.*--config \([^ ]*\).*/\1/; s/.*--run \([^ ]*\).*/\1/')
  for i in $(seq 0 $((nsh - 1))); do
    $PY "${args[@]}" --shard "$i" --n-shards "$nsh" --gpu $((i % NGPU)) > "$RUNS/logs/${tag}_$i.log" 2>&1 &
    pids+=($!)
    if [ ${#pids[@]} -eq "$NGPU" ] || [ "$i" -eq $((nsh - 1)) ]; then
      for p in "${pids[@]}"; do wait "$p" || { echo "[fail] $tag (see $RUNS/logs/${tag}_*.log)" >&2; exit 1; }; done
      pids=()
    fi
  done
  echo "[done] $tag"
}

# experiment CONFIG NSHARDS: one configuration of scripts/run_experiment.py
experiment () {
  shards scripts/run_experiment.py --config "$1" -- "$2"
}

# supplementary RUN NSHARDS: one run of scripts/run_supplementary.py
supplementary () {
  shards scripts/run_supplementary.py run --run "$1" -- "$2"
}
