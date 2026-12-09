#!/bin/bash
# How the reported LLM runs were made. It needs the authors' Pegasus setup (the
# container helper common.sh is not in this repository); anywhere else use
# tools/dictionary/run_llm.sh, which makes the same `lablink adjudicate` calls
# against an Ollama server you start yourself.
#
# One LLM-stage run on the improved lists (tools/dictionary/llm_prompt_inputs.py) on
# Pegasus GPUs, with the usual prompt or the one that explains the retrieval steps.
# PART (environment; dev by default, or test) picks the items and their lists:
# candidates_final_dict_crossfit_dev.parquet or candidates_final_dict_test.parquet, with
# catalog_final_<PART>.parquet, in ~/lablink-llm/inputs/near. The model server runs in the Apptainer container of the
# Sonnet-parity runs (common.sh in ~/lablink-llm/code: --contain --cleanenv, only
# the models folder bound in), on a loopback port of the node; the client next to
# it. Results in ~/lablink-llm/results-near. V100s first (Aram, 2026-11-23); one
# GPU job at a time, chained with --dependency=afterany.
#
#   cd ~/lablink-llm/logs && sbatch -p gpu --gres=gpu:v100:2 -t 4:00:00 \
#       ~/lablink-llm/code-near/tools/dictionary/pegasus/prompt_run.sbatch plain gemma4:31b
#
# Further arguments are passed on and named in the run: --notes or --no-notes (show
# the lists' notes: scores, the search query, label cues, specimen) and
# --keep-first-from X (keep the first code without asking the model where its score
# reaches X).
# CODE (environment, with sbatch --export=ALL,CODE=...) picks another copy of the code
# than ~/lablink-llm/code-near, so a new push never changes the code of a running job.
#
#SBATCH -J lablink-run
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -o lablink-run-%j.out
set -euo pipefail
source "$HOME/lablink-llm/code/tools/personal/pegasus/common.sh"   # W, start_server, stop_server
usage="usage: prompt_run.sbatch plain|pipeline MODEL [--notes|--no-notes] [--keep-first-from X]"
[ "$#" -ge 2 ] || { echo "$usage" >&2; exit 2; }
prompt="$1"; model="$2"; shift 2
tag=""; extra=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --notes) tag+="_notes"; extra+=("$1") ;;
    --no-notes) tag+="_nonotes"; extra+=("$1") ;;
    --keep-first-from)
      [ "$#" -ge 2 ] || { echo "$usage" >&2; exit 2; }
      tag+="_keep$2"; extra+=("$1" "$2"); shift ;;
    *) echo "$usage" >&2; exit 2 ;;
  esac
  shift
done
PART="${PART:-dev}"
case "$PART" in
  dev) lists=candidates_final_dict_crossfit_dev.parquet ;;
  test) lists=candidates_final_dict_test.parquet ;;
  *) echo "PART: dev or test" >&2; exit 2 ;;
esac
CODE="${CODE:-$W/code-near}"; IN="$W/inputs/near"; OUT="$W/results-near"
echo "== code $CODE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

start_server --nv
echo "== server $OLLAMA_URL  $(date '+%F %T')"
gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | awk '{print $2}' | cut -d- -f1)
where="pegasus-${gpu,,}x${gpus}"
slug=$(printf '%s' "$model" | tr ':./' '---')
run="adjudicate_local_${slug}_${PART}_final_${prompt}${tag}_${where}"
mkdir -p "$OUT"
export PYTHONPATH="$CODE/src"
status=0
"$W/env/bin/python" -m lablink.cli adjudicate --backend local --base-url "$OLLAMA_URL" \
  --model "$model" --prompt "$prompt" --data-dir "$W/inputs/data" \
  --catalog "$IN/catalog_final_${PART}.parquet" --candidates "$IN/$lists" \
  --split "$CODE/tools/evaluation/split.json" --part "$PART" --out-dir "$OUT" --run "$run" \
  ${extra[@]+"${extra[@]}"} || status=$?
if [ "$status" -eq 0 ]; then
  "$W/env/bin/python" - "$OUT/metrics_${run}.json" "$where" <<'PY'
import json, sys
path, where = sys.argv[1], sys.argv[2]
metrics = json.load(open(path))
metrics["where"] = where
json.dump(metrics, open(path, "w"), indent=2)
PY
fi
# where the layers went: GPU or CPU, from the server's own log
grep -E "offloaded|layers to GPU|library=|total memory|inference compute" \
  "$W/logs/ollama-serve-$SLURM_JOB_ID.log" | head -20 || true
stop_server
echo "== done ($status)  $(date '+%F %T')"
exit "$status"
