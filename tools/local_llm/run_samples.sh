#!/usr/bin/env bash
# Run `lablink adjudicate` on local models over dev items, one model at a time.
#
#   conda run --no-capture-output -n lablink bash tools/local_llm/run_samples.sh [MODEL ...]
#   SAMPLE=100 conda run --no-capture-output -n lablink bash tools/local_llm/run_samples.sh
#   SAMPLE=all conda run --no-capture-output -n lablink bash tools/local_llm/run_samples.sh
#   SAMPLE=all RUN_SUFFIX=_nocheckpoints conda run ... bash tools/local_llm/run_samples.sh gemma4:12b
#
# Needs an Ollama server on $OLLAMA_URL with each model already pulled. With
# the default SAMPLE=25 the items are the same 25 dev items as
# results/metrics_adjudicate_sample25.json (seed 6854 over the dev part of
# tools/evaluation/split.json); another SAMPLE is another draw with the same
# seed, and SAMPLE=all is every dev item (run adjudicate_local_<model>_dev).
# Dev items only: the test part is never read. Every run keeps its own answer
# file, so a full run asks the sample's items again instead of reusing their
# answers, and a stopped run picks up where it was when started again. Each
# model is unloaded after its run so the next one has the memory to itself.
# RUN_SUFFIX is added to the run name, for a run under another server setting
# (the script cannot see the server's settings): the run then has its own
# answer file and asks every item again. _nocheckpoints is the name used for
# LLAMA_ARG_CACHE_PROMPT=0 and LLAMA_ARG_CTX_CHECKPOINTS=0 in ollama.service,
# where a reply no longer depends on the requests before it (repeat_probe.py).
#
# Memory: Ollama's runner (llama-server) keeps finished prompts in a RAM cache
# of up to 8 GiB by default, about 230 MiB per adjudication prompt, which
# filled a 10 GiB VM within 25 items. Start the server with
# LLAMA_ARG_CACHE_RAM=0 (a systemd drop-in for ollama.service) to turn it off.
set -euo pipefail

OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11434}"
SAMPLE="${SAMPLE:-25}"
RUN_SUFFIX="${RUN_SUFFIX:-}"
MODELS=("$@")
if [ "${#MODELS[@]}" -eq 0 ]; then
  # the two kept after the 100-item sample of 2026-11-20 (medgemma:4b and qwen3:8b dropped)
  MODELS=(gemma4:12b qwen3.5:9b)
fi

for model in "${MODELS[@]}"; do
  slug=$(printf '%s' "$model" | tr ':./' '---')
  if [ "$SAMPLE" = all ]; then
    run="adjudicate_local_${slug}_dev${RUN_SUFFIX}"
    set --
  else
    run="adjudicate_local_${slug}_sample${SAMPLE}${RUN_SUFFIX}"
    set -- --sample "$SAMPLE"
  fi
  # a server that is restarting (it does after running out of memory) gets a minute
  for _ in $(seq 30); do
    curl -s -o /dev/null --max-time 2 "$OLLAMA_URL/api/version" && break
    sleep 2
  done
  echo "== $model  $(date +%H:%M:%S)"
  # one model failing (not pulled, out of memory) must not stop the others
  lablink adjudicate --backend local --base-url "$OLLAMA_URL" --model "$model" \
    --split tools/evaluation/split.json --part dev "$@" \
    --run "$run" || echo "== FAILED $model"
  curl -s -o /dev/null "$OLLAMA_URL/api/generate" \
    -d "{\"model\": \"$model\", \"keep_alive\": 0}" || true
done
echo "== done  $(date +%H:%M:%S)"
