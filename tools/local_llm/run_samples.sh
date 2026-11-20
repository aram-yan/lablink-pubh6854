#!/usr/bin/env bash
# Run a dev sample of `lablink adjudicate` on local models, one at a time.
#
#   conda run --no-capture-output -n lablink bash tools/local_llm/run_samples.sh [MODEL ...]
#   SAMPLE=100 conda run --no-capture-output -n lablink bash tools/local_llm/run_samples.sh
#
# Needs an Ollama server on $OLLAMA_URL with each model already pulled. With
# the default SAMPLE=25 the items are the same 25 dev items as
# results/metrics_adjudicate_sample25.json (seed 6854 over the dev part of
# tools/evaluation/split.json); another SAMPLE is another draw with the same
# seed. Dev items only: the test part is never read. Each model is unloaded
# after its run so the next one has the memory to itself.
#
# Memory: Ollama's runner (llama-server) keeps finished prompts in a RAM cache
# of up to 8 GiB by default, about 230 MiB per adjudication prompt, which
# filled a 10 GiB VM within 25 items. Start the server with
# LLAMA_ARG_CACHE_RAM=0 (a systemd drop-in for ollama.service) to turn it off.
set -euo pipefail

OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11434}"
SAMPLE="${SAMPLE:-25}"
MODELS=("$@")
if [ "${#MODELS[@]}" -eq 0 ]; then
  MODELS=(medgemma:4b qwen3:8b qwen3.5:9b gemma4:12b)
fi

for model in "${MODELS[@]}"; do
  slug=$(printf '%s' "$model" | tr ':./' '---')
  # a server that is restarting (it does after running out of memory) gets a minute
  for _ in $(seq 30); do
    curl -s -o /dev/null --max-time 2 "$OLLAMA_URL/api/version" && break
    sleep 2
  done
  echo "== $model  $(date +%H:%M:%S)"
  # one model failing (not pulled, out of memory) must not stop the others
  lablink adjudicate --backend local --base-url "$OLLAMA_URL" --model "$model" \
    --split tools/evaluation/split.json --part dev --sample "$SAMPLE" \
    --run "adjudicate_local_${slug}_sample${SAMPLE}" || echo "== FAILED $model"
  curl -s -o /dev/null "$OLLAMA_URL/api/generate" \
    -d "{\"model\": \"$model\", \"keep_alive\": 0}" || true
done
echo "== done  $(date +%H:%M:%S)"
