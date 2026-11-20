#!/usr/bin/env bash
# Run the 25-item dev sample of `lablink adjudicate` on local models, one at a time.
#
#   conda run --no-capture-output -n lablink bash tools/local_llm/run_samples.sh [MODEL ...]
#
# Needs an Ollama server on $OLLAMA_URL with each model already pulled. The
# sample is the same 25 dev items as results/metrics_adjudicate_sample25.json
# (seed 6854 over the dev part of tools/evaluation/split.json). Dev items
# only: the test part is never read. Each model is unloaded after its run so
# the next one has the memory to itself.
set -euo pipefail

OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11434}"
MODELS=("$@")
if [ "${#MODELS[@]}" -eq 0 ]; then
  MODELS=(medgemma:4b qwen3:8b qwen3.5:9b gemma4:12b)
fi

for model in "${MODELS[@]}"; do
  slug=$(printf '%s' "$model" | tr ':./' '---')
  echo "== $model  $(date +%H:%M:%S)"
  # one model failing (not pulled, out of memory) must not stop the others
  lablink adjudicate --backend local --base-url "$OLLAMA_URL" --model "$model" \
    --split tools/evaluation/split.json --part dev --sample 25 \
    --run "adjudicate_local_${slug}_sample25" || echo "== FAILED $model"
  curl -s -o /dev/null "$OLLAMA_URL/api/generate" \
    -d "{\"model\": \"$model\", \"keep_alive\": 0}" || true
done
echo "== done  $(date +%H:%M:%S)"
