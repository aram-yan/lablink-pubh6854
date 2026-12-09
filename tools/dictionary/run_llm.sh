#!/usr/bin/env bash
# Ask the LLM again: the six runs of the final pipeline (three prompts, dev and test)
# against an Ollama server you run yourself, then score them like the saved runs.
#
# Needs the final lists and their catalog, which quote LOINC names, so first run
#   bash reproduce.sh --loinc /path/to/Loinc_<version>.zip
# and a server with the model pulled (gemma4:31b needs about 24 GB of GPU memory;
# on a CPU it runs, slowly). Then, from the repository root:
#   OLLAMA_URL=http://127.0.0.1:11434 bash tools/dictionary/run_llm.sh [MODEL]
# MODEL defaults to gemma4:31b, the model of the reported runs. SAMPLE=N asks only
# N random items per part (a smoke test). The runs go to a new folder,
# results/dictionary_apply/llm_rerun/, next to (not over) the saved ones, and the
# script ends with their ablation table, results/dictionary_apply/ablation_rerun/
# ablation_by_split.tsv, to set beside results/dictionary_apply/ablation/.
#
# The reported runs were made on GW's Pegasus cluster with the same command
# (tools/dictionary/pegasus/prompt_run.sbatch, which also starts the server in a
# container). An LLM run is not repeated exactly by another run, even at
# temperature 0 (docs/local_llm.md), so expect close, not identical, numbers.
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL="${1:-gemma4:31b}"
URL="${OLLAMA_URL:-http://127.0.0.1:11434}"
LISTS=results/dictionary_apply/llm_prompt
OUT=results/dictionary_apply/llm_rerun
for part in dev test; do
  for f in "$LISTS/catalog_final_$part.parquet"; do
    [ -f "$f" ] || { echo "missing $f: run  bash reproduce.sh --loinc ZIP  first" >&2; exit 2; }
  done
done
curl -fsS "$URL/api/tags" >/dev/null \
  || { echo "no Ollama server at $URL (set OLLAMA_URL)" >&2; exit 2; }

mkdir -p "$OUT/runs" "$OUT/runs_test"
cp "$LISTS"/candidates_final_dict_crossfit_dev.parquet "$LISTS"/candidates_final_dict_test.parquet "$OUT/"
slug=$(printf '%s' "$MODEL" | tr ':./' '---')
sample=()
[ -n "${SAMPLE:-}" ] && sample=(--sample "$SAMPLE")

for part in dev test; do
  if [ "$part" = dev ]; then lists=candidates_final_dict_crossfit_dev.parquet; dir="$OUT/runs"
  else lists=candidates_final_dict_test.parquet; dir="$OUT/runs_test"; fi
  # the three prompts of the reported runs: plain with and without the lists' notes,
  # and the prompt that explains the retrieval steps
  for variant in "plain --notes" "plain --no-notes" "pipeline"; do
    set -- $variant
    prompt="$1"; shift
    tag="${1:+_${1#--}}"
    run="adjudicate_local_${slug}_${part}_final_${prompt}${tag}"
    echo "== $run"
    lablink adjudicate --backend local --base-url "$URL" --model "$MODEL" \
        --prompt "$prompt" "$@" --catalog "$LISTS/catalog_final_$part.parquet" \
        --candidates "$LISTS/$lists" --split tools/evaluation/split.json --part "$part" \
        --out-dir "$dir" --run "$run" ${sample[@]+"${sample[@]}"}
  done
done

if [ -n "${SAMPLE:-}" ]; then
  echo "SAMPLE=$SAMPLE: smoke test done, runs in $OUT (scoring needs every item of each part)"
  exit 0
fi
# the keep-first runs and the dev/test table, exactly as for the saved runs
python tools/dictionary/ablation_runs.py --lists "$OUT" --out results/dictionary_apply/ablation_rerun
lablink ablation-by-split --results-dir results/dictionary_apply/ablation_rerun
