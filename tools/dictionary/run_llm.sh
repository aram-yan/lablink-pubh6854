#!/usr/bin/env bash
# Ask the LLM again: the final pipeline's gemma4:31b runs (dev and test) against an
# Ollama server you run yourself, then score them and set them beside the saved runs.
#
# Easiest through  bash reproduce.sh --loinc ZIP --llm  (README, "Your LOINC and your
# GPU"). Run alone, it needs the final lists and their catalog, which quote LOINC
# names, so  bash reproduce.sh --loinc ZIP  first, and a server with the model pulled.
#   OLLAMA_URL=http://127.0.0.1:11434 bash tools/dictionary/run_llm.sh [MODEL]
#
# MODEL      Ollama tag, default gemma4:31b (the reported runs; about 24 GB of GPU
#            memory). Another model runs too, but its numbers answer another question.
# PROMPTS    all (default): the three prompts of the reported runs, plain with and
#            without the lists' notes and the one that explains the retrieval steps
#            (about 4.75 GPU-hours on two V100s); main: only the prompt of the main
#            result, plain without notes (about 1.5 hours).
# SAMPLE=N   ask only N random items per part: a smoke test of the setup.
#
# The runs go to results/dictionary_apply/llm_rerun/, next to (not over) the saved
# ones; their dev/test table to results/dictionary_apply/ablation_rerun/; and
# tools/reproduction/compare_llm.py prints them beside the saved runs. A call that
# fails is not saved, so running the same command again asks only for the rest.
# The reported runs were made on GW's Pegasus cluster with the same `lablink
# adjudicate` call (tools/dictionary/pegasus/prompt_run.sbatch). An LLM run is not
# repeated exactly by another run, even at temperature 0 (docs/local_llm.md), so
# expect close, not identical, numbers.
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL="${1:-gemma4:31b}"
URL="${OLLAMA_URL:-http://127.0.0.1:11434}"
LISTS=results/dictionary_apply/llm_prompt
OUT=results/dictionary_apply/llm_rerun
case "${PROMPTS:-all}" in
  all) VARIANTS=("plain --notes" "plain --no-notes" "pipeline") ;;
  main) VARIANTS=("plain --no-notes") ;;
  *) echo "PROMPTS: all or main" >&2; exit 2 ;;
esac
for part in dev test; do
  f="$LISTS/catalog_final_$part.parquet"
  [ -f "$f" ] || { echo "missing $f: run  bash reproduce.sh --loinc ZIP  first" >&2; exit 2; }
done
python tools/reproduction/check_ollama.py "$URL" "$MODEL"

mkdir -p "$OUT/runs" "$OUT/runs_test"
cp "$LISTS"/candidates_final_dict_crossfit_dev.parquet "$LISTS"/candidates_final_dict_test.parquet "$OUT/"
slug=$(printf '%s' "$MODEL" | tr ':./' '---')
sample=()
[ -n "${SAMPLE:-}" ] && sample=(--sample "$SAMPLE")

for part in dev test; do
  if [ "$part" = dev ]; then lists=candidates_final_dict_crossfit_dev.parquet; dir="$OUT/runs"
  else lists=candidates_final_dict_test.parquet; dir="$OUT/runs_test"; fi
  for variant in "${VARIANTS[@]}"; do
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

if [ -z "${SAMPLE:-}" ]; then
  # the keep-first runs and the dev/test table, exactly as for the saved runs
  python tools/dictionary/ablation_runs.py --lists "$OUT" \
      --out results/dictionary_apply/ablation_rerun
  lablink ablation-by-split --results-dir results/dictionary_apply/ablation_rerun
fi
python tools/reproduction/compare_llm.py
