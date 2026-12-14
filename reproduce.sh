#!/usr/bin/env bash
# Reproduce every reported LabLink result and check it against the reference copies.
#
#   conda env create -f environment.yml && conda activate lablink
#   bash reproduce.sh                        # no LOINC licence, GPU or API key needed (~1 min)
#   bash reproduce.sh --loinc PATH.zip       # also rebuild every stage from your own LOINC
#                                            # download (~12 min on an Apple M3 CPU); --full
#                                            # finds the zip in data/raw/ instead
#   bash reproduce.sh --loinc PATH.zip --llm # and ask gemma4:31b again on your GPU server
#                                            # (Ollama at $OLLAMA_URL, default 127.0.0.1:11434;
#                                            # ~1.5 GPU-hours with --llm-prompts main, ~4.75 all)
#
# What each mode does is in README.md, "For graders". In short:
#   default  fetch the two public inputs (pinned, hash-checked), run the tests,
#            restore the committed per-item stage outputs (reproduction/tables/,
#            LOINC codes only), recompute every metric, table and notebook output
#            from them with the project's own code, and compare with
#            reproduction/expected/.
#   --loinc  the same, but first the catalog, retrieval, hybrid search, both
#            rerankers, the label dictionary and the learned reranker's lists are
#            rebuilt from the LOINC release you downloaded (free registration at
#            https://loinc.org/downloads/) and compared with the committed ones.
#            The results used LOINC 2.83; another release runs too, and the
#            comparison then shows what the release changed instead of failing.
#            The checked numbers always use the saved LLM answers.
#   --llm    after all that, ask the LLM again on the rebuilt lists
#            (tools/dictionary/run_llm.sh) and print the new answers beside the saved
#            ones (tools/reproduction/compare_llm.py). Options: --llm-model TAG
#            (default gemma4:31b), --llm-prompts main|all (default all). SAMPLE=N in the
#            environment asks only N items per part, to try the setup first.
#            LLM runs repeat closely, not exactly, so this part informs and never fails.
# Exit status 0 means every reference file was reproduced (or, with another
# LOINC release, that the pipeline ran through).
set -euo pipefail
cd "$(dirname "$0")"

MODE=check
RUN_TESTS=1
LOINC_ZIP=""
LLM=0
LLM_MODEL=gemma4:31b
LLM_PROMPTS=all
while [ $# -gt 0 ]; do
  case "$1" in
    --full) MODE=full ;;
    --loinc) MODE=full; LOINC_ZIP="${2:?--loinc needs the path of the LOINC zip}"; shift ;;
    --loinc=*) MODE=full; LOINC_ZIP="${1#--loinc=}" ;;
    --llm) LLM=1 ;;
    --llm-model) LLM_MODEL="${2:?--llm-model needs an Ollama tag}"; shift ;;
    --llm-prompts) LLM_PROMPTS="${2:?--llm-prompts needs main or all}"; shift ;;
    --skip-tests) RUN_TESTS=0 ;;
    -h|--help) sed -n '2,34p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

STEP=0
step() { STEP=$((STEP + 1)); printf '\n== %d. %s\n' "$STEP" "$*"; }

step "Environment"
if ! python -c "import lablink, pandas, sklearn, faiss, sentence_transformers, nbconvert" 2>/dev/null \
    || ! command -v lablink >/dev/null; then
  echo "The lablink environment is not active. From the repository root run:" >&2
  echo "  conda env create -f environment.yml && conda activate lablink" >&2
  exit 2
fi
INSTALLED=$(python -c "import lablink, pathlib; print(pathlib.Path(lablink.__file__).resolve().parents[1])")
if [ "$INSTALLED" != "$(pwd -P)/src" ]; then
  echo "The active environment runs lablink from $INSTALLED, not from this checkout." >&2
  echo "Run  pip install -e .  here (or create the environment from this folder) and retry." >&2
  exit 2
fi
python -c "import sys; print('python', sys.version.split()[0])"
REF_RELEASE=$(basename reproduction/catalog_codes_Loinc_*.parquet .parquet | sed 's/^catalog_codes_//')
SAME_RELEASE=1
if [ "$MODE" = full ]; then
  if [ -z "$LOINC_ZIP" ]; then
    LOINC_ZIP=$(ls data/raw/Loinc_*.zip 2>/dev/null | sort | tail -n 1 || true)
  fi
  if [ -z "$LOINC_ZIP" ] || [ ! -f "$LOINC_ZIP" ]; then
    echo "No LOINC release zip found${LOINC_ZIP:+ at $LOINC_ZIP}. Download it from" >&2
    echo "https://loinc.org/downloads/ (free registration; the results used ${REF_RELEASE#Loinc_})," >&2
    echo "then run  bash reproduce.sh --loinc /path/to/Loinc_<version>.zip" >&2
    echo "or, without LOINC,  bash reproduce.sh" >&2
    exit 2
  fi
  RELEASE=$(basename "$LOINC_ZIP" .zip)
  echo "mode: full, LOINC release $LOINC_ZIP"
  if [ "$RELEASE" != "$REF_RELEASE" ]; then
    SAME_RELEASE=0
    echo "NOTE: the reported results used $REF_RELEASE. With $RELEASE the catalog can gain or"
    echo "lose codes, so some numbers may differ; the comparison at the end lists them"
    echo "without failing. ${REF_RELEASE#Loinc_} is in the LOINC archive for identical numbers."
  fi
else
  echo "mode: check (no LOINC release needed; add --loinc PATH to rebuild from LOINC)"
fi

if [ "$LLM" = 1 ]; then
  if [ "$MODE" != full ]; then
    echo "--llm needs --loinc ZIP: the prompts show LOINC names, which only your LOINC" >&2
    echo "release provides." >&2
    exit 2
  fi
  case "$LLM_PROMPTS" in main|all) ;; *) echo "--llm-prompts: main or all" >&2; exit 2 ;; esac
  # fail now, not after the rebuild, when the server or the model is missing
  python tools/reproduction/check_ollama.py "${OLLAMA_URL:-http://127.0.0.1:11434}" "$LLM_MODEL"
fi

if [ "$RUN_TESTS" = 1 ]; then
  step "Unit tests (offline)"
  python -m pytest -q
fi

step "Public inputs: MIMIC-IV demo d_labitems and the curated MIMIC-to-LOINC mapping"
lablink fetch                 # pinned versions, SHA-256 checked
lablink coverage              # -> results/coverage.json

step "The fixed dev/test split: redraw it and check it equals the committed one"
lablink split --out results/split_redraw.json >/dev/null
python - <<'PY'
import json
a = json.load(open("tools/evaluation/split.json"))
b = json.load(open("results/split_redraw.json"))
assert a["dev"] == b["dev"] and a["test"] == b["test"], "the redrawn split differs"
print(f"same split: {len(a['dev'])} dev and {len(a['test'])} test items (seed {a['seed']})")
PY

step "Restore the saved per-item stage outputs (reproduction/tables/, LOINC codes only)"
python - <<'PY'
import shutil
from pathlib import Path
src, dest = Path("reproduction/tables"), Path("results")
files = sorted(p for p in src.rglob("*") if p.is_file())
for f in files:
    target = dest / f.relative_to(src)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(f, target)
print(f"restored {len(files)} files into results/")
PY

if [ "$MODE" = full ]; then
  step "Rebuild the stage outputs from the LOINC release (the LLM runs stay the saved ones)"
  # remove what is rebuilt, so a step that writes nothing shows up as missing
  rm -f results/candidates_{retrieval,hybrid,rerank,rerank_hybrid}.parquet \
      results/dictionary_apply/llm_prompt/candidates_final_dict_{crossfit_dev,test}.parquet \
      results/dictionary/approved.tsv results/dictionary_apply/llm_prompt/prompt_runs*.tsv
  lablink build-catalog --loinc "$LOINC_ZIP"
  lablink retrieve --rebuild                         # dense retrieval (MiniLM + FAISS), top 50
  lablink hybrid                                     # + BM25, reciprocal rank fusion
  lablink rerank                                     # cross-encoder over dense retrieval
  lablink rerank --candidates results/candidates_hybrid.parquet \
      --out results/candidates_rerank_hybrid.parquet \
      --metrics results/metrics_rerank_hybrid.json \
      --confidence results/confidence_rerank_hybrid.tsv
  # the reviewed label dictionary (only the decisions are committed) and the final lists
  lablink loinc-index --release "$LOINC_ZIP"
  python tools/dictionary/build_proposals.py --release "$LOINC_ZIP" --out results/dictionary
  python tools/loinc_families/specimen_exceptions.py --data-dir data --review-out results/dictionary
  lablink dictionary-review --write-approved
  python tools/family_retrieval/label_only_run.py --queries with-fluid \
      --dictionary results/dictionary --crossfit --out results/dictionary_apply
  python tools/family_retrieval/label_only_run.py --queries with-fluid \
      --dictionary results/dictionary --part test --out results/dictionary_apply/test
  python tools/dictionary/llm_prompt_inputs.py --release "$LOINC_ZIP"
  python tools/dictionary/llm_prompt_inputs.py --release "$LOINC_ZIP" --part test
  # the report's tables of the saved LLM runs: right, near code, another code, by score
  python tools/dictionary/score_prompt_runs.py --release "$LOINC_ZIP"
  python tools/dictionary/score_prompt_runs.py --release "$LOINC_ZIP" --part test
  python tools/reproduction/compare_tables.py || [ "$SAME_RELEASE" = 0 ]
  CATALOG=data/processed/loinc_catalog.parquet
  ERRORS_LOINC=(--loinc "$LOINC_ZIP")
else
  CATALOG=$(ls reproduction/catalog_codes_Loinc_*.parquet | head -n 1)
  ERRORS_LOINC=()
fi

step "Metrics and tables of the main pipeline"
lablink ablation                                    # -> results/ablation.tsv
lablink ablation-by-split                           # -> results/ablation_by_split.tsv
lablink errors --stage retrieval --catalog "$CATALOG" ${ERRORS_LOINC[@]+"${ERRORS_LOINC[@]}"}
lablink errors --stage rerank --catalog "$CATALOG" ${ERRORS_LOINC[@]+"${ERRORS_LOINC[@]}"}
                                                    # -> errors_{retrieval,rerank}.tsv, recall_ceiling.json
lablink movement                                    # -> results/rerank_movement.json
if [ "$MODE" = check ]; then                        # --full: written by lablink rerank
  lablink confidence --candidates results/candidates_rerank.parquet
  lablink confidence --candidates results/candidates_rerank_hybrid.parquet
fi
lablink annotations check --queue results/errors_retrieval.tsv   # -> results/annotation_check.json
python tools/checkpoints/route_dev.py               # -> results/checkpoint_routing_dev.tsv
python tools/local_llm/compare_sample.py            # -> results/local_sample_{comparison,pairs}.tsv
python tools/evaluation/leak_audit.py               # -> results/leak_audit.json (prompt check: --loinc)

step "Final pipeline: learned reranker and the gemma4:31b runs, dev and test"
python tools/dictionary/ablation_runs.py            # keep-first thresholds re-chosen by fold
lablink ablation-by-split --results-dir results/dictionary_apply/ablation

step "Isabel's notebooks (review threshold, errors by stage), executed headless"
mkdir -p results/notebooks
for nb in notebooks/review_threshold.ipynb notebooks/error_categories_by_stage.ipynb; do
  jupyter nbconvert --to notebook --execute "$nb" --output-dir results/notebooks \
      --ExecutePreprocessor.timeout=600 --log-level=WARN
done

step "Report draft with every number filled from results/"
python tools/report/build_report.py                 # -> docs/report/build/report.md

step "Compare with the reference results"
if [ "$MODE" = check ]; then
  python tools/reproduction/compare.py --no-loinc
elif [ "$SAME_RELEASE" = 1 ]; then
  python tools/reproduction/compare.py
else
  python tools/reproduction/compare.py || {
    echo "The differences above come from $RELEASE versus $REF_RELEASE (see the NOTE at the top)."
    echo "The pipeline itself ran through; your own numbers are in results/."
  }
fi

if [ "$LLM" = 1 ]; then
  step "Ask the LLM again on your GPU server and compare with the saved answers"
  PROMPTS="$LLM_PROMPTS" bash tools/dictionary/run_llm.sh "$LLM_MODEL" || {
    echo "The LLM rerun stopped early (see above). Answers already given are kept: run"
    echo "  PROMPTS=$LLM_PROMPTS bash tools/dictionary/run_llm.sh $LLM_MODEL"
    echo "to ask for the rest. The checked results above are not affected."
  }
fi
