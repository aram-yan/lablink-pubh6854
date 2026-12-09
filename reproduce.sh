#!/usr/bin/env bash
# Reproduce every reported LabLink result and check it against the reference copies.
#
#   conda env create -f environment.yml && conda activate lablink
#   bash reproduce.sh            # no LOINC licence, no GPU, no API key needed (about 5 minutes)
#   bash reproduce.sh --full     # also rebuild the stage outputs from the LOINC release
#                                # (needs data/raw/Loinc_*.zip; about 1-2 hours on a laptop CPU)
#
# What each mode does is in README.md, "Reproducing the results". In short:
#   default  fetch the two public inputs (pinned, hash-checked), run the tests,
#            restore the committed per-item stage outputs (reproduction/tables/,
#            LOINC codes only), recompute every metric, table and notebook output
#            from them with the project's own code, and compare with
#            reproduction/expected/.
#   --full   the same, but the catalog, retrieval, hybrid, reranker, dictionary
#            and learned-reranker lists are rebuilt from the LOINC release first
#            and compared with the committed tables. The LLM answers are always
#            the saved ones: re-asking gemma4:31b needs a GPU server (README).
# Exit status 0 means every reference file was reproduced.
set -euo pipefail
cd "$(dirname "$0")"

MODE=check
RUN_TESTS=1
for arg in "$@"; do
  case "$arg" in
    --full) MODE=full ;;
    --skip-tests) RUN_TESTS=0 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg (see --help)" >&2; exit 2 ;;
  esac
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
python -c "import lablink, sys; print('python', sys.version.split()[0], '| lablink from', lablink.__file__)"
LOINC_ZIP=""
if [ "$MODE" = full ]; then
  LOINC_ZIP=$(ls data/raw/Loinc_*.zip 2>/dev/null | sort | tail -n 1 || true)
  if [ -z "$LOINC_ZIP" ]; then
    echo "--full needs the LOINC release zip in data/raw/ (free registration at" >&2
    echo "https://loinc.org/downloads/; the results used LOINC 2.83). Without it run" >&2
    echo "  bash reproduce.sh" >&2
    exit 2
  fi
  echo "mode: full, LOINC release $LOINC_ZIP"
else
  echo "mode: check (no LOINC release needed)"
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

if [ "$MODE" = full ]; then
  step "Rebuild the stage outputs from the LOINC release"
  lablink build-catalog --loinc "$LOINC_ZIP"
  lablink retrieve                                   # dense retrieval (MiniLM + FAISS), top 50
  lablink hybrid                                     # + BM25, reciprocal rank fusion
  lablink rerank                                     # cross-encoder over dense retrieval
  lablink rerank --candidates results/candidates_hybrid.parquet \
      --out results/candidates_rerank_hybrid.parquet \
      --metrics results/metrics_rerank_hybrid.json \
      --confidence results/confidence_rerank_hybrid.tsv
  # the reviewed label dictionary (only the decisions are committed) and the final lists
  lablink loinc-index --release "$LOINC_ZIP"
  python tools/dictionary/build_proposals.py --release "$LOINC_ZIP" --out results/dictionary
  python tools/loinc_families/specimen_exceptions.py --review-out results/dictionary
  lablink dictionary-review --write-approved
  python tools/family_retrieval/label_only_run.py --queries with-fluid \
      --dictionary results/dictionary --crossfit --out results/dictionary_apply
  python tools/family_retrieval/label_only_run.py --queries with-fluid \
      --dictionary results/dictionary --part test --out results/dictionary_apply/test
  python tools/dictionary/llm_prompt_inputs.py --release "$LOINC_ZIP"
  python tools/dictionary/llm_prompt_inputs.py --release "$LOINC_ZIP" --part test
  python tools/reproduction/compare_tables.py
  CATALOG=data/processed/loinc_catalog.parquet
else
  CATALOG=$(ls reproduction/catalog_codes_Loinc_*.parquet | head -n 1)
fi

step "Restore the saved stage outputs that were not rebuilt (all of them in check mode)"
MODE="$MODE" python - <<'PY'
import os
import shutil
from pathlib import Path
src, dest = Path("reproduction/tables"), Path("results")
full = os.environ["MODE"] == "full"
copied = kept = 0
for f in sorted(p for p in src.rglob("*") if p.is_file()):
    target = dest / f.relative_to(src)
    if full and target.exists():
        kept += 1          # rebuilt by --full: keep the rebuilt file
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(f, target)
    copied += 1
print(f"restored {copied} files, kept {kept} rebuilt ones")
PY

step "Metrics and tables of the main pipeline"
lablink ablation                                    # -> results/ablation.tsv
lablink ablation-by-split                           # -> results/ablation_by_split.tsv
lablink errors --stage retrieval --catalog "$CATALOG"   # -> errors_retrieval.tsv, recall_ceiling.json
lablink errors --stage rerank --catalog "$CATALOG"      # -> errors_rerank.tsv
lablink movement                                    # -> results/rerank_movement.json
if [ "$MODE" = check ]; then                        # --full: written by lablink rerank
  lablink confidence --candidates results/candidates_rerank.parquet
  lablink confidence --candidates results/candidates_rerank_hybrid.parquet
fi
lablink annotations check --queue results/errors_retrieval.tsv   # -> results/annotation_check.json
python tools/checkpoints/route_dev.py               # -> results/checkpoint_routing_dev.tsv
python tools/local_llm/compare_sample.py            # -> results/local_sample_{comparison,pairs}.tsv
if [ "$MODE" = full ]; then
  python tools/evaluation/leak_audit.py             # -> results/leak_audit.json
fi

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
if [ "$MODE" = full ]; then
  python tools/reproduction/compare.py
else
  python tools/reproduction/compare.py --no-loinc
fi
