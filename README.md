# LabLink

Mapping free-text hospital lab items to LOINC codes: search, rerank, let an LLM
pick a code from the list or abstain, and have a person check every code, the
unsure ones first. Scored against the expert-curated MIMIC-IV to LOINC mapping.

Final project for PUBH 6854 Applied Computing in Health Data Science (George
Washington University, Fall 2026). Team: Aram Ghulijanyan and Isabel Berdecio.
Proposal: [docs/proposal/LabLink_proposal.pdf](docs/proposal/LabLink_proposal.pdf).
Class presentation: https://claude.ai/artifact/8ZMD1BZTBPT1rnzC5GeuHX.
Final report: [docs/report/LabLink_report.docx](docs/report/LabLink_report.docx)
(also as Markdown, [docs/report/LabLink_report.md](docs/report/LabLink_report.md)).
It is built from [docs/report/report.md](docs/report/report.md) by
`tools/report/build_report.py`, which reads every number from `results/`, and
`tools/report/to_docx.py`; `reproduce.sh` rebuilds its Markdown version.

**Question.** How accurately can a retrieval pipeline with an LLM assign LOINC
codes to free-text lab items, scored against the curated MIMIC mapping, and
which pipeline stages earn their place?

## For graders: reproduce the results

```bash
git clone https://github.com/aram-yan/lablink-pubh6854.git
cd lablink-pubh6854
conda env create -f environment.yml    # conda-forge only; installs this package too
conda activate lablink                 # (have an env of that name? add -n another-name above)
bash reproduce.sh                      # about a minute; no LOINC account, GPU or API key
```

`reproduce.sh` runs the unit tests, downloads the two public inputs (pinned
versions, SHA-256 checked), recomputes every number in the report, the class
presentation and the notebooks with the project's own code, and compares each
result file with the reference copy in `reproduction/expected/`. It ends with
`N of N reference files reproduced` and exit status 0; the per-file verdicts
are in `results/reproduction_check.json`. (The notebook step prints a Jupyter
warning about an unencrypted local kernel connection; it is harmless.) It needs internet access for the
downloads (PhysioNet, GitHub, and Hugging Face models with `--loinc`). It was
tested from a fresh clone and a new environment on macOS (Apple silicon); it
needs only bash, so Linux works the same way, and on Windows run it from Git
Bash or WSL.

**Run the whole pipeline on your own LOINC download.** The LOINC table cannot
be redistributed, so the repository does not contain it. Register (free) at
https://loinc.org/downloads/, download the release zip, and run

```bash
bash reproduce.sh --loinc /path/to/Loinc_2.83.zip   # or put the zip in data/raw/ and use --full
```

This rebuilds the LOINC catalog, dense and BM25 retrieval, both rerankers, the
label dictionary and the learned reranker's final lists from your file, checks
them against the committed outputs (`tools/reproduction/compare_tables.py`),
and then runs every step of the default mode on them. It took about 12 minutes
on an Apple M3 laptop (CPU only), most of it encoding the catalog and
reranking; allow longer on older hardware and for the first download of the
two Hugging Face models. Rebuilt from LOINC 2.83, every stage table matched the
committed one item for item, and every reference file was reproduced; the
cross-encoder's scores moved only in the sixth decimal with another torch
version, which the comparison allows. The reported
results used LOINC 2.83 (in LOINC's archive of past releases); a newer release
runs too, and the final comparison then lists what the release changed
instead of failing.

**Your LOINC and your GPU: ask the LLM again.** In the two modes above the
LLM answers are the saved ones. With a GPU you can also ask `gemma4:31b` again,
on the lists rebuilt from your LOINC file:

```bash
# 1. an Ollama server on a machine with an NVIDIA GPU (about 24 GB of GPU memory;
#    the model is a 20 GB download). With Docker and the NVIDIA container toolkit:
docker run -d --gpus=all -p 127.0.0.1:11434:11434 -v ollama:/root/.ollama \
    --name ollama ollama/ollama:0.40.16          # the Ollama version of the reported runs
docker exec ollama ollama pull gemma4:31b
#    (or install Ollama from https://ollama.com/download and run  ollama pull gemma4:31b)
# 2. from the repository, with the lablink environment active:
SAMPLE=3 bash reproduce.sh --loinc /path/to/Loinc_2.83.zip --llm    # try the setup: 3 items
bash reproduce.sh --loinc /path/to/Loinc_2.83.zip --llm --llm-prompts main   # ~1.5 GPU-hours
bash reproduce.sh --loinc /path/to/Loinc_2.83.zip --llm                      # all three prompts, ~4.75
```

The server may run on another machine: point `OLLAMA_URL` at it (for example
through `ssh -L 11434:127.0.0.1:11434 gpu-host`); only the server needs the GPU.
`reproduce.sh` checks first that the server answers and has the model, so a
missing piece fails in seconds, not after the rebuild. It then does everything
`--loinc` does, checks the saved results as before, and finally runs
`tools/dictionary/run_llm.sh`: the same `lablink adjudicate` calls as the
reported runs (temperature 0, no thinking, answers held to a JSON schema, a
4,096-token context), scored the same way, keep-first included. The new
answers go to `results/dictionary_apply/llm_rerun/` and their dev/test table to
`results/dictionary_apply/ablation_rerun/`, and `tools/reproduction/compare_llm.py`
prints them beside the saved runs (`results/llm_rerun_comparison.tsv`): the
share right first, the share abstained, and how often the new answer equals the
saved one. `--llm-prompts main` asks only with the prompt of the main result
(plain, without the lists' notes); the GPU-hours are those of the reported
runs on two V100s. An LLM run is not repeated exactly by another, even at
temperature 0 (see [docs/local_llm.md](docs/local_llm.md)), so expect close,
not identical, numbers; this step reports and never fails the script. A run
cut short keeps its answers: running `tools/dictionary/run_llm.sh` again asks
only for the rest. `--llm-model TAG` asks another model, whose numbers then
answer another question.

### What a grader can and cannot reproduce

| | Without LOINC (`bash reproduce.sh`) | Your LOINC zip (`--loinc ZIP`) | Your LOINC and GPU (`--loinc ZIP --llm`) |
|---|---|---|---|
| Unit tests, public inputs, the fixed dev/test split (redrawn and compared) | yes | yes | yes |
| Every metric, ablation table, error table, threshold curve, notebook output and report number | yes, recomputed from the committed per-item stage outputs | yes, from the stage outputs rebuilt from your file | as `--loinc` |
| Catalog, retrieval, hybrid search, rerankers, dictionary, learned reranker | not re-run: their saved per-item outputs are used | re-run and compared with the saved ones | as `--loinc` |
| LOINC names in the error tables | blank (codes only) | filled in | filled in |
| Leak audit of the LLM prompts; absent gold codes by LOINC status | skipped (they quote LOINC) | yes | yes |
| gemma4:31b answers (final runs) | saved | saved | saved for the checked results, and asked again on your GPU, printed beside the saved ones |
| Earlier LLM runs (Claude Sonnet and Haiku through the paid API, small local models) | saved | saved | saved |

Limitations a grader should know:

- **Without LOINC, the stage outputs are not recomputed from raw data.** The
  default mode shows that every reported number follows from the committed
  per-item outputs (`reproduction/tables/`: for each item and stage, the
  ranked LOINC codes with scores, no names), not that the retrieval code
  produces those outputs. The `--loinc` mode shows the latter, and needs the
  free LOINC registration.
- **The repository holds LOINC codes, and a few LOINC names.**
  `reproduction/` holds codes only. The hand labels in `annotations/` carry
  the LOINC long names of the gold code and the first candidate of each
  labelled item, as they were shown to the labeller.
- **LLM runs are not repeated exactly**, even at temperature 0, and the
  reported `gemma4:31b` runs used GPUs of GW's Pegasus cluster. A rerun
  gives close, not identical, numbers. The Claude Sonnet and Haiku runs of
  November used the paid Anthropic API and are not re-run.
- **The gold file is pinned.** Every result was scored against the curated
  mapping at mimic-code commit `9d2d4dc`; upstream corrected three
  spreadsheet-mangled codes on 2026-11-23 (commit `33b7cf4`). `lablink fetch`
  downloads the pinned version and refuses any other.
- **The first stages saw every item.** Dense retrieval, the cross-encoder
  and the BM25 hybrid were developed before the dev/test split existed, so
  their test numbers are not a clean held-out estimate. Everything built
  later (dictionary, learned reranker, prompts, keep-first threshold) was
  developed on dev items only.

## The pipeline

```
d_labitems (label, fluid, category)                      MIMIC-IV demo, 1 row per lab item
  -> normalize        abbreviations, spelling; queries rewritten with the reviewed label dictionary
  -> retrieve         MiniLM embeddings + FAISS over the LOINC lab catalog, top 50
  -> hybrid           BM25 word search fused with the embeddings (reciprocal rank fusion)
  -> rerank           cross-encoder (ms-marco MiniLM) re-scores the 50 candidates
  -> learned rerank   gradient-boosted reranker trained on dev gold (held out by fold),
                      then the label's result-type cues (# count, % ratio, titer, ...)
  -> adjudicate       an LLM picks one of the top 20 or ABSTAINs; it cannot return a
                      code outside the list; optionally the reranker's first code is
                      kept without asking where its score reaches a threshold
  -> evaluate         recall@k per stage on dev and test (the ablation), error analysis
  -> review           CLI: a person accepts or changes each code, unsure ones first; DuckDB
```

## What was shown in class, and where it is

| Scene in the presentation | Code | Command | Result file |
|---|---|---|---|
| Task and data | `src/lablink/data.py` | `lablink fetch`, `lablink coverage` | `results/coverage.json` |
| Fair testing: dev/test split, leak audit | `src/lablink/split.py`, `tools/evaluation/leak_audit.py` | `lablink split` (drawn once, committed), `python tools/evaluation/leak_audit.py` | `tools/evaluation/split.json`, `results/leak_audit.json` |
| Clean the label; the reviewed dictionary | `normalize.py`, `lab_dictionary.py`, `approved_dictionary.py`, `dictionary_review.py`, `tools/dictionary/decisions.json` | `lablink dictionary-review` | `results/dictionary/approved.tsv` (rebuilt from LOINC) |
| Find candidates: embeddings + word search | `retrieve.py`, `lexical.py` | `lablink retrieve`, `lablink hybrid` | `results/candidates_{retrieval,hybrid}.parquet` |
| Rerank: cross-encoder, learned reranker, result-type cues | `rerank.py`, `learned_rerank.py`, `result_type.py`, `specimen.py` | `lablink rerank`; final lists: `tools/family_retrieval/label_only_run.py`, `tools/dictionary/llm_prompt_inputs.py` | `results/dictionary_apply/llm_prompt/candidates_final_dict_*.parquet` |
| The LLM picks from the list or abstains; keep-first | `adjudicate.py` (`enforce_candidate_set`), `local_llm.py` | `lablink adjudicate`, `tools/dictionary/run_llm.sh`, `tools/dictionary/ablation_runs.py` | `results/dictionary_apply/ablation/` |
| Results by stage (ablation) | `evaluate.py`, `cli.py` | `lablink ablation-by-split` | `results/ablation_by_split.tsv`, `results/dictionary_apply/ablation/ablation_by_split.tsv` |
| Held-out test, scored once | `tools/dictionary/score_prompt_runs.py` (protocol committed before scoring) | `score_prompt_runs.py --part test` | `results/dictionary_apply/llm_prompt/prompt_runs_test.tsv` |
| Error analysis: hand labels of the retrieval misses (Isabel) | `annotations/`, `tools/labeling/`, `labeling.py`, `annotations.py`, `docs/error_analysis.md` | `lablink errors`, `lablink export-queue`, `lablink annotations check` | `results/errors_retrieval.tsv`, `results/annotation_check.json` |
| Human review | `review.py`, `db.py` | `lablink load-predictions`, `lablink review` | `results/lablink.duckdb` |
| Review threshold (Isabel, issue #3) | `notebooks/review_threshold.ipynb` | `lablink confidence`, the notebook | `results/threshold_curve.tsv`, `results/threshold_rerank_hybrid.json` |
| Errors by stage (Isabel, issue #4) | `notebooks/error_categories_by_stage.ipynb` | `lablink movement`, the notebook | `results/error_categories_by_stage.tsv`, `results/rerank_movement.json` |

Every `src/lablink/` module and every script under `tools/` starts with a
docstring saying what it does, what it reads and what it writes.

## Running the stages yourself

`reproduce.sh` runs all of this in order; the commands below are for running
one stage at a time. Data:

| File | Source | How |
|---|---|---|
| `data/raw/d_labitems.csv.gz` | MIMIC-IV Clinical Database Demo v2.2 (PhysioNet, ODbL) | `lablink fetch` |
| `data/raw/d_labitems_to_loinc.csv` | MIT-LCP `mimic-code`, `mimic-iv/mapping/`, at commit `9d2d4dc` (MIT licence) | `lablink fetch` |
| `data/raw/Loinc_2.83.zip` | https://loinc.org/downloads/ (free registration; not redistributable) | download yourself |

Nothing under `data/` or `results/` is committed.

### Main pipeline

```bash
lablink fetch                       # the two public files, pinned and hash-checked
lablink coverage                    # scorable items -> results/coverage.json
lablink build-catalog --loinc data/raw/Loinc_2.83.zip   # active lab codes -> data/processed/
lablink retrieve                    # MiniLM + FAISS top 50 -> results/candidates_retrieval.parquet
lablink hybrid                      # + BM25 -> results/candidates_hybrid.parquet
lablink rerank                      # cross-encoder over dense retrieval -> candidates_rerank.parquet
lablink rerank --candidates results/candidates_hybrid.parquet \
    --out results/candidates_rerank_hybrid.parquet --metrics results/metrics_rerank_hybrid.json \
    --confidence results/confidence_rerank_hybrid.tsv
lablink errors --stage rerank       # misses at top 5 -> errors_rerank.tsv; recall_ceiling.json
lablink movement                    # where the reranker moved the gold code -> rerank_movement.json
lablink ablation-by-split           # every stage on the same dev and test items -> ablation_by_split.tsv
python tools/evaluation/leak_audit.py   # split, runs and prompts checked for leakage -> leak_audit.json
```

`tools/evaluation/split.json` holds itemids only: 30% of the scorable items
held out as test, stratified by fluid and category, seed 6854, drawn once and
never redrawn (`reproduce.sh` redraws it and checks it is the same). Because
every item has exactly one gold code, "gold in the top k" is reported as
recall@k; precision@1 equals recall@1.

### Label dictionary and the learned reranker's final lists

The label dictionary (abbreviations, spellings, phrase synonyms, analyte
relations, the specimen to assume per analyte) was proposed from the dev
labels and LOINC's related names, then reviewed entry by entry. Only the
review decisions are committed (`tools/dictionary/decisions.json`: label words,
analyte names and the reviewer's own expansions); the proposals quote LOINC, so
they are rebuilt from your release:

```bash
lablink loinc-index --release data/raw/Loinc_2.83.zip   # one row per code -> results/loinc_families/
python tools/dictionary/build_proposals.py --release data/raw/Loinc_2.83.zip --out results/dictionary
python tools/loinc_families/specimen_exceptions.py --data-dir data --review-out results/dictionary
lablink dictionary-review --write-approved   # approved.tsv from the committed decisions
                                             # (without --write-approved: the review page)
python tools/family_retrieval/label_only_run.py --queries with-fluid \
    --dictionary results/dictionary --crossfit --out results/dictionary_apply
python tools/family_retrieval/label_only_run.py --queries with-fluid \
    --dictionary results/dictionary --part test --out results/dictionary_apply/test
python tools/dictionary/llm_prompt_inputs.py --release data/raw/Loinc_2.83.zip              # dev
python tools/dictionary/llm_prompt_inputs.py --release data/raw/Loinc_2.83.zip --part test  # test
```

Dev lists are held out by fold (an item gets only dictionary terms other
folds' labels also use, and a reranker trained on the other folds); test lists
use every approved term and a reranker trained on all dev items.

### The LLM stage

`lablink adjudicate` shows the model an item's label, fluid and category and
the top 20 candidates with their LOINC names, and accepts one of those codes
or `ABSTAIN`; any other answer becomes `ABSTAIN`
(`adjudicate.enforce_candidate_set`, unit-tested). Backends: the Anthropic API
(`ANTHROPIC_API_KEY` from a git-ignored `.env`, template `.env.example`) or a
local [Ollama](https://ollama.com) server (`--backend local`, no key).

The reported runs used `gemma4:31b` without thinking, on two V100 GPUs of GW's
Pegasus cluster, with three prompts: the usual one, the same without the lists'
notes, and one that explains the retrieval steps (`--prompt pipeline`).
`tools/dictionary/pegasus/` holds the Slurm scripts as they were used (they
need the authors' container setup). Anywhere else use
`bash reproduce.sh --loinc ZIP --llm` (above, "Your LOINC and your GPU") or, after
a `--loinc` run, the script it calls:

```bash
OLLAMA_URL=http://127.0.0.1:11434 bash tools/dictionary/run_llm.sh                  # all six runs
PROMPTS=main OLLAMA_URL=http://127.0.0.1:11434 bash tools/dictionary/run_llm.sh     # main prompt
SAMPLE=5 OLLAMA_URL=http://127.0.0.1:11434 bash tools/dictionary/run_llm.sh         # a smoke test
```

Keep-first (`--keep-first-from`) keeps the learned reranker's
first code where its score reaches a threshold and asks the model about the
rest; `tools/dictionary/ablation_runs.py` applies it to the saved answers, with
the threshold chosen on the other dev folds for dev items and 0.4 (fixed on dev)
for test items. The test protocol (lists, model, the three prompts, the 0.4
threshold, which number is the main result) is in
`tools/dictionary/score_prompt_runs.py` and was committed before any test item
was scored; nothing was tuned on test items afterwards.

The first local-model trial on a laptop (`gemma4:12b`, `qwen3.5:9b` and others
in a Linux VM, dev items) and why local runs do not repeat exactly are in
[docs/local_llm.md](docs/local_llm.md).

### Human review

```bash
lablink load-predictions results/candidates_rerank_hybrid.parquet \
    --confidence results/confidence_rerank_hybrid.tsv \
    --split tools/evaluation/split.json --part dev    # candidates + margins -> results/lablink.duckdb
lablink review --run rerank_hybrid --reviewer NAME --threshold T    # items with margin below T
lablink review --run rerank_hybrid --summary          # counts: accepted, changed, skipped, queued
```

`lablink review` shows one item at a time with its candidates (LOINC long name
and axes from the local catalog, so it needs the LOINC release). The reviewer
accepts the proposed code (`a`), picks another candidate by its number, or
skips (`s`); each decision is saved at once in DuckDB with reviewer, time and
note, and `q` stops a session that the same command resumes. Run it after
`conda activate lablink`: a plain `conda run` does not pass the keyboard on.
The curated mapping is never loaded into the database or shown. What a person
checks at this step, and why, is in [CHECKPOINTS.md](CHECKPOINTS.md).

## Checks and oversight

- **Unit tests** (`pytest`, offline; network tests carry `@pytest.mark.network`
  and are deselected by default; `pytest -m network` runs them) and
  `ruff check src tests tools` (PEP 8, import order, bugbear).
- **The LLM cannot invent a code**: only a listed candidate or `ABSTAIN` is
  accepted, enforced in code and tested.
- **Fixed split and a committed test protocol**; `tools/evaluation/leak_audit.py`
  checks that the split is disjoint, every saved run stayed inside its part, and
  no dev prompt carries an itemid or the gold code outside the candidate list.
- **Ground truth**: every stage is scored against the curated MIMIC mapping;
  hand labels in `annotations/` outrank automatic rules, and their reliability
  (two reviewers on 50 calibration items) is in `results/annotation_check.json`
  and reported as a limitation.
- **Numbers come from files**: the report and the presentation read every
  number from `results/` (`tools/report/build_report.py`), and
  `reproduce.sh` checks those files against the reference copies.

## Repository layout

```
src/lablink/          the package: one module per stage, CLI in cli.py (`lablink --help`)
tests/                pytest, offline by default
tools/                scripts around the package: evaluation/ (split, leak audit),
                      dictionary/ (final lists, LLM runs, scoring), family_retrieval/,
                      loinc_families/, near_codes/ (experiments behind the final lists),
                      labeling/ (the labelling page), local_llm/, checkpoints/,
                      report/ (report build), reproduction/ (export, compare)
reproduction/         codes-only stage outputs and reference results for reproduce.sh
annotations/          hand labels (Isabel; ground truth for the error analysis)
notebooks/            Isabel's analyses, committed with outputs cleared
docs/                 proposal, final report, error analysis, milestones, local LLM notes
data/, results/       inputs and outputs, rebuilt, never committed
reproduce.sh          one command to rebuild and check every reported result
environment.yml       the conda environment (conda-forge)
AI_USAGE.md           AI assistance, entry by entry (course requirement)
CHECKPOINTS.md        where a person checks an AI step
CLAUDE.md             the standing instructions given to Claude Code
```

## AI assistance

Declared in [AI_USAGE.md](AI_USAGE.md), one entry per task: which model, what
was asked, what was generated and what we wrote, the exact errors, what was
corrected or rejected, and how each result was verified. Code was drafted with
Claude (Claude Fable 5.1 and 5.2, Claude Opus 5.5) through Claude Code, under
the standing instructions in [CLAUDE.md](CLAUDE.md); Isabel used ChatGPT for her
notebooks and Gemini (through Google Search) for clinical questions, and wrote
her own entries. The LLMs inside the pipeline (Claude Sonnet 5.5 and Haiku 5.5
through the API in November, local models, `gemma4:31b` for
the final runs) are a separate, in-product use, evaluated in the ablation.
Where a person checks an AI step is in [CHECKPOINTS.md](CHECKPOINTS.md).

## Contributions

From the commit history; the report's Contributions section is the authors'
own statement.

- **Aram Ghulijanyan:** architecture and integration; the normalization,
  catalog, retrieval, hybrid, reranking, learned-reranker, dictionary and LLM
  stages; the local-model backend and the Pegasus runs; the dev/test split,
  test protocol and leak audit; the review command and the DuckDB layer; the
  labelling tool; the report build and this reproduction package.
- **Isabel Berdecio:** the hand labels of the retrieval misses (issue #1,
  `annotations/error_labels_retrieval.tsv`) and calibration labels; the error
  analysis (`docs/error_analysis.md`); the review-threshold analysis (issue
  #3, `notebooks/review_threshold.ipynb`); the errors-by-stage analysis
  (issue #4, `notebooks/error_categories_by_stage.ipynb`).

## Data licences and attribution

- MIMIC-IV Clinical Database Demo v2.2 (Johnson et al., PhysioNet), Open Data
  Commons Open Database License v1.0. Downloaded, not committed.
- The MIMIC-IV to LOINC mapping from MIT-LCP `mimic-code` (MIT licence).
  Downloaded, not committed.
- This material contains content from LOINC (https://loinc.org). LOINC is
  copyright © Regenstrief Institute, Inc. and the Logical Observation
  Identifiers Names and Codes (LOINC) Committee and is available at no cost
  under the license at https://loinc.org/license. The LOINC table itself is
  not in this repository.
