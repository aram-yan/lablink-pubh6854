# LabLink

Retrieval-augmented mapping of free-text laboratory items to LOINC, with
human-in-the-loop review. Final project for PUBH 6854 Applied Computing in
Health Data Science (GWU, Fall 2026). Team: Aram Ghulijanyan, Isabel Berdecio.
Proposal: [docs/proposal/LabLink_proposal.pdf](docs/proposal/LabLink_proposal.pdf).

**Question.** How accurately can a retrieval pipeline with an LLM assign LOINC
codes to free-text lab items, scored against the expert-curated MIMIC mapping,
and which pipeline stages actually earn their place?

## Pipeline

```
d_labitems (label, fluid, category)
   -> normalize   regex + abbreviation expansion
   -> retrieve    sentence-transformers embeddings, FAISS top-k over the LOINC catalog
   -> rerank      cross-encoder
   -> learned_rerank  gradient-boosted reranker trained on dev gold, then the
                  label's result-type cues (queries rewritten with the reviewed
                  label dictionary)
   -> adjudicate  LLM chooses among the retrieved candidates only, or abstains;
                  optionally keeps the reranker's first code when it is confident
   -> evaluate    precision@1 / precision@5 per stage vs. the gold mapping
   -> review      CLI for low-confidence items; decisions stored in DuckDB
```

## Getting started

```bash
git clone https://github.com/aram-yan/lablink.git
cd lablink
conda env create -f environment.yml      # also pip-installs this package in editable mode
conda activate lablink
lablink --help
pytest                                   # offline unit tests
```

### Data (not committed)

| File | Source | How |
|---|---|---|
| `data/raw/d_labitems.csv.gz` | MIMIC-IV Clinical Database Demo v2.2 (PhysioNet, ODbL) | `lablink fetch` |
| `data/raw/d_labitems_to_loinc.csv` | MIT-LCP `mimic-code`, `mimic-iv/mapping/` (gold standard) | `lablink fetch` |
| `data/raw/Loinc_*.zip` | https://loinc.org/downloads/ (free registration; licence forbids redistribution) | download manually, place in `data/raw/` |

```bash
lablink fetch                       # the two public files
lablink coverage                    # how many demo items are scorable -> results/coverage.json
lablink build-catalog --loinc data/raw/Loinc_2.80.zip   # adjust to the zip you downloaded
lablink retrieve                    # MiniLM + FAISS top-k candidates -> results/candidates_retrieval.parquet,
                                    # recall@1/5/20/50 vs gold -> results/metrics_retrieval.json
lablink rerank                      # cross-encoder re-scores the 50 candidates -> results/candidates_rerank.parquet,
                                    # results/metrics_rerank.json, results/confidence_rerank.tsv (top1 - top2 margin)
lablink errors [--stage rerank]     # misses at top-5 with the gold code's rank -> results/errors_<stage>.tsv,
                                    # share of gold codes present in the catalog -> results/recall_ceiling.json
lablink ablation                    # every results/metrics_*.json as one table, each run on the items it was
                                    # made on (part, sample and n_scorable say which) -> results/ablation.tsv
lablink split                       # fixed dev/test split of the scorable items -> tools/evaluation/split.json (committed)
lablink ablation-by-split           # the stages side by side on the same items: recall@k on dev and test for
                                    # every results/candidates_*.parquet that covers the whole part, so an LLM
                                    # run made on dev gets a dev row; abstention rate and precision when
                                    # answering next to recall@k -> results/ablation_by_split.tsv
python tools/evaluation/leak_audit.py   # split disjoint, saved runs inside their part, no gold or itemid in
                                    # the dev prompts, test items with a dev twin -> results/leak_audit.json
python tools/report/build_report.py # the report draft with every number filled from results/
                                    # -> docs/report/build/report.md (source: docs/report/report.md)
```

`tools/evaluation/split.json` holds itemids only: 30% of the scorable items
are held out as test, stratified by fluid and category, seed 6854, drawn
once and never redrawn. Rules, prompts and thresholds are tuned on the dev
part; test numbers are reported once in the final report. Retrieval v2, the
reranker and the BM25 hybrid were developed before the split existed, while
looking at every item, so their test rows in `results/ablation_by_split.tsv`
are not a clean held-out estimate; stages developed after the split are.

`lablink retrieve` encodes the catalog once into `data/processed/retrieval.faiss`
and reuses it (`--rebuild` to re-encode after `build-catalog`). Because every
item has exactly one gold code, "gold in the top-k" is reported as recall@k.
The reranker only reorders the retrieved candidates and carries their
`retrieval_rank` and `retrieval_score` along, so the error table shows what
moved. Commands for LLM adjudication are added as the stages land; see
`docs/milestones.md`.

### Review (human in the loop)

```bash
lablink load-predictions results/candidates_rerank_hybrid.parquet \
    --confidence results/confidence_rerank_hybrid.tsv \
    --split tools/evaluation/split.json --part dev    # candidates + margins -> results/lablink.duckdb
lablink load-predictions results/candidates_adjudicate_dev.parquet \
    --input-run rerank_hybrid                         # the LLM's choices, tied to the candidates it saw
lablink review --run rerank_hybrid --reviewer NAME --threshold T    # items with margin below T
lablink review --run adjudicate_dev --reviewer NAME \
    --agree-with rerank_hybrid                        # every LLM choice, disagreements first
lablink review --run adjudicate_dev --summary         # counts: accepted, changed, skipped, queued
```

`lablink review` shows one item at a time: its label, fluid and category,
then its candidates with LOINC long name and axes from the local catalog.
The reviewer accepts the proposed code (`a`), picks another candidate by its
number, or skips (`s`); a skipped item stays unmapped and is counted. Each
decision is saved at once with reviewer, time and note, and decided items
are not shown again, so `q` stops a session and the same command resumes
it. Run it after `conda activate lablink`, or through `conda run
--no-capture-output -n lablink`: a plain `conda run` does not pass the
keyboard on.

`--threshold` has no default value: GitHub issue #3 chooses it. Items
without a confidence, which is every item of an adjudication run, are
always queued. The curated mapping is never loaded into the database or
shown. What the step must check and record is in `CHECKPOINTS.md`.

### Local model for the LLM stage (experimental)

`lablink adjudicate --backend local --model <ollama tag>` sends the same
prompt to a model served by [Ollama](https://ollama.com) on this computer
instead of the API: no key, no API cost, and the prompts are answered on this
computer. The candidate-set rule is unchanged. What differs from the API
runs: temperature 0, thinking off unless `--think`, and the reply held to the
answer's JSON schema unless `--no-json-schema`.

The runtime and the model weights stay out of the conda environment and out
of the repository. For the trial of 2026-11-20 they lived only inside a Linux
virtual machine (Lima, Ubuntu 24.04, 6 CPUs, 10 GiB, no host folder mounted)
that serves the Ollama port on `127.0.0.1:11434`. A Linux VM on a Mac has no
GPU, so the speeds measured there are CPU speeds. The VM keeps its internet
access (model downloads, Ubuntu updates); what it sends was not inspected.

Two memory limits showed up in that trial. Ollama's runner keeps finished
prompts in a RAM cache (limit 8 GiB by default), which filled the 10 GiB VM
within 25 items and got the runner killed; the service setting below turns
the cache off. And `gemma4:12b` needs more than 10 GiB just to load, so it
was run with the VM at 12 GiB (`limactl edit lablink-llm --memory=12` while
the VM is stopped). The sample results and speeds are in
`results/local_sample_comparison.tsv`.

A local run is not repeated exactly by another run: asked again in the full
dev run, the items of the 100-item sample did not all get the same code,
although the requests were identical and temperature is 0
(`results/local_consistency.tsv`). `tools/local_llm/repeat_probe.py` traced
this to the runner, which stores the processed beginning of earlier prompts
(llama.cpp context checkpoints) and starts later prompts from it. The same
items in the same order on a freshly loaded model gave the same replies word
for word; in reverse order they did not; with `LLAMA_ARG_CACHE_PROMPT=0` and
`LLAMA_ARG_CTX_CHECKPOINTS=0` added to the service settings every call
processed its whole prompt and the order stopped mattering
(`results/local_repeat_probe.tsv`). `LLAMA_ARG_CACHE_PROMPT=0` on its own
changed nothing; `LLAMA_ARG_CTX_CHECKPOINTS=0` on its own was not tried.

A run made with the default settings is therefore one draw. The full dev run
of `gemma4:12b` was made a second time with the two settings added (run
`adjudicate_local_gemma4-12b_dev_nocheckpoints`, 2026-11-21). The two full
runs give the same code on 899 of the 961 items and are right on 446
(default) and 441 of them (`results/local_consistency.tsv`), a difference
the paired test in `results/local_sample_pairs.tsv` does not tell from
chance. The settings changed which items get another answer, not how many
are right, at 32.5 instead of 28.0 seconds per call
(`results/local_sample_comparison.tsv`). There is one run per setting, so
the effect of the settings cannot be told apart from the spread between two
runs, and whether a second run with them returns the same 961 replies was
not tested beyond the probe's 12 items.

A run of every dev item takes hours per model on this hardware, long enough
to meet Ubuntu's daily unattended upgrade, which restarts the Ollama service
when it replaces a library the service uses. That happened near the end of
the full dev run of 2026-11-21 and the calls still to come failed. Failed
calls are not saved, so the same command run again asks only for those.

```bash
brew install lima
limactl start --name=lablink-llm --tty=false --vm-type=vz --cpus=6 --memory=10 --disk=50 \
    --mount-none --containerd=none template:ubuntu-24.04
limactl shell lablink-llm -- sh -c 'curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.16 sh'
limactl shell lablink-llm -- sh -c 'sudo mkdir -p /etc/systemd/system/ollama.service.d &&
    printf "[Service]\nEnvironment=\"LLAMA_ARG_CACHE_RAM=0\"\n" |
    sudo tee /etc/systemd/system/ollama.service.d/cache.conf >/dev/null &&
    sudo systemctl daemon-reload && sudo systemctl restart ollama'
limactl shell lablink-llm -- ollama pull qwen3.5:9b
bash tools/local_llm/run_samples.sh qwen3.5:9b # the 25-item dev sample -> results/metrics_adjudicate_local_*.json
                                               # (SAMPLE=100 in front for 100 dev items, SAMPLE=all for all 961)
python tools/local_llm/compare_sample.py       # next to the API runs on the same items
                                               # -> results/local_sample_comparison.tsv, and every two
                                               # models item by item -> results/local_sample_pairs.tsv
python tools/local_llm/consistency.py          # the same model asked twice (a sample against the full run):
                                               # how many answers repeat -> results/local_consistency.tsv
python tools/local_llm/probe_memorization.py qwen3.5:9b   # closed book, no candidates: does the model already
                                               # know the gold mapping? -> results/local_memorization_probe.tsv
python tools/local_llm/repeat_probe.py gemma4:12b --condition default   # 12 dev items in order, again, and
                                               # reversed: does the reply depend on what was asked before?
                                               # -> results/local_repeat_probe.tsv
SAMPLE=all RUN_SUFFIX=_nocheckpoints bash tools/local_llm/run_samples.sh gemma4:12b   # every dev item again,
                                               # after adding LLAMA_ARG_CACHE_PROMPT=0 and
                                               # LLAMA_ARG_CTX_CHECKPOINTS=0 to the service settings above
limactl stop lablink-llm                       # `limactl delete lablink-llm` removes the VM and the weights
```

### Label dictionary, learned reranker and the final LLM runs

The label dictionary (abbreviations, spellings, phrase synonyms, analyte
relations, the specimen to assume per analyte) was proposed from the dev
labels and LOINC's related names, then reviewed entry by entry. Only the
review decisions are committed (`tools/dictionary/decisions.json`: label words,
analyte names and the reviewer's own expansions). The proposals and the
approved file quote LOINC, so they are rebuilt from your LOINC release:

```bash
lablink loinc-index --release Loinc_2.83     # one row per LOINC code -> results/loinc_families/
python tools/dictionary/build_proposals.py --release Loinc_2.83 --out results/dictionary
python tools/loinc_families/specimen_exceptions.py --review-out results/dictionary
lablink dictionary-review --write-approved   # results/dictionary/approved.tsv from the committed decisions
                                             # (without --write-approved: the review page on 127.0.0.1)
```

The final lists: dictionary queries, hybrid search and cross-encoder, then the
learned reranker and the label's result-type cues. Dev lists are held out by
fold (an item gets only the dictionary terms other folds' labels also use, and
a reranker trained on the other folds); test lists use every approved term and a
reranker trained on all dev items.

```bash
python tools/family_retrieval/label_only_run.py --queries with-fluid \
    --dictionary results/dictionary --crossfit --out results/dictionary_apply
python tools/family_retrieval/label_only_run.py --queries with-fluid \
    --dictionary results/dictionary --part test --out results/dictionary_apply/test
python tools/dictionary/llm_prompt_inputs.py --release Loinc_2.83              # dev
python tools/dictionary/llm_prompt_inputs.py --release Loinc_2.83 --part test  # test
```

The LLM runs used `gemma4:31b` without thinking, on two V100 GPUs of GW's
Pegasus cluster, in an Apptainer container with Ollama:
`tools/dictionary/pegasus/push.sh` copies the code and lists there, and
`tools/dictionary/pegasus/prompt_run.sbatch plain|pipeline MODEL
[--notes|--no-notes] [--keep-first-from X]` runs one prompt (`PART=test` for the
test lists). `lablink adjudicate --prompt pipeline` uses the prompt that
explains the retrieval steps; `--keep-first-from 0.4` keeps the learned
reranker's first code wherever its score reaches 0.4 and asks the model about
the rest (0.4 is the threshold every dev fold chose).

```bash
python tools/dictionary/score_prompt_runs.py --release Loinc_2.83              # dev: runs, pairs, by score
python tools/dictionary/score_prompt_runs.py --release Loinc_2.83 --part test  # test, scored once
python tools/dictionary/ablation_runs.py     # dev + test tables per run -> results/dictionary_apply/ablation/
lablink ablation-by-split --results-dir results/dictionary_apply/ablation
```

The test protocol (lists, model, the three prompts, the 0.4 threshold, the main
result) is written in `tools/dictionary/score_prompt_runs.py` and was committed
before any test item was scored. The test numbers are spent: nothing in these
steps is tuned on them. The dictionary, the learned reranker, the prompts and the
threshold were developed on dev items only. In `ablation_by_split.tsv` read the
dev and test rows: a keep-first run's `all` row mixes the fold-wise dev threshold
with the fixed test one.

## Repository layout

```
src/lablink/      package: one module per pipeline stage (see docstrings)
tests/            pytest, offline by default (`pytest -m network` for live checks)
data/raw/         inputs (ignored by git)        data/processed/  catalog, indexes (ignored)
results/          metrics, error tables, figures (ignored; copied into the report)
docs/proposal/    the approved proposal          docs/milestones.md  timeline + status
AI_USAGE.md       documented AI assistance (course requirement)
```

## Reproducibility and oversight

Row counts and coverage are computed by code and written to `results/`;
numbers in the report are copied from those files. The LLM stage is
structurally prevented from inventing codes: it can only return one of the
retrieved candidates or `ABSTAIN` (`lablink.adjudicate.enforce_candidate_set`,
unit-tested). Every stage emits the same candidate table schema so the
ablation compares like with like.

## Contributions

Filled in at submission; see the proposal for planned roles.
