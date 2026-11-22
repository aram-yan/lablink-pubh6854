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
   -> adjudicate  LLM chooses among the retrieved candidates only, or abstains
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
lablink ablation                    # every results/metrics_*.json as one recall@k table -> results/ablation.tsv
lablink split                       # fixed dev/test split of the scorable items -> tools/evaluation/split.json (committed)
lablink ablation-by-split           # recall@k on dev and test for every results/candidates_*.parquet
                                    # -> results/ablation_by_split.tsv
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
