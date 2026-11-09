# AI usage

Running log of generative-AI assistance on LabLink, kept to the course
standard: which model, what was generated versus written by us, the exact
errors we hit, what we asked, and how each fix was verified. Entries are
appended as work happens, newest last.

**Models used so far:** Claude (Claude Fable 5.1, Anthropic) via Claude Code,
for scaffolding and code drafting; Claude Opus 5.5 via Claude Code from
2026-11-03 (labelling tool). The pipeline's own LLM stage
(`src/lablink/adjudicate.py`) is a separate, in-product use and is evaluated
in the ablation study, not here.

## 2026-11-01: project scaffold (Aram)

**AI-generated:** the repository skeleton (`environment.yml`, `pyproject.toml`,
`.gitignore`, `CLAUDE.md`), the module stubs with signatures and docstrings,
and first implementations of `normalize.py`, `data.py`, `catalog.py`,
`evaluate.py`, `db.py`, `cli.py` with their tests.

**Checked before accepting:**

- The data URLs. The proposal said the gold file lives in `mimic-code`; the
  first two guessed paths (`mimic-iv/concepts/`) returned HTTP 404. We
  listed the repository tree and found it at `mimic-iv/mapping/d_labitems_to_loinc.csv`.
  Both public files were downloaded and their headers inspected; the gold
  file's itemid column is literally named `itemid (omop_source_code)`, which
  `data.load_gold` handles explicitly.
- Gold coverage, computed from the downloaded files rather than assumed:
  1,373 of 1,622 demo items have a LOINC code, 28 are absent from the gold
  file, the remaining 221 are listed without a code. This closes the
  proposal's first risk (coverage) and is pinned in a `network`-marked test.
- The conda environment: a `--dry-run` solve on win-64 succeeded
  (python 3.12, pandas 3.1, pytorch 2.14 cpu, faiss 1.14, duckdb 2.0,
  anthropic 2.3) before `environment.yml` was written.
- Unit tests and `ruff` were run on the scaffold. The first run failed two
  tests in `tests/test_evaluate.py` with:

  ```text
  KeyError: 'query_idx'
  ```

  Meaning: `evaluate._hit_queries` built the gold table with
  `Series.reset_index()`, but the gold Series has an unnamed index, so the
  column came out as `index` and the merge on `query_idx` had nothing to
  join on. Fix: name the axis first (`.rename_axis("query_idx")`). Verified
  by rerunning: 13 passed, 1 skipped (duckdb absent in the stand-in env),
  1 network test deselected; `ruff check src tests` clean.
- `lablink fetch` and `lablink coverage` were run end to end against the
  live URLs and reproduced the coverage numbers above.

**Rejected / changed:** the draft used `assert` for input validation in
library code; changed to `raise ValueError` so checks survive `python -O`.
Snakemake was left out of the environment because bioconda has no Windows
builds; it remains a stretch goal to be run from WSL if attempted.

## 2026-11-01: checking the LOINC download against the catalog code (Aram)

**Ask:** confirm `data/raw/Loinc_2.83.zip` is the right file for
`lablink build-catalog`.

**Found:** it is the full LOINC 2.83 release (95 files, 1.06 GB
uncompressed) and contains `LoincTable/Loinc.csv` with all 12 columns the
code needs. But the release holds a second file with the same name,
`AccessoryFiles/PanelsAndForms/Loinc.csv`, and the AI-drafted
`read_loinc_table` picked whichever `*loinc.csv` came first in the zip
listing, which was the accessory copy. The two files are the same size
(84,205,426 bytes) and header in this release, so the counts were unaffected,
but the selection was by luck.

**Fix and verification:** added `catalog.find_loinc_member`, which requires
the `LoincTable/` folder and raises if the choice is ambiguous, plus
`tests/test_catalog.py` with a two-member zip fixture that fails under the old
behaviour. Re-read the real zip through the fixed function: member
`LoincTable/Loinc.csv`, 112,405 rows, CLASSTYPE 1 = 69,651, of which 62,148
are ACTIVE and form the catalog. 17 tests pass, ruff clean. The zip is kept
intact in `data/raw/` (ignored by git); nothing is extracted because the
code reads straight from the archive.

## 2026-11-01: retrieval stage (Aram)

**Prompt / ask:** implement `Retriever.build/load/search` with
all-MiniLM-L6-v2 and a FAISS `IndexFlatIP` over L2-normalised embeddings, add
`lablink retrieve`, keep the unit tests offline, one commit per step.

**AI-generated:** `src/lablink/retrieve.py` (the `Retriever` class and
`build_or_load`), the `retrieve` command in `cli.py`, `data.gold_series`
(gold code aligned to query position, the Series `evaluate.precision_at_k`
expects), and `tests/test_retrieve.py`. The tests use a hashed bag-of-words
`BagOfWordsEncoder` with the same `.encode()` surface as a
SentenceTransformer, so the FAISS path is exercised for real while no model
is downloaded; the one test that loads the real model is marked `network`.
An end-to-end test drives the CLI through click's `CliRunner` on a 3-item,
5-code fixture and checks the parquet and JSON outputs.

**Checked before accepting:** the design invariant that `search()` can only
return codes that exist in the catalog holds by construction (codes are
looked up by FAISS row index); `k` larger than the catalog is clamped rather
than padded with FAISS's `-1` sentinel; `load()` refuses an index whose
vector count differs from the catalog, so a stale `retrieval.faiss` cannot
be silently reused after the catalog changes.

**Error quoted:** the first real run of `lablink retrieve` failed with

```text
  File ".../src/lablink/normalize.py", line 53, in normalize_label
    text = label.lower().strip()
           ^^^^^^^^^^^
AttributeError: 'float' object has no attribute 'lower'
```

**What it meant:** three rows of `d_labitems` (itemids 51771, 51955, 52374)
have an empty label, which pandas reads as `NaN`, a float. `normalize_label`
guarded against `None` only, and `build_query`'s `if fluid:` test would have
let a `NaN` fluid through as the literal text "nan". Fix: a `_is_missing`
helper that treats `None`, `NaN` and blank strings alike, used for label,
fluid and category, with two new tests in `tests/test_normalize.py`.
Verified by rerunning the full suite (31 passed, 2 network tests
deselected, `ruff check src tests` clean) and rerunning the command.

**Real run (retrieval only, first ablation row):** `lablink retrieve` on the
LOINC 2.83 catalog downloaded all-MiniLM-L6-v2 once (HuggingFace cache,
with Windows symlink warnings that are harmless), encoded the catalog in
about three and a half minutes on CPU, saved `data/processed/retrieval.faiss`
(ignored by git) and wrote `results/candidates_retrieval.parquet` and
`results/metrics_retrieval.json`. Values copied from that JSON, not typed
from memory: 62,148 catalog codes, 1,622 queries,
1,373 scorable, precision@1 = 0.219,
precision@5 = 0.489, precision@20 = 0.682.
The gap between @1 and @20 is the headroom the reranker and the LLM
adjudicator are meant to close.

**Tooling mistakes caught:** two AI edits rewrote whole files with Windows
line endings (`cli.py`, `README.md`, `docs/milestones.md` are LF in the
repo), which showed up as every-line diffs in `git diff --stat`. The files
were converted back and the two affected local, unpushed commits were
recreated so the history shows only the real changes.

## 2026-11-01: raising retrieval recall before the reranker (Aram)

**Prompt / ask:** diagnose why gold codes are missed, add an `lablink
errors` command, put LOINC synonyms (RELATEDNAMES2) into the catalog text,
map MIMIC fluids to LOINC specimen words, report recall@k with k = 50, and
show before/after numbers from the metrics files.

**Diagnosis checked against the data first:** before any change, the recall
ceiling was recomputed from `data/processed/loinc_catalog.parquet`, the gold
file and the full LOINC 2.83 table rather than taken from the prompt. The
numbers matched the prompt's diagnosis and are now written by
`lablink errors` to `results/recall_ceiling.json`: of the scorable items,
the gold codes absent from the catalog are either active but not lab class
(CLASSTYPE 2 or 3), DISCOURAGED or DEPRECATED, or missing from the 2.83
release entirely. Those cannot be retrieved by design (the catalog keeps
active lab-class codes only) and set the ceiling for every later stage.

**AI-generated:** `evaluate.gold_rank`, `evaluate.recall_ceiling` and
`evaluate.error_report` (new functions; `precision_at_k` and `error_table`
are untouched and still used underneath), the `errors` command,
`catalog.make_catalog_text` with its separator-aware truncation,
`normalize.FLUID_TO_SPECIMEN` / `specimen_words`, and the recall keys in the
`retrieve` metrics. Tests: `tests/test_errors.py` (helpers plus an offline
`CliRunner` run of the command on a 4-item fixture with a one-row Loinc.csv),
truncation tests in `tests/test_catalog.py`, fluid-mapping tests in
`tests/test_normalize.py`, and the updated metric keys in
`tests/test_retrieve.py`.

**Error quoted:** the only failure this round was a lint error on the new
command:

```text
E501 Line too long (101 > 100)
   --> src\lablink\cli.py:155:101
```

**What it meant:** a click option's help string ran one character past the
project's 100-column limit. Fixed by shortening the help text; `ruff check
src tests` clean afterwards.

**Verification of each change:** pytest after every step (35, 37 and 39
passing, 2 network tests deselected); `lablink errors` run on the saved v1
candidates (`results/errors_retrieval_v1.tsv`) and the output read by eye,
which confirmed the two miss patterns in the prompt (synonyms and
"Blood" vs "Serum or Plasma") and that many gold codes sat at ranks 6-15,
just outside the top 5. The rebuilt catalog was spot-checked for the three
synonym pairs named in the prompt: the catalog text for Urate now contains
"Uric acid", Leukocytes contains "WBC", and Thyrotropin contains "TSH".
Catalog text lengths were checked to respect the 400-character cap.

**Design choices to be aware of:** PROPERTY was dropped from the catalog
text in favour of the synonym list, following the prompt's column list. The
fluid map is a small explicit dict (ten MIMIC values); the placeholder fluid
codes "Q" and "I" (flow-cytometry parameters and one DNA item) pass through
unmapped. The old candidates were saved as
`results/candidates_retrieval_v1.parquet` alongside the v1 metrics so the
error analysis of the first run stays reproducible.

**Outcome (values copied from `results/metrics_retrieval_v1.json` and
`results/metrics_retrieval.json`):** same 1,373 scorable items and 62,148
catalog codes in both runs. recall@1 0.219 -> 0.225, recall@5 0.489 -> 0.510,
recall@20 0.682 -> 0.720; recall@50 is 0.790 and is new (v1 stopped at 20).
The ceiling from `results/recall_ceiling.json` is 0.975, so the reranker
starts from a candidate list that contains the gold code for 79% of items
and can at best reach 97.5%. The v2 index rebuild took about 18.5 minutes on
CPU versus 3.5 for v1 because the synonym text is roughly four times longer;
`lablink errors` on the v2 candidates shows the number of gold codes never
retrieved fell from 437 to 288 (`results/errors_retrieval_v1.tsv` vs
`results/errors_retrieval.tsv`). Per-item check of the three synonym pairs
named in the prompt, computed with `evaluate.gold_rank` on both candidate
files: "Uric Acid" (Blood) went from never retrieved to rank 1 and
"Thyroid Stimulating Hormone" to rank 21, but the three "White Blood Cells"
(Blood) items are still not retrieved within 50 even though the catalog text
for 6690-2 now contains "WBC". The change also shuffles items both ways: 130
items entered the top 20 and 78 left it, so the net gain understates the
churn a reranker will see. Honest caveat for the ablation: the v1 -> v2
change bundles three edits (synonyms, fluid mapping, k = 50); recall@1/5/20
are comparable across the two runs, recall@50 is not, and the individual
contributions were not separated.

**Rejected suggestions:** none this round.

## 2026-11-01: reranking stage, confidence margin and ablation table (Aram)

**Prompt / ask:** implement `rerank.rerank` with
cross-encoder/ms-marco-MiniLM-L-6-v2 over the 50 retrieved candidates, keep
`CANDIDATE_COLUMNS` plus `retrieval_rank` / `retrieval_score`, inject the
scorer for offline tests; add `lablink rerank` (recall@k, pairs scored,
wall-clock), a per-item `margin` confidence table, `lablink errors --stage
rerank`, and `lablink ablation` collecting every `results/metrics_*.json`.

**Diagnosis checked first:** `evaluate.gold_rank` on the v2 candidates gave
the same split the prompt quoted (gold at rank 1, 2-5, 6-50, beyond 50), so
the 6-50 band is the population the reranker can move.

**AI-generated:** `src/lablink/rerank.py` (`rerank`, `load_scorer`,
`confidence_table`), the `rerank` and `ablation` commands plus the
`--stage` resolution in `errors`, two small shared helpers in `cli.py`
(`_load_items_and_queries`, `_recall_metrics`) that `retrieve`, `rerank` and
`errors` now use instead of three copies of the same loading code, and the
tests in `tests/test_rerank.py`, `tests/test_ablation.py` and
`tests/test_errors.py`. The stand-in scorer counts shared tokens between query
and catalog text, so the expected order in each test is obvious and nothing
is downloaded; the real cross-encoder test is `network`-marked.

**Design invariant kept:** the reranker can only reorder; it raises if a
candidate code is missing from the catalog and a test asserts that the set of
codes per query is identical before and after. Ties keep the retrieval order
(stable sort on retrieval_rank).

**Errors quoted:**

1. First run of the new reranker tests:

   ```text
   FAILED tests/test_rerank.py::test_rerank_breaks_ties_by_retrieval_rank
   E       AssertionError: assert (['4-4', '2-2'] == ['4-4', '2-2']
   E         Use -v to get more diff and [1.0, 1.0] == [0.0, 0.0]
   ```

   **What it meant:** the test fixture was wrong, not the code. The query
   "nothing in common" shares the token "in" with both catalog texts
   ("Potassium in Serum", "Glucose in Urine"), so the stand-in scorer gave
   both a score of 1, not 0. The tie-order assertion itself held. Fix: a
   query with no shared tokens ("zzz qqq"). Verified by rerunning the suite.

2. Lint on the confidence summary line in `cli.py`:

   ```text
   E501 Line too long (113 > 100)
   ```

   Fix: compute the two medians into named variables before the f-string.

**Verification of each step:** pytest after every step (45, 46, 48, 49 and
51 passing, 3 network tests deselected), `ruff check src tests` clean,
`lablink rerank --help` and the offline `CliRunner` runs of `rerank`,
`errors --stage` and `ablation` on tmp fixtures, including the
"no candidate table for that stage" error path.

**Outcome (values copied from `results/ablation.tsv`,
`results/metrics_rerank.json` and `results/rerank_movement.json`):** the
real run scored 81,100 pairs in 1,512.5 s (about 25 minutes on the CPU
laptop, batch size 64). Ablation rows, recall@1 / @5 / @20 / @50:
retrieval v1 0.219 / 0.489 / 0.682 / -, retrieval v2 0.225 / 0.510 / 0.720 /
0.790, rerank 0.277 / 0.582 / 0.755 / 0.790. recall@50 is identical for
retrieval v2 and rerank, as it must be for a stage that only reorders.
Movement, computed with `evaluate.gold_rank` on both candidate files and
saved to `results/rerank_movement.json`: of the 385 items whose gold sat at
rank 6-50 after retrieval, 57 moved into the top 1, 178 into the top 5 and
347 into the top 20. The reranker also demoted 107 items that retrieval had
right at rank 1, so the net top-1 gain is 72 items; the 288 beyond-50 misses
are untouched. Confidence: the median top1 - top2 margin is 0.304 for correct
top-1s and 0.198 for wrong ones (`results/confidence_rerank.tsv`), so the
margin carries signal for the review threshold but the distributions overlap;
the threshold should be read off that file, not set by feel. The ablation
table is sorted by pipeline stage, with versioned runs before the current
one; the v1 row reads its `precision_at_k` keys as recall@k because the two
are the same number with one gold code per item.

## 2026-11-03: labelling artifact for issue #1, export-queue and annotations check (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** replace the emailed-file hand-off in issue #1 with a web
labelling tool published as a private claude.ai artifact with a shared
database: `lablink export-queue` (one JSON record per retrieval miss with the
reranked top 5), a single-file page in `tools/labeling/` (category keys 1-7,
note, filters, progress bar, TSV download, a 50-item calibration set for an
agreement check), `lablink annotations check`, the URL and the sync step in
`CLAUDE.md` and `docs/milestones.md`, and issue #1 rewritten to point at the
artifact. Show the page with three real rows before publishing.

**AI-generated:** `src/lablink/labeling.py` (`build_queue`,
`calibration_sample`), `src/lablink/annotations.py` (`check_labels`,
`check_calibration`, `category_counts`, `cohen_kappa`, `agreement`), the
`export-queue` and `annotations check` commands, `tests/test_labeling.py`,
`tests/test_annotations.py`, `tools/labeling/index.html` and its README, the
"Labelling tool" section of `CLAUDE.md`, and the new text of issue #1.
`retrieve.py`, `rerank.py` and `evaluate.py` were not changed.

**Changed from the ask (found while building; Aram accepted them after the
preview):**

- With doc id = itemid only one label per item can exist, so the second
  reviewer's calibration answer would overwrite the first and no agreement
  could be computed. Calibration answers go to a second collection keyed
  `<itemid>--<reviewer>` and sync to `annotations/error_labels_calibration.tsv`,
  which `annotations check` reads for the agreement rate and Cohen's kappa.
- The artifact viewer only saves files with allowlisted extensions and `.tsv`
  is not one, so "Download TSV" saves `error_labels_retrieval.tsv.txt` (TSV
  content, to be renamed), and a "Copy TSV" button was added.
- Queue records also carry `query_idx`, `top1_retrieval` and
  `top1_retrieval_name`, so the page can rebuild the columns of
  `results/errors_retrieval.tsv` exactly in its TSV export.
- The platform advises storing only opaque viewer ids, never names. The TSV
  needs a readable `reviewer` column, so the page stores the name (from the
  claude.ai profile when available, otherwise typed once) next to the id.
- The sync commit into `annotations/` goes through the `error-taxonomy`
  branch and Isabel's pull request, because `CLAUDE.md` routes changes across
  the ownership line through a PR.

**Errors quoted:**

1. Inspecting the rerank candidates through conda:

   ```text
   NotImplementedError: Support for scripts where arguments contain newlines not implemented.
   ```

   **What it meant:** `conda run` on Windows cannot pass a multi-line
   `python -c` argument. Fix: write the snippet to a file and run the file.

2. Lint on the calibration check:

   ```text
   E501 Line too long (101 > 100)
      --> src\lablink\annotations.py:98:101
   ```

   Fix: split the call over three lines; `ruff check src tests` clean.

3. The first preview showed `Not labelled yetnull` in the decision panel:
   `replaceChildren` turns a `null` argument into the text "null". Fix:
   filter the empty part out first. Found on the screenshot, not by a test.

**Tooling mistake caught:** a scripted text replacement in `cli.py` matched
nothing and changed nothing; it showed up because the rewritten queue file
kept its old size. Redone as an exact edit and the file size checked again.

**Checked before accepting:**

- pytest after each step (55, then 63 passed; 3 network tests deselected),
  `ruff check src tests` clean.
- Real `lablink export-queue` run: 673 records, the same count as issue #1;
  50 calibration items over the 17 non-empty fluid x gold_in_catalog strata,
  each stratum with at least one item. The queue stays in `results/`
  (git-ignored) because it holds LOINC long names.
- `lablink annotations check` on an unlabelled copy of the 673 real rows:
  passes, 0 labelled, every category listed with n = 0.
- The page, in a local preview with three real rows (itemids 50802, 50826,
  51058) and an in-memory stand-in for the database, at desktop width and at
  375 px, light and dark: pressing 3 saved the label and moved on; no
  horizontal scroll; no console errors. Two fixes came from the phone view:
  category buttons in one column, and the header pinned only on wide screens.
- After publishing: the page, the queue and the calibration file are served;
  a probe label written to the `labels` collection read back at Contributor
  level and was then deleted.
- Not verified: a save from Isabel's own account, which depends on the
  invitation level the share menu offers.

**Rejected suggestions:** none this round.

## 2026-11-09: rare-word (BM25) retrieval fused with the dense candidates (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** Aram observed that a rare word such as "tidal" should count
for more than a common one such as "volume", and neither retrieval stage uses
word rarity computed from the catalog. Add a lexical retriever over
`catalog_text`, fuse it with the existing dense candidates by reciprocal rank
fusion, and report it as a separate ablation row, without changing
`retrieve.py`, `rerank.py`, `evaluate.py` or the files behind Isabel's
673-item labelling queue.

**AI-generated:** `src/lablink/lexical.py` (`tokenize`, `BM25Index`,
`reciprocal_rank_fusion`), `tests/test_lexical.py` (19 tests on made-up
catalogs), the `lablink hybrid` command, and `hybrid` in `_STAGE_ORDER`.

**Design choices to be aware of:**

- k1 = 1.5, b = 0.75 and RRF c = 60 are the usual published defaults, untuned
  and deliberately not CLI options: the 1,373 scorable items are the only
  labelled data, so fitting these to them would inflate the row.
- A score tie goes to the dense list. Rank 1 in only one list scores the same
  from either list, so this choice can decide a top-1 result.
- Fusion cuts the union of two 50-item lists back to 50, so a dense hit low in
  its list can be pushed out; that is where the losses below come from.
- Plain word tokens, no stemming or stop list; numpy only, no new dependency.

**Errors quoted:** none this round. Worth knowing for worktrees: the conda
env's editable install points at the main checkout, so the worktree's code runs
only with `PYTHONPATH` set to its `src`. Checked by printing `lablink.__file__`
before the first run.

**Checked before accepting:**

- pytest 82 passed, 3 network tests deselected; `ruff check src tests` clean.
- A BM25 score and the RRF sums are asserted against hand-computed values.
- Real run on 62,148 catalog rows and 1,622 queries: recall@1/5/20/50 recounted
  from the parquet files by a separate script, not through `_recall_metrics`,
  matched `results/metrics_hybrid.json`; schema, no repeated code per query,
  every code in the catalog, ranks contiguous, 50 candidates for every query.
- A rerun under a different `PYTHONHASHSEED` produced an identical table.
- SHA-256 of `candidates_retrieval.parquet`, `errors_retrieval.tsv`,
  `labeling_queue.json`, `candidates_rerank.parquet` and the two existing
  metrics files were the same before and after; the existing `ablation.tsv`
  rows did not change.

**Outcome (values copied from `results/ablation.tsv`):**

| run | recall@1 | recall@5 | recall@20 | recall@50 |
|---|---|---|---|---|
| retrieval | 0.225 | 0.510 | 0.720 | 0.790 |
| hybrid | 0.266 | 0.570 | 0.793 | 0.839 |
| rerank | 0.277 | 0.582 | 0.755 | 0.790 |
| rerank_hybrid | 0.288 | 0.593 | 0.792 | 0.839 |

Hybrid beats dense-only at every cutoff, but is not a pure gain: against dense,
147 items were gained and 65 lost at top 5, and 89 gained and 22 lost at top 50
(counts from the separate script, from the parquet files). Rerank over the dense
list still leads hybrid alone at 1 and 5; it reorders the dense top 50 and
cannot add codes, so its recall@50 equals retrieval's.
Not a held-out result: the idea came from looking at errors on these same items.

**Follow-up run, `rerank_hybrid`:** the existing cross-encoder over the hybrid
candidates (`lablink rerank --candidates results/candidates_hybrid.parquet`, no
code change, its own `*_rerank_hybrid*` output files). It is the best row at 1
and 5, and level with hybrid at 20. Its recall@50 equals hybrid's because the
reranker only reorders; the 81,100 (query, code) pairs were checked to be the
same set. Against rerank over the dense list, 21 items were gained and 6 lost
at top 1, and 40 gained and 25 lost at top 5 (separate script, parquet files).
Recall recounted outside `_recall_metrics` matched the metrics file at every
cutoff. SHA-256 of the 16 earlier files in `results/` other than the rewritten
`ablation.tsv` were the same before and after. Its `seconds` (2678.5) includes
about 7.5 minutes of PC sleep and a slow spell after waking, so it is not
comparable with rerank's 1512.5.

**Rejected suggestions:** TF-IDF (BM25 adds term saturation and length
normalisation for almost no extra code), a scipy sparse matrix (a numpy inverted
index needs no package that `environment.yml` does not name directly), and
k1 / b / c as CLI options (they would invite tuning on the evaluation items).

## Template for new entries

```
## YYYY-MM-DD: <what> (<who>)
**Prompt / ask:** ...
**Error quoted (if any):** ```text ... ```
**What the AI said it meant:** ...
**Fix applied and how verified:** ...
**Rejected suggestions:** ...
```
