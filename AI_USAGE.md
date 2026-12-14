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

# Aram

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

## 2026-11-09: making the labelling page clear for Isabel (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** "it is not clear what Isa should do here. create a more
intuitive interface, make her work ad choices better visible".

**AI-generated:** a rewrite of `tools/labeling/index.html`, republished to the
same artifact URL. New: a guide on first visit, three steps with progress
(calibration, all tests, finish), plain-language reasons with examples taken
from issue #1, a side-by-side comparison of the hospital record, the correct
code and the system's first guess, a confirmation bar with Undo, the last
answers, and a "My answers" view with counts per reason where any answer can
be changed. The saved format did not change (collections, doc ids, fields and
category codes), so the sync step and `lablink annotations check` still apply.

**Design choices to be aware of:**

- The comparison uses the first search's top pick, not the reranked one,
  because these 673 items are first-search misses and the exported TSV's
  `top1` is that pick. For 178 of them re-ranking already has the correct code
  in its top 5, so a reranked column would often show no difference at all.
  The reranked top 5 is still shown underneath.
- The comparison marks only where the guess differs from the correct code. It
  does not suggest a reason, so Isabel's labels stay independent of any rule.
  The one hint is on `not_in_catalog`, which issue #1 defines by that flag.
- The step 1 answers are not copied into the main labels automatically. In
  step 2 those tests show the step 1 answer with a "Keep this answer" button.

**Problems found and fixed:**

1. The first pattern for splitting LOINC long names into what is measured,
   reported as, sample and method cut names in the wrong place: on the real
   queue, "Base excess in Blood by calculation" came out with analyte "Base",
   and "Cholesterol in HDL [Mass/volume] in Serum or Plasma" with the whole
   tail as the sample. Rewritten, then checked by script over all 2,926
   distinct names in the queue: no word lost in any of them.
2. Reading the live store showed a reviewer name in Armenian script. The
   calibration doc id used a Latin-only slug, which is empty for such a name,
   so any two such reviewers would have shared one key and overwritten each
   other. The viewer's opaque id is now the fallback. The store had no
   calibration documents yet, so nothing needed migrating.
3. A live update redrew the Undo button, so a click could land on a button
   that had just been replaced. It now redraws only when its content changes.
4. At phone width the save confirmation was out of sight after the page moved
   to the next test, so it became a floating bar. Mid-word line breaks in the
   step names and the comparison were also fixed.

**Checked before accepting:** a local preview with six real queue rows and an
in-memory stand-in for the database, at desktop width and 375 px, light and
dark: guide, starting a step, answering by key, Undo, a finished step, changing
an answer under "My answers", "Keep this answer" in step 2, the Finish page; no
horizontal scroll, no console errors. After republishing: version 2 is live with
the same capabilities and files, and the two labels already in the store are
intact.

**Not verified:** a save on the live page, or Isabel's own view of it. The
artifact was still readable only by its owner at republish.

**Rejected suggestions:** none this round.

## 2026-11-09: AI graders on the 50 calibration tests, as a pilot (Aram)

**Model:** Claude Fable 5.1 via Claude Code (three independent subagents).

**Prompt / ask:** while waiting for Isabel's labels, have subagents "behave
like a human and grade each mislabeling", to test the error categories early
and get a rough breakdown of reasons. Done as a 50-test pilot, not all 673.

**Setup:** three graders, each with its own shuffled copy of the 50
calibration tests holding exactly what the labelling page shows (hospital
name, sample, category, the query text, gold code and name, the catalog flag,
retrieval's first guess, the two gold ranks, the reranked top 5) plus the
category definitions from issue #1. No other files, no web, no commands.
Scored with `lablink.annotations.agreement`, the same code that will score
Isabel against Aram.

**Outcome (from `results/ai_grading_pilot/pilot_report.txt`):** all 150
grades validate; pairwise agreement 0.94 / 0.92 / 0.86, Cohen's kappa
0.92 / 0.90 / 0.82; 43 of 50 unanimous, none with three different answers.
Majority categories: axis 17, synonym 11, not_in_catalog 8, specimen 7,
gold_doubtful 5, cryptic 2, unclear 0. All 8 flagged items got
`not_in_catalog` from every grader. Agreement between copies of one model
overstates what two people would reach, and these grades are not ground
truth: they stay in `results/` (git-ignored), never in `annotations/` or the
labelling store, and Isabel does not see them until she has finished.

**Claims checked:** a grader called the missing LD code 2532-0 a "catalog
filter bug". loinc.org lists 2532-0 as DISCOURAGED with Map-To 14804-9 and
14805-6, so the filter is right; but the system's first guess for the LD
items is exactly such a successor code and is scored as a miss. Worth
following up as an evaluation question (see the pilot report). Not checked:
the graders' reading of individual gold codes (anti-microsomal antibody,
Metas#, hypersegmented neutrophils); those are for Isabel's `gold_doubtful`
notes and a look at the gold file.

**Rejected / kept apart:** the graders' suggestions to add categories
(abbreviation, retrieval noise, query-construction artefact, Map-To
successor) were not applied; they are recorded for the category discussion
before Isabel starts, not acted on by AI.

## 2026-11-09: AI graders on all 673 retrieval misses (Aram)

**Model:** Claude Opus 5.5 at high effort, 42 independent subagents (three
graders x 14 packs of up to 50 tests), orchestrated from Claude Code.

**Prompt / ask:** "do all 673, but deploy agents on Opus 5.5 High", after
the 50-test pilot above. Same setup as the pilot: each grader saw only what
the labelling page shows plus the issue #1 definitions; no other files, no
web, no commands; every pack shuffled differently per grader.

**Outcome (from `results/ai_grading_all/report.txt`):** 2,019 grades, each
grader covering every queue item exactly once (one grader skipped one test
in its first pass and was asked to fill it in). Pairwise agreement
0.905 / 0.908 / 0.938, Cohen's kappa 0.875 / 0.879 / 0.918; 591 of 673
unanimous, 78 with a two-of-three majority, 4 with three different answers.
Majority categories: axis 240 (36%), synonym 188 (28%), specimen 87 (13%),
cryptic 69 (10%), gold_doubtful 50 (7%), not_in_catalog 35 (5%), unclear 0.
Every flagged item got `not_in_catalog` from every grader (105 of 105).
By where the correct code sits after reranking: axis misses are mostly
already within reach (115 of 240 in the reranked top 5, 106 at rank 6-50,
20 never retrieved), while synonym (116 of 188) and cryptic (47 of 69)
misses are mostly never retrieved at all.

**Limits, stated for the report:** agreement between copies of one model
overstates what two people would reach; these grades are model output, not
ground truth, and live in `results/` (git-ignored), never in `annotations/`
or the labelling store; Isabel does not see them until she has finished.
The 50 `gold_doubtful` majority calls and the graders' claims about MIMIC
or LOINC conventions were not checked against the gold file or LOINC
beyond the 2532-0 check in the pilot entry.

**What the graders asked for, 119 NEW: notes grouped by theme:** crowding
by near-duplicate codes (43), unexpanded abbreviations and truncations (22),
look-alike tokens such as CD13 vs CD138 (19), underspecified labels (13),
typos in the hospital label (8), normaliser or query-expansion harm (5).
None of these was acted on; they are input to the category discussion with
Isabel and to the retrieval work, not changes made by AI.

**Rejected suggestions:** none; nothing in the codebase was changed.

## 2026-11-09: Fixed dev / test split and recall by split (Aram)

**Model:** Claude Fable 5.1 in Claude Code, in a side session started from
the main session.

**Prompt / ask:** add a fixed, roughly 30% held-out test split of the 1,373
scorable items, stratified by fluid and category with a fixed seed, in the
style of `calibration_sample`; report recall@1/5/20/50 per run for dev and
test from the existing `results/candidates_<run>.parquet` files without
changing `evaluate.py` (Isabel's); offline tests; a working rule in
`CLAUDE.md`. Must not touch the candidate tables, `errors_retrieval.tsv` or
`labeling_queue.json`.

**What was produced:** `src/lablink/split.py` (`make_split`, `read_split`,
`gold_by_part`, `stratum_table`), `lablink split` and
`lablink ablation-by-split` in `cli.py`, `tools/evaluation/split.json`
(961 dev / 412 test itemids, committed), `tests/test_split.py` (7 tests),
`results/ablation_by_split.tsv` (git-ignored). The split restricts the gold
Series on the caller's side; `evaluate.py` is unchanged.

**Error quoted (test, not the command):**
```text
assert [nan, nan, nan] == approx([0.666....0 ± 1.0e-06])
```
**What the AI said it meant:** `_recall_metrics` only reports cutoffs the
candidate table is deep enough for (the same reason `retrieval_v1`, k=20,
has no recall@50 in `ablation.tsv`); the test's fake table was only 3
deep, so recall@5 was rightly absent. The fix was to the test (pad one
query to rank 5), not to the command.

**Corrected:** the first draft wrote the absolute path of the data folder
into the committed `split.json`; replaced by a plain description so the
committed file carries no machine path.

**Fix applied and how verified:** `pytest` 70 passed, 3 network tests
deselected; `ruff check src tests` clean. The `all` rows of
`ablation_by_split.tsv` equal `ablation.tsv` to every printed digit (same
candidate tables, same metric). md5 sums of `candidates_*.parquet`,
`errors_retrieval.tsv` and `labeling_queue.json` in the main checkout were
unchanged after the run.

**Rejected suggestions:** none. Caveat recorded in `CLAUDE.md` and the
README: retrieval v2, rerank and the BM25 hybrid were developed while
looking at every item, so their test rows are not a clean held-out
estimate; only stages built after the split are.

## 2026-11-09: LLM adjudication stage, `lablink adjudicate` (Aram)
**Prompt / ask:** Claude Code (Claude Fable 5.1, then 5.2) was asked to
implement the `adjudicate()` stub: show the model about 20 candidates with
long common names plus the item's label, fluid and category, keep the
invariant that it can only return a listed code or ABSTAIN, add a CLI
command that writes recall@1, abstention rate and precision on answered
items, and test it offline with a fake client. Before the code was written
Aram asked whether a local model could do this stage, or a stronger model
during development.

**What was kept:** `src/lablink/adjudicate.py` (prompt, strict JSON parsing,
`enforce_candidate_set` on every answer, an `outcome` per item:
chosen / abstain / out_of_set / unparsed / refusal / truncated / error),
the `lablink adjudicate` command with `--sample`, `--run`, `--model`,
`--effort`, and `--split` / `--part` so prompt work stays on dev items once
the held-out split from the sibling branch is merged, and
`tests/test_adjudicate.py` (fake client, no network; one real-API test
marked `network`). The answer to the local-model question was kept as
advice: stay on the Anthropic API because a full run is a few dollars and a
CPU-only local model would take hours per prompt variant and is weaker on
near-duplicate codes; tune the prompt on a small dev sample with the
default model and compare models as separate ablation runs afterwards.

**Error quoted:**
```text
AuthenticationError: Error code: 401 - {'type': 'error', 'error': {'type':
'authentication_error', 'message': 'invalid x-api-key'}, ...}
```
**What the AI said it meant:** the key stored in the Windows user
environment variable `ANTHROPIC_API_KEY` is not accepted by the API
(revoked, mistyped or from another workspace). All 25 sample calls failed
this way, no tokens were billed, and the first version of the code turned
each failure into an abstention and still wrote a metrics file.

**Fix applied and how verified:** request rejections (HTTP 400, 401, 403,
404) now raise `AdjudicationError` and stop the run; only per-call failures
(rate limit after retries, server error, dropped connection) become an
`error` abstention. Checked by
`test_adjudicate_stops_when_the_api_rejects_the_request_itself`. The two
junk sample files were deleted from `results/`. `pytest` (81 passed) and
`ruff check src tests` are clean. The 25-item sample has NOT been run
successfully yet, so there is no adjudication number to report; it needs a
valid key.

**Rejected suggestions:** the `claude-api` skill's default of Claude
Opus 5.5 (kept the stub's `claude-sonnet-5-5` as default, model is an
option); its server-side refusal `fallbacks` beta (a refusal on a lab label
is recorded as ABSTAIN instead, which keeps one plain `messages.create`
call that a fake client can stand in for); prompt caching (the system
prompt is below the minimum cacheable size); structured-output schemas
(plain JSON with strict parsing, so a malformed answer is visible as
`unparsed` instead of being repaired).

## 2026-11-10: API key from a git-ignored `.env` file (Aram)

**Tool:** Claude Code (Claude Fable 5.2).

**What was asked:** where to put the Anthropic key. The assistant first
suggested replacing the Windows user variable; Aram rejected that and asked
for a git-ignored `.env` file instead.

**What was kept:** `adjudicate.py` looks for `.env` in the working directory
or a parent and reads `ANTHROPIC_API_KEY` from it; without one it falls back
to the environment. The file wins over the environment, because the Windows
variable on this machine holds the rejected key and would otherwise shadow
it. A 401 now names where the key was read from. `.env.example` is the
committed template; `.env` was already in `.gitignore`.

**Rejected suggestions:** the Windows user variable (Aram's call); adding
`python-dotenv` as a dependency for one variable (a 12-line parser instead).

**Error met while testing:**

```
FAILED tests/test_adjudicate.py::test_adjudicate_stops_when_the_api_rejects_the_request_itself
tests\test_adjudicate.py:192: AssertionError
```

Asked what it meant before fixing: the fail-fast test had been passing by
timing. `ThreadPoolExecutor.map` queues every item up front, so after the
first rejection the worker could send a second item before the queue was
cancelled. Fixed with a `threading.Event` set on the first rejection and
checked before every call.

**How verified:** `pytest` three times in a row (83 passed, 4 deselected),
`ruff check src tests` clean.

**First real run (25 dev items, seed 6854, `claude-sonnet-5-5`, effort
medium, top 20 of `candidates_rerank_hybrid.parquet`):** numbers from
`results/metrics_adjudicate_sample25.json`: recall@1 0.44 against 0.24 for
the reranker on the same 25 items, abstention rate 0.28, precision when
answering 0.611 (11 of 18), gold shown in the top 20 for 0.80 of items;
outcomes 18 chosen, 7 abstain, none out of set or unparsed; 32,532 input and
5,987 output tokens. Read by hand: of the 5 items whose gold code was not
shown, the model abstained on 3 and picked a wrong code on 2; two items the
reranker had right at rank 1 were lost (one wrong pick, one abstention).
Several wrong picks chose the method-less code where the gold code names a
method, which is what the prompt asks for; that instruction is a candidate
for tuning on dev items. 25 items is too few to quote as a result; the
prompt was not changed after seeing them.

**Dev run (all 961 dev items, same settings, prompt unchanged, Aram's
go-ahead given first):** numbers from `results/metrics_adjudicate_dev.json`:
recall@1 0.510 against 0.290 for the reranker on the same items, abstention
rate 0.212 (204 items), precision when answering 0.647 (490 of 757), gold
shown in the top 20 for 0.800 of items; no out-of-set, unparsed, refused,
truncated or failed answers; 1,220,451 input and 208,091 output tokens in
537.5 s. A scratch breakdown (not a results file, so not for the report):
of the 192 items whose gold code was not shown the model abstained on 115
and picked a wrong code on 77; it gained 242 items over the reranker and
lost 31. The 412 test items were not run.

## 2026-11-10: LLM ranking in shrinking rounds, `lablink llm-rank` (Aram, branch `claude/llm-cascade`)

**Tool:** Claude Code (Claude Fable 5.2).

**What was asked:** Aram proposed a cascade of reranking (rerank, then
again on the top 100, then 90, and so on), with a much shorter prompt
("here's the lab test name, here are the candidates, rank them"), on a
separate branch.

**Corrected before building:** the assistant pointed out that the
cross-encoder scores each (item, candidate) pair on its own, so repeating it
on a shorter list gives the same order. A cascade only matters with a scorer
that reads the whole list. Aram chose the LLM in two rounds.

**What was kept:** `src/lablink/llm_rank.py` and `lablink llm-rank --shows
50,10`: round 1 ranks the top 50 and returns 10, round 2 ranks those 10. The
prompt is Aram's short form with no system prompt; the model answers with
list positions, so it can only reorder shown candidates. The assistant kept
fluid and category in brackets after the label (Aram's sketch had the name
only), because specimen decided many cases in the earlier dev run.

**Bug found on the 25-item trial:** `invalid_numbers: 50` in the metrics.
The model explained its ranking before giving it, and the parser read every
number in the answer, so the order came from the explanation. Fixed by
reading only the last line that holds a number and adding "no explanation"
to the prompt; checked by `test_parse_ranking_...` and a rerun with
`invalid_numbers: 0`. The two trial runs before the fix (recall@1 0.52 and
0.48) are discarded.

**Trial after the fix (25 dev items, seed 6854, `claude-sonnet-5-5`, effort
medium):** from `results/metrics_llm_cascade_sample25.json`: recall@1 0.60,
recall@5 0.76, against 0.24 and 0.56 for the reranker on the same items;
49,087 input and 10,320 output tokens. Too few items to quote.

**Dev run failed:** after 569 of 961 round-1 calls the API answered

```
BadRequestError: Error code: 400 - {'type': 'error', 'error': {'type':
'invalid_request_error', 'message': 'Your credit balance is too low to
access the Anthropic API. Please go to Plans & Billing to upgrade or
purchase credits.'}}
```

The run stopped as designed, but the 569 answers already paid for were held
in memory only and were lost. Fix: `AnswerCache` writes each answer to
`results/llm_cache_<run>.jsonl` as it arrives, keyed by model, effort,
system prompt and prompt, and a rerun asks only for what is missing. Checked
by `test_a_stopped_run_resumes_from_saved_answers_without_asking_again`.
`pytest` (91 passed, 4 deselected) and `ruff check src tests` clean. There
is no dev number for the cascade yet.

**Dev runs with `claude-haiku-5-5` (Aram's choice after credit was added;
961 dev items, effort medium, test items not run):**
`results/metrics_llm_cascade_haiku_dev.json`: recall@1 0.511, recall@5
0.777, recall@20 0.835, against 0.290, 0.604 and 0.800 for the reranker on
the same items; every call returned a usable ranking, no invalid numbers;
1,791,220 input and 902,165 output tokens.
`results/metrics_adjudicate_haiku_dev.json` (the single-shot adjudicator,
same model): recall@1 0.469, abstention rate 0.202, precision when answering
0.588. A scratch re-reading of the round-1 answers in
`results/llm_rank_log_llm_cascade_haiku_dev.tsv` (not a results file):
round 1 alone already had recall@1 0.510, so the second round changed one
item in 961. The cascade idea itself is therefore not supported; the gain
comes from one LLM ranking of the top 50. The comparison with the
adjudicator is not clean: prompt, depth (50 against 20) and abstaining all
differ.

**Rejected suggestions:** using Claude Code subagents instead of API calls
for the stage (not rerunnable from the repo, and a subagent with file tools
could read the gold mapping); a local model on the Arc A370M as the main
LLM stage (4 GB card, hours per run; kept as a possible ablation row).

## Template for new entries

```
## YYYY-MM-DD: <what> (<who>)
**Prompt / ask:** ...
**Error quoted (if any):** ```text ... ```
**What the AI said it meant:** ...
**Fix applied and how verified:** ...
**Rejected suggestions:** ...
```

## 2026-11-11: Week 11+12 practical, logged here as the practical asks (Aram)

**Part 1 (same task, two tools).** Prompt: 36-month Kaplan-Meier OS by sex
plus log-rank on `data_clinical_patient.txt`, with the file's first lines,
the drop rule and the exact output format. Claude Code and Codex both
returned scripts that ran unchanged: Female 269/95 deaths/0.639, Male
236/87/0.619, log-rank p 0.68, 61 of 566 rows dropped with per-column
counts. Both scored 5/5. Verified by: a hand-written product-limit
estimator with no lifelines import gave the same three numbers.

**Part 2 (plan-first).** Asked for steps, file-specific risks and one check
per step before any code. The plan surfaced a silent choice neither Part 1
script mentioned: four patients (all male) have OS_MONTHS = 0. Dropping
them moves only the male estimate, 0.619 to 0.622 (n 236 to 232); kept them,
reported here.

**Part 3 (packet).** Five AI outputs, each wrong once: an invented DOI, an
invented lifelines method, a confidently hedged wrong median (27.2 months in
the file, not 14), agent tests that only probe out-of-range values, and a
summary claiming p < 0.05 against a table showing 0.68. Answers and the
checks that caught each are in the course clone,
`lectures/week12-advanced-prompt-engineering/practical/part3_answers.md`.

## Verified: recall@1 of the reranked candidates (Part 4)
- Model / tool: Claude Code (wrote `evaluate.precision_at_k` and the rerank CLI)
- Prompt (key part): "precision@k over the items that have a gold LOINC code;
  every stage emits the same candidate table"
- What I checked, and how: recomputed recall@1 from
  `results/candidates_rerank.parquet` and `results/confidence_rerank.tsv`
  with plain pandas, importing nothing from the `lablink` package
- Result: right (1,373 scorable items; 0.2775 both ways)
- What I changed: nothing
- Verified by: an independent calculation, not the AI's own tests

## 2026-11-18: Week 13 practical (human-in-the-loop checkpoints), logged here as the practical asks (Aram)

**Practical pipeline (course clone, not this repo).** Ask to Claude Code
(Claude Opus 5.5): "let's do this week's practical", then "go". It wrote
13 routed validator rules in `validate.py`, tested each on a row built to
break it and on a clean row (`check_rules.py`), and dropped the
ambiguous-date rule from routing: it flagged 11 rows, and the 4 wrong ones
were already caught by the rule comparing the AI date with the raw date.
22 of 60 rows were reviewed against the raw record and 14 were fixed; the
routed rules flag 0 rows of `reviewed.tsv`. The review decisions were made
by Claude Code, not by a person, so the log's `human:claude-code` actor is
not a human gate until rows are re-checked by hand. Notes and the methods
paragraph: `lectures/week13-human-in-the-loop/practical/pipeline/checkpoints.md`
in the WSL course clone.

**Part 4 (this repo).** `CHECKPOINTS.md` for the LLM adjudication step and
`tools/checkpoints/route_dev.py`, which measures agreement routing on the
961 dev items from existing results (no API calls). Verified by: the script
recomputes recall@1 of the Sonnet adjudicator (0.5099) and of the reranker
top 1 (0.2903) and asserts both match `results/metrics_adjudicate_dev.json`
before it writes `results/checkpoint_routing_dev.tsv`. Dev items only; the
test split was not touched.

Checkpoint: LLM adjudication reviewed by Aram against the LOINC table's axes (component, property, system, scale, method) and the MIMIC `d_labitems` row; log in the `review_decisions` table defined in `src/lablink/db.py` (the review command that writes it is not built yet).

## 2026-11-20: landing the split, hybrid and LLM branches on main (Aram)

**Model:** Claude Fable 5.2 via Claude Code.

**Prompt / ask:** "what's the best next step in this project?", then "Yes,
land them". The first answer was that `main` held only the 30-line
`adjudicate.py` stub while the dev/test split, the BM25 hybrid and the LLM
stages sat on three separate unmerged branches, with `results/` and
`CHECKPOINTS.md` on `main` already citing their numbers.

**What was done:** `main` merged into each branch, then one pull request
per branch, merged with a merge commit so the small commits stay in the
history: #7 (split), #5 (hybrid), #8 (LLM stages). The branch name was
dropped from the `CHECKPOINTS.md` heading and the `llm_rank.py` docstring.

**Error quoted:**
```text
CONFLICT (content): Merge conflict in src/lablink/cli.py
```
with the markers at lines 1, 797 and 1478, that is, the whole file.

**What the AI said it meant:** not a content clash. `cli.py`,
`adjudicate.py` and `tests/test_llm_rank.py` had been saved with CRLF line
endings on the Windows computer, so every line differed from the LF copy on
`main`.

**Fix applied and how verified:** the three files were converted to LF in
their own commit before the merge (`git diff --ignore-cr-at-eol` is empty
for it); `cli.py` then merged with no conflict. `AI_USAGE.md` conflicted in
#5 and #8 because both sides had added entries at the same place; every
entry was kept, in date order. Checks, all run by Claude Code: `pytest` 63
passed on `main` before, then 70, 89 and 117 after each branch; `ruff check
src tests` clean each time; `lablink --help` lists 14 commands; `lablink
ablation` on the merged code, written to a scratch file, gives the five
rows of `results/ablation.tsv` unchanged; the dev set in the committed
`tools/evaluation/split.json` (961 items) equals the items of the three
saved dev candidate tables, with no test item among them. No API call was
made and the test split was not touched. The merged diffs have not been
read by a person.

**Rejected suggestions:** one integration branch with a single pull request
(it would hide which change came from which branch); resolving `cli.py` by
hand as a whole-file conflict instead of fixing the line endings first. Not
done, left for a decision: a `.gitattributes` rule so CRLF does not come
back from the Windows computer.

## 2026-11-20: review command and DuckDB write path (Aram)

**Model:** Claude Fable 5.2 via Claude Code, in a side session started from
Aram's main session with a written task. Claude Code wrote the code, the
tests and this entry; no person has read the diff yet.

**Prompt / ask:** build stage 7: a write path that loads one stage's
predictions into DuckDB, `review_session`, a `lablink review` command with
the threshold left as an option, and offline tests with scripted input.
Where `CHECKPOINTS.md` leaves a behaviour open, ask instead of deciding.

**What was done:** `db.py` gained the tables `runs` and `confidence`, a
`run_id` column on `review_decisions`, `load_run` and `record_decision`.
`review.py` builds the queue (confidence below the threshold or missing;
items where the named runs disagree first), prints the item with its
candidates' long names and axes from the local catalog, and records accept,
override or skip. `cli.py` gained `load-predictions` and `review`.
`CHECKPOINTS.md` fixed the rest: the curated mapping is never loaded or
shown, an adjudication code must be a candidate of its input run or the
load is refused, a skipped item stays unmapped and is counted.

**Errors quoted:**
```text
_duckdb.InvalidInputException: Invalid Input Error: Parameter argument/count mismatch, identifiers of the excess parameters: abstain
```
```text
E       AttributeError: module 'lablink.db' has no attribute 'load_items'
11 failed, 117 passed, 4 deselected, 9 errors
```
```text
E         {'n_skip': 1} != {'n_skip': 0}
E         {'n_accept': 1} != {'n_accept': 2}
```

**What the AI said they meant:** (1) DuckDB rejects a named parameter that
the SQL text does not use; `$abstain` appears only when `--agree-with` is
given. (2) Not a bug in the new code: the conda env installs `lablink` in
editable mode from the main checkout, so `pytest` in a git worktree
imported that copy, where `db.load_items` does not exist. (3) The decision
in force is the latest by `reviewed_at`; two scripted sessions in one test
both started their clock at 09:00, so the later session's decision looked
older than the skip it replaced.

**Fix applied and how verified:** (1) the parameter is passed only when
used. (2) `pythonpath = ["src"]` in the pytest settings, its own commit;
with it `conda run -n lablink pytest` gives 137 passed in the worktree, and
with `-o pythonpath=` the 11 failures and 9 errors come back. (3) the test
gives each later session a later clock; the code was left as it is, so the
order of decisions rests on the computer's clock. `ruff check src tests` is
clean. Run on the real files, dev items only, into a throwaway database
(`results/review_smoke.duckdb` in the worktree, git-ignored):
`candidates_rerank_hybrid.parquet` with `confidence_rerank_hybrid.tsv`
loaded as 48,050 predictions for 961 items, the two adjudication tables as
961 each with every chosen code among the candidates; pairing the table
with `confidence_rerank.tsv` was refused (260 items disagree). The queue
for `adjudicate_dev` against the Haiku run and the reranker puts 664
disagreeing items before 297 agreeing ones, the split in
`results/checkpoint_routing_dev.tsv`. Three sessions as reviewer
`claude-smoke-test` wrote four rows to `review_decisions` (accept,
override, skip on `adjudicate_dev`; one accept on `rerank_hybrid` with
`--threshold 0.05`, a value picked only to exercise the option), read back
with SQL. Those rows are not review decisions and that database is not the
project's. No test item entered it, no API call was made.

**Rejected suggestions:** storing LOINC long names in the database (they
stay in the catalog and are read at review time); loading `gold` and
`correct` from the confidence file (the curated mapping is not a review
source); recomputing margins from the scores instead of reading the file
issue #3 works from; a default threshold; replacing a run that already has
decisions. Asked instead of decided: whether a reviewer may enter a code
that is not among the candidates. Aram's answer was candidates only, which
is what had been built, so no code changed. Still open: the blind sample
from `CHECKPOINTS.md` (not built).

Checkpoint: the diff and the first real review session by Aram; the log is the `review_decisions` table (`results/lablink.duckdb`).

## 2026-11-20: local open-weights models for adjudication, 25-item dev sample (Aram)

**Model:** Claude Fable 5.2 via Claude Code. Models under test, served by
Ollama 0.40.16: `medgemma:4b`, `qwen3:8b`, `qwen3.5:9b`, `gemma4:12b`.

**Prompt / ask:** "what if we embed a local llm model in this machine instead
of using api calls?" The answer was: not as a replacement (the Sonnet dev
run cost a few dollars and a model that fits 16 GB should score lower), but
worth one ablation row, tried first on the 25-item dev sample. Then "Yes,
try it". Asked which runtime and which models, Aram answered: "make sure to
create a virtual machine and place the local LLM there only" and "download
and try each of them separately. then we'll decide later based on the
banchmarks".

**What was kept:** `src/lablink/local_llm.py` (`OllamaClient`, standard
library only, same `.messages.create` surface as the Anthropic client),
`lablink adjudicate --backend local`, `tools/local_llm/run_samples.sh` and
`compare_sample.py`, and the README section. Same prompt, parsing and
candidate-set rule as the API stage; the local runs differ in three stated
ways: temperature 0, thinking off, and the reply held to the answer's JSON
schema. The runtime and the weights live only in a Lima VM (`lablink-llm`,
Ubuntu 24.04, 6 CPUs, 10 GiB, no host folder mounted); the Mac itself got
Lima 2.3.0 from Homebrew and nothing else.

**Error quoted** (the first run, after one model):
```text
Out of memory: Killed process 2198 (llama-server) total-vm:10777288kB, anon-rss:9777648kB
```

**What the AI said it meant:** not the model's size (3.3 GB). The Ollama log
said "prompt cache is enabled, size limit: 8192 MiB": the runner keeps every
finished prompt in RAM, about 234 MiB each here, 5,148 MiB after 21 prompts.
The service restart that followed made the next three models fail their
start-up check.

**Fix applied and how verified:** `LLAMA_ARG_CACHE_RAM=0` as a systemd
drop-in for `ollama.service` in the VM; the log then said "prompt cache is
disabled" and the second run had no out-of-memory kill. The default context
window went from 8192 to 4096 tokens (prompts were at most 1,225). The
failed run's files were moved out of `results/` and all four models were run
again from scratch. `gemma4:12b` was then killed the same way while loading
(9.3 GiB resident in the 10 GiB VM, which has 9.7 GiB usable); it ran with
the VM at 12 GiB, about 9.5 GiB resident. `pytest` 127 passed, `ruff check
src tests tools` clean.

**Result** (`results/local_sample_comparison.tsv`, written by
`compare_sample.py`; the 25 itemids equal those of
`results/metrics_adjudicate_sample25.json`; the API rows are recomputed from
the saved dev tables, no API call was made, the test split was not touched):

| Model | Correct of 25 | recall@1 | No answer | Precision answered | s / item | Hours for dev (961) |
|---|---|---|---|---|---|---|
| claude-sonnet-5-5 (API) | 13 | 0.52 | 6 | 0.68 | | |
| gemma4:12b | 11 | 0.44 | 2 | 0.48 | 40.3 | 10.8 |
| claude-haiku-5-5 (API) | 9 | 0.36 | 9 | 0.56 | | |
| qwen3:8b | 9 | 0.36 | 0 | 0.36 | 22.2 | 5.9 |
| qwen3.5:9b | 8 | 0.32 | 7 | 0.44 | 28.9 | 7.7 |
| reranker top 1 (no LLM) | 6 | 0.24 | 0 | 0.24 | | |
| medgemma:4b | 2 | 0.08 | 1 | 0.08 | 13.3 | 3.6 |

"No answer" is abstain + out of set + cut off. `qwen3.5:9b` returned one
code that was not a candidate; it became ABSTAIN, as the invariant requires.
Two answers (one `medgemma:4b`, one `qwen3.5:9b`) gave a code and then
repeated themselves in the rationale up to the 512-token cap; they count as
no answer.

**What this does not show:** 25 items is a small sample and the runs are not
exactly repeatable. `medgemma:4b` gave the same code on 18 of the 25 items
in the failed first run and the second run (5 correct, then 2), at
temperature 0. Sonnet gave the same code on 20 of these 25 items in its two
saved runs (11 correct in the 25-item trial, 13 in the dev run). A gap of
two or three items between models is inside that noise. The speeds are CPU
speeds in a VM (no GPU there), measured while the Mac was in normal use.

**Corrected / rejected suggestions:** Claude Code first proposed installing
Ollama on the Mac with Homebrew; Aram asked for a virtual machine instead.
Dropped along the way: conda-forge's Ollama (0.9.6, far behind 0.40.16);
Ollama's OpenAI-compatible endpoint (its docs do not show the JSON-schema
request or the token-count fields; the native `/api/chat` documents both);
raising the 512-token cap or reading the code out of a cut-off answer (the
rule stayed fixed for all four models; a `maxLength` on the rationale is the
candidate fix, not applied). Not decided: which model, if any, gets a full
dev run. The code and results have not been read by a person.

## 2026-11-20: the same four local models on a 100-item dev sample (Aram)

**Model:** Claude Fable 5.2 via Claude Code; local models as in the entry
above, same VM, same prompt and settings.

**Prompt / ask:** "run 100-item sample on all 4 models. seems like 25-item
benchmark is not decisive yet".

**What was kept:** `SAMPLE=100` for `tools/local_llm/run_samples.sh` (a new
draw of 100 dev items with seed 6854, not the 25 plus 75), and a paired
comparison in `compare_sample.py`: for every two models on the same items,
how many items only one of them gets right, with an exact McNemar p-value.
Three models ran with the VM at 10 GiB, `gemma4:12b` at 12 GiB; no
out-of-memory kill and no service restart in either phase.

**Result** (`results/local_sample_comparison.tsv`; API rows recomputed from
the saved dev tables; no API call; test split not touched):

| Model | Correct of 100 | No answer | Wrong answers | Precision answered | s / item | Hours for dev (961) |
|---|---|---|---|---|---|---|
| claude-sonnet-5-5 (API) | 49 | 21 | 30 | 0.62 | | |
| gemma4:12b | 45 | 10 | 45 | 0.50 | 36.0 | 9.6 |
| claude-haiku-5-5 (API) | 44 | 26 | 30 | 0.59 | | |
| qwen3.5:9b | 36 | 19 | 45 | 0.44 | 23.9 | 6.4 |
| qwen3:8b | 33 | 5 | 62 | 0.35 | 17.9 | 4.8 |
| medgemma:4b | 27 | 6 | 67 | 0.29 | 10.1 | 2.7 |
| reranker top 1 (no LLM) | 25 | 0 | 75 | 0.25 | | |

Paired, from `results/local_sample_pairs.tsv` (items only the first model
gets right : items only the second gets right, exact p, not adjusted for
the 21 pairs looked at): `gemma4:12b` against Haiku 7 : 6, p 1.0; against
Sonnet 5 : 9, p 0.42; against `qwen3.5:9b` 15 : 6, p 0.08; against
`qwen3:8b` 17 : 5, p 0.017; against `medgemma:4b` 23 : 5, p 0.0009.
`medgemma:4b` against the reranker 11 : 9, p 0.82. Sonnet against each of
the two Qwen models and `medgemma:4b`, p 0.001 or below.

**What the AI said it meant:** 100 items separate `gemma4:12b` from
`qwen3:8b` and `medgemma:4b` but not from Haiku or Sonnet, and `medgemma:4b`
adds nothing over the reranker's own first choice. On recall@1 the best
local model is in the range of the API models; it differs in what it does
when unsure: it answers 90 of 100 and is wrong on 45, where Sonnet and
Haiku answer 79 and 74 and are wrong on 30 each. Nine codes outside the
candidate list (`qwen3:8b` 4, `qwen3.5:9b` 3, `medgemma:4b` 2) became
ABSTAIN.

**How verified:** `pytest` 127 passed, `ruff check src tests tools` clean;
each run's metrics show `answers_from_cache` 1 (two of the 100 items share
one prompt), so 99 calls were timed per model; the comparison was rebuilt
from the candidate tables, not typed.

**Limits:** one draw of 100 items and one run per model; the earlier entry
shows the same model changing 5 to 7 answers of 25 between runs. CPU speeds
in a VM. The 25-item ranking put `qwen3:8b` level with Haiku; it is 11
items behind here. Not decided: whether `gemma4:12b` gets the full dev run
(about 9.6 hours with the VM at 12 GiB).

## 2026-11-20: leakage audit, a memorisation probe, and the full dev run on two local models (Aram)

**Model:** Claude Fable 5.2 via Claude Code; `gemma4:12b` and `qwen3.5:9b`
in the same VM (12 GiB for this run), same prompt and settings as the two
entries above.

**Prompt / ask:** "1. make sure there's no any data leakage 2. run full dev
on just gemma4:12b and qwen3.5:9b. 3. you may remove the other two for now.
4. after completion compare the 100-sample run's exact results with the same
items in the full run. this may help us understand the consistency of the
results 5. are there any other models, that may be slightly heavier that
those two, that we can look at? 6. are there any other uncensored models,
that are comparable to those two that we can try?"

**What was kept:**
- `tools/evaluation/leak_audit.py` -> `results/leak_audit.json`: split,
  saved runs, the rebuilt dev prompts, and dev-test twins.
- `tools/local_llm/probe_memorization.py` ->
  `results/local_memorization_probe.tsv`: 50 dev items, no candidate list,
  asked once by itemid alone and once by label, fluid and category.
- `tools/local_llm/consistency.py` -> `results/local_consistency.tsv`: two
  runs of the same model with the same settings, compared on shared items.
- `SAMPLE=all` in `tools/local_llm/run_samples.sh` (every dev item, run
  `adjudicate_local_<model>_dev`), defaults cut to the two kept models. The
  weights of `medgemma:4b` and `qwen3:8b` were deleted from the VM; their
  sample results stay in `results/`.

**Result of the audit** (`results/leak_audit.json`): dev 961, test 412,
overlap 0, together exactly the scorable items. 14 saved adjudication runs
name a split part; none is on test and none has an item outside its part.
The 961 rebuilt dev prompts hold no itemid among the item's fields and the
gold code nowhere outside the candidate list (it is among the 20 candidates
for 769 items); the system prompt names no code. Read in the code, not
measured: normalise, catalog, retrieval, BM25 and rerank do not read the
gold file. Checked by hand in the VM during inference: Ollama listens on
`127.0.0.1` only and held no connection to another address; the host port
is bound to `127.0.0.1`; no host folder is mounted.

Not clean: 26 of the 412 test items have a dev item with identical label,
fluid and category (20 of them with the same gold code); by normalised
query 44 (22). Inside dev, 25 groups of items have identical fields and 4
of those groups carry more than one gold code.

**Result of the probe** (`results/local_memorization_probe.tsv`):

| Model | Asked by | Right of 50 | Answers that are a code in the catalog | Distinct answers |
|---|---|---|---|---|
| qwen3.5:9b | itemid only | 0 | 28 | 16 |
| qwen3.5:9b | label, fluid, category | 1 | 12 | 34 |
| gemma4:12b | itemid only | 0 | 2 | 5 |
| gemma4:12b | label, fluid, category | 0 | 1 | 38 |

The one right answer is "WBC Count" -> 6690-2. By itemid `gemma4:12b`
answered 2334-7 for 33 of the 50 items.

**What the AI said it meant:** nothing from the test part or from the gold
file reaches the dev prompts, and neither model can produce the codes from
memory: the items they get right with candidates (45 and 36 of 100 in the
entry above) come from choosing among the retrieved candidates. The twins
do not touch the dev runs, but whatever is tuned on those dev items also
fits their test twins; the AI suggested reporting the test result with and
without them, since the split is not to be redrawn. Not decided, and it is
an evaluation question for Isabel as well. Models chosen on the 100 sample
items are then scored on a dev set that contains those items, so
`consistency.py` also reports the full run's recall on the other items.

**Suggested, nothing downloaded, not decided:** heavier models that fit the
VM on this Mac (about 9 GB of weights): `ministral-3:14b`, `phi4:14b`,
`qwen3:14b`, `bonsai-2:27b`. Uncensored counterparts of the two kept
models: `huihui_ai/gemma-4-abliterated:12b`,
`huihui_ai/qwen3.5-abliterated:9b` (community uploads). The AI's view on
the second: no gain expected, because a phrase scan of the 500 saved local
answers (one-off script, not in the repo) found no refusal; the answers
without a code are ABSTAIN, a code outside the list, or a cut-off reply.

**Mistake caught:** the full run was first queued behind the probe with a
wait loop on `pgrep -f probe_memorization.py`. That pattern matches the
waiting shell's own command line, so the loop would never have ended.
Noticed when the probe finished and the run's log file did not exist; both
waiters were stopped and the run was started directly at 19:12.

**How verified:** `pytest` 127 passed, `ruff check src tests tools` clean;
the committed audit reproduces the counts first obtained with one-off
scripts; `consistency.py` was run on the existing 25- and 100-item runs
(2 shared items per model, identical requests in both runs).

**Limits:** the probe is 50 items and tests recall, not recognition: a
model that cannot name a code may still recognise a memorised one in a
list, and LOINC names with their codes are public knowledge it is allowed
to have. The API models were not probed (no API call was made). The full
dev run and the 100-item comparison are not in this entry; they follow
when the run ends.

## 2026-11-21: the full dev run on two local models, how well it repeats the 100-item sample, and two more models (Aram)

**Model:** Claude Fable 5.2 via Claude Code; `gemma4:12b`, `qwen3.5:9b`,
`huihui_ai/gemma-4-abliterated:12b` and `ministral-3:14b` in the same VM at
12 GiB, same prompt and settings as the entries above. No API call was made;
the API rows below are the saved dev runs.

**Prompt / ask:** items 2, 4, 5 and 6 of the entry above. To the AI's
question whether to queue 100-item samples of two more models after the full
run: "Yes, both", then "pause download for now. you'll do it after dev run
finishes". During the run: "how can I monitor status visualy?" and "do you
have preliminary results?".

**What was run:** `SAMPLE=all bash tools/local_llm/run_samples.sh` (961 dev
items per model, 19:12 on Nov 20 to 06:49 on Nov 21), then
`SAMPLE=100 bash tools/local_llm/run_samples.sh
huihui_ai/gemma-4-abliterated:12b ministral-3:14b` (the same 100 dev items
as the earlier sample), then `compare_sample.py`, `consistency.py` and
`leak_audit.py` again. Only a README note was added to the repo; no code
changed.

**Result, all 961 dev items** (`results/local_sample_comparison.tsv`):

| Model | Right at rank 1 | Recall@1 | No answer | Right when it answers |
|---|---|---|---|---|
| reranker top 1 (the LLM's input) | 279 | 0.290 | 0 | 0.290 |
| qwen3.5:9b | 368 | 0.383 | 0.183 | 0.469 |
| gemma4:12b | 446 | 0.464 | 0.078 | 0.503 |
| claude-haiku-5-5 | 451 | 0.469 | 0.202 | 0.588 |
| claude-sonnet-5-5 | 490 | 0.510 | 0.212 | 0.647 |

Paired on the same items (`results/local_sample_pairs.tsv`; items only one
of the two gets right, exact p not adjusted for the number of pairs):
`gemma4:12b` 68 against Haiku 73 (p 0.74), against Sonnet 53 to 97
(p 0.0004), against `qwen3.5:9b` 127 to 49.

**Result, the sample items asked again in the full run**
(`results/local_consistency.tsv`; each run has its own answer file, so the
full run asked them again):

| Model | Sample | Same code | Same reply text | Right, sample / full run | Full run's recall@1 on the other items |
|---|---|---|---|---|---|
| gemma4:12b | 100 | 92 | 31 | 45 / 48 | 0.4623 (861 items) |
| gemma4:12b | 25 | 24 | 9 | 11 / 11 | 0.4647 (936) |
| qwen3.5:9b | 100 | 95 | 31 | 36 / 35 | 0.3868 (861) |
| qwen3.5:9b | 25 | 21 | 4 | 8 / 11 | 0.3814 (936) |

The requests were the same down to the last character: every distinct
prompt of a sample is among the answer-cache keys of the full run (99 for
the 100-item samples, in which two items share one prompt).

**Result, two more models on the same 100 items**
(`results/local_sample_comparison.tsv`):

| Model | Right of 100 | No answer | Right when it answers | Seconds per item |
|---|---|---|---|---|
| gemma4:12b (the earlier sample) | 45 | 0.10 | 0.500 | 36.0 |
| huihui_ai/gemma-4-abliterated:12b | 44 | 0.01 | 0.444 | 27.6 |
| ministral-3:14b | 38 | 0.12 | 0.432 | 30.4 |
| qwen3.5:9b (the earlier sample) | 36 | 0.19 | 0.444 | 23.9 |

Paired: `gemma4:12b` 8 against the abliterated one 7 (p 1.0), 13 against
`ministral-3:14b` 6 (p 0.17); `ministral-3:14b` 8 against `qwen3.5:9b` 6.
`ministral-3:14b` (9.1 GB of weights) loaded with the VM at 12 GiB.

**What the AI said it meant:**
- `gemma4:12b` equals Haiku 5.5 in recall@1 on dev and is below Sonnet 5.5.
  It gets there by answering almost every item: when it answers it is right
  about half the time, the API models clearly more often. For a pipeline
  that sends low-confidence items to a reviewer that difference matters
  more than recall@1 shows.
- The same request to the same model gives another code for 5 to 8 of 100
  items in another run, and the number right moves by up to 3. A gap of a
  few items between two models on 100 items is inside that. The full runs'
  recall on the items outside the sample is close to the sample's, so
  choosing the two models on the sample did not flatter them.
- The abliterated model has the original's recall but abstained once where
  the original abstained ten times, and it is right less often when it
  answers. By a one-off count (not in a results file) the two agree on the
  code for 68 of the 100 items, far fewer than the original agrees with
  itself (92). The AI's reading: removing the refusal behaviour also removed
  most of the willingness to say "none of these", which this stage needs.
  No full run suggested.
- `ministral-3:14b` is heavier and not better than `gemma4:12b` here.

**Not established:** why a request is answered differently at temperature 0
and seed 0. The runner's log shows it reusing the stored state of the
previous prompt's shared beginning on every call, and the llama.cpp server
documentation says that reuse can make results non-deterministic. That fits
and was not tested (the same items in another order would test it).

**Problem met:** `"error": 39` in the `qwen3.5:9b` metrics. The error texts
in the candidates table were 2 dropped and 37 refused connections, all on
the last 39 items. The VM's journal showed the cause: Ubuntu's unattended
upgrade started at 06:44, replaced libc6 among other packages, and its
restart helper restarted `ollama.service` at 06:49:56. Once the upgrade job
had ended, the same command was run again for that model: 922 answers came
from the file, 39 were asked, no error is left. Consequences: those 39
answers and both extra sample runs were made after the library upgrade and
the restart, and the speed of the `qwen3.5:9b` dev run in the comparison
table is that of the 39 calls (21.3 s); the whole run's 17.3 s per call is
in `results/local_full_dev.log`.

**Preliminary numbers:** asked during the run, the AI scored the partial
answer file of `gemma4:12b` with a one-off script at 230 and 424 items
(0.526 and 0.507) and said both times that these were the first items in
itemid order, Blood Gas and Chemistry only, and not for the report. The
final 0.464 is lower because Hematology came last.

**How verified:** the tables were rebuilt by the committed tools from the
saved runs; the final metrics of all four runs show no error outcome;
`results/leak_audit.json` now covers 18 runs, none on test and none with an
item outside its part; afterwards the VM was stopped, set back to 10 GiB,
and port 11434 no longer answered.

**Limits:** the two extra models have one run of 100 items each, so their
scores carry the run-to-run noise measured above. "Nothing leaves the
machine" was checked for Ollama's listening address and for one moment
during inference, not as a property of the VM: the VM has internet access,
Ubuntu's updater used it during the run, the models were downloaded through
it, and the server log shows Ollama scheduling its own refresh of a model
recommendation list. None of that was seen to carry prompts, and the
traffic itself was not inspected. The README now says only that the prompts
are answered on this computer, and that the VM keeps its internet access.

## 2026-11-21: why a local model does not repeat its answers: a repeat probe (Aram)

**Model:** Claude Fable 5.2 via Claude Code; `gemma4:12b` in the VM at
12 GiB, Ollama 0.40.16, the request `lablink adjudicate` sends.

**Prompt / ask:** to the AI's question "Test why the same request gets
different answers between runs?": "Yes, test it".

**What the AI had said before the test** (entry above, "Not established"):
the runner reuses the stored state of the previous prompt's shared
beginning, llama.cpp's documentation says such reuse can change results, so
that is probably the cause, and turning the prompt cache off should make the
order of requests stop mattering.

**What was kept:** `tools/local_llm/repeat_probe.py` ->
`results/local_repeat_probe.tsv` and `results/local_repeat_probe_items.tsv`.
12 dev items of the 100-item sample (the 8 whose code changed between the
sample and the full run of `gemma4:12b`, and the first 4 others), asked in
three passes, each on a freshly loaded model: in order, in the same order
again, in reverse order. All 12 prompts are among the request keys of the
full dev run's answer file, so they are the requests the pipeline sent.

**Result** (`results/local_repeat_probe.tsv`; of 12 items, replies that are
the same word for word / codes that are the same):

| Service setting | In order vs again | In order vs reversed |
|---|---|---|
| default (`cache-on`) | 12 / 12 | 5 / 10 |
| `LLAMA_ARG_CACHE_PROMPT=0` (`cache-off`) | 12 / 12 | 5 / 10 |
| the same plus `LLAMA_ARG_CTX_CHECKPOINTS=0` (`cache-off-no-checkpoints`) | 12 / 12 | 12 / 12 |

Read from the VM's journal, not in a results file: under the first two
settings the runner processed every prompt token on 16 of the 36 calls and
on the other 20 started from a stored copy of the first 339 tokens, which
all prompts share; under the third it created and restored no checkpoint
and processed the whole prompt on 36 of 36 calls.

**What the AI got wrong, and how it was caught:** the second setting was
meant to be the control with reuse switched off. Its replies came out
identical to the first setting's, all 36, which the AI first reported as
"switching the prompt cache off changed nothing". The journal then showed
that the setting had not changed what the runner did at all (the same 16
and 20 calls), so that pass was a repetition of the first, not a control.
The AI said so and ran the third setting, this time reading the journal
before the result. The AI's first explanation was also imprecise: the state
that is reused is not the previous prompt's but a context checkpoint, and
the switch named for the prompt cache does not turn it off.

**What the AI said it meant:**
- With the same history the model repeats exactly: 12 of 12 under every
  setting, and the first two settings agree on all 36 replies across a
  restart of the service.
- With the default setting a reply depends on which requests the runner
  handled before, because that decides whether a prompt starts from a stored
  beginning or from its first token. That is why a sample and a full run,
  which ask the same item after different items, do not agree on every item.
- With checkpoints off the reply depends on the request alone. The AI's
  explanation of the link (the prompt is then cut into the same pieces
  every time, and different cuts round differently) is an inference from
  the journal, not something the probe measures.
- The local rows already reported were made with the default, so each is
  one draw. Their run-to-run spread is the one in
  `results/local_consistency.tsv`.

**Not done, not decided:** rerunning the dev runs with checkpoints off. The
AI's estimate from the runner's timings is about 10 seconds more per call
for `gemma4:12b` (339 more tokens at about 31 tokens per second), not
measured over a run. The service settings in the VM were put back to
`LLAMA_ARG_CACHE_RAM=0` only.

**How verified:** `ruff check src tests tools` clean, `pytest` passes; the
probe's summary function was checked on a made-up table before the first
run; after the test `systemctl show ollama` listed only
`LLAMA_ARG_CACHE_RAM=0`, the VM was stopped and set back to 10 GiB, and
port 11434 no longer answered.

**Limits:** one model, 12 items, 8 of them chosen because their answer had
changed before, so 5 of 12 and 10 of 12 are not rates for dev. The other
models were not probed. Whether the answers with checkpoints off are better
or worse was not looked at; 12 items cannot show it.

## 2026-11-21: the full dev run of `gemma4:12b` again, with checkpoints off (Aram)

**Model:** Claude Fable 5.2 via Claude Code; `gemma4:12b` in the VM at
12 GiB, Ollama 0.40.16, service settings `LLAMA_ARG_CACHE_RAM=0`,
`LLAMA_ARG_CACHE_PROMPT=0` and `LLAMA_ARG_CTX_CHECKPOINTS=0`.

**Prompt / ask:** to the AI's question "Rerun gemma4:12b on all dev items
with checkpoints off, about 10 hours?": "yes, just gemma4:12b". During the
run: "preliminary comparison?" and "now?".

**What was kept:** `RUN_SUFFIX` in `tools/local_llm/run_samples.sh`, so a
run under another service setting gets its own name and answer file (the
script cannot see the server's settings; the name is their only trace in
`results/`). Run `adjudicate_local_gemma4-12b_dev_nocheckpoints`: all 961
dev items, 937 calls, none failed, 12:58 to 21:26. `consistency.py`,
`compare_sample.py` and `leak_audit.py` were run again unchanged; they pick
a new run up by themselves.

**Result** (`results/local_sample_comparison.tsv`, 961 dev items):

| | Default settings | Checkpoints off |
|---|---|---|
| Right (recall@1) | 446 (0.464) | 441 (0.459) |
| No answer | 0.078 | 0.077 |
| Precision when answering | 0.503 | 0.497 |
| Seconds per call | 28.0 | 32.5 |

- The two full runs (`results/local_consistency.tsv`): the same code on 899
  of 961 items, the same reply word for word on 297; right in both 432,
  only with the default 14, only with checkpoints off 9, exact two-sided
  p 0.40 (`results/local_sample_pairs.tsv`).
- Against the samples, which were made with the default: the same code on
  92 of the 100 items and on 24 of the 25. The default full run has the
  same two counts against the same samples.
- Against the API runs on the same items (`results/local_sample_pairs.tsv`;
  right alone, API model first): Sonnet 5.5 101 to 52 (p 0.0001), Haiku 5.5
  76 to 66 (p 0.45). With the default run they were 97 to 53 (p 0.0004)
  and 73 to 68 (p 0.74).

Read from the VM's journal, not in a results file: 937 of 937 calls
processed their whole prompt, no checkpoint was created or restored, the
model was loaded once and the service did not restart during the run.

**What the AI got wrong:** its estimate of the cost, about 10 seconds more
per call and about 10 hours for the run. Measured: 4.5 seconds more per
call (32.5 against 28.0) and 8 hours 28 minutes. The two answers to
"preliminary comparison?" (after 161 and after 623 items: 85 and 85 right,
then 303 and 304) came from a one-off script outside the repo that read the
unfinished answer file; the AI said so both times. The figures above are
from the finished run and the repo's scripts.

**What the AI said it meant:**
- Turning checkpoints off made the model neither better nor worse as far as
  961 items show: 5 items apart, 14 to 9 on the items where the runs
  disagree about being right.
- The two full runs disagree on the code for 62 of 961 items. That is the
  same order as two runs with the default (8 of 100 between the sample and
  the full run), so a few items more or fewer right between two
  configurations of this model is inside what a second run changes.
- What was read off the default run still holds with this one: level with
  Haiku 5.5 on recall@1, behind Sonnet 5.5.
- The reason to prefer this run is not its score. In the probe, replies
  with these settings depended on the request alone, so this is the run
  that can be made again.

**Not established:** that a second run with checkpoints off returns the
same 961 replies. The evidence is the probe's 12 items. The 100-item
sample with checkpoints off, compared with this run, would test it on 100
items after a different request history; not run.

**Not decided:** which of the two full runs is the `gemma4:12b` row in the
report.

**How verified:** the metrics file lists no `error` outcome (chosen 887,
abstain 68, out_of_set 5, truncated 1) and the answer file has 937 lines,
the number of distinct prompts; `results/leak_audit.json` is `ok` with 19
runs checked, none on test items; `ruff check src tests tools` clean,
`pytest` passes. After the run `systemctl show ollama` listed only
`LLAMA_ARG_CACHE_RAM=0`, the VM was stopped and set back to 10 GiB, and
port 11434 no longer answered.

**Limits:** one model and one run per setting, so the effect of the setting
cannot be told apart from the spread between two runs. The timing is rough:
the Mac was on battery for the first part of this run and the comparison
scripts ran on it twice while the model was working.

## 2026-11-22: landing the review command and the local-model backend, the milestones, and issue 3 rewritten (Aram)

**Model:** Claude Fable 5.2 via Claude Code.

**Prompt / ask:** "Yes, open PR"; "Yes, merge both"; "update, and also send
the file to her via Messages"; to the AI's question which margin file
Isabel should get: "we should not confuse her. we should give her presise
instructions on what to do"; then "Yes, post and send".

**What was kept:**
- Pull request 10 opened for the local-model branch. Pull request 9 (review
  command, DuckDB write path) merged first, then `main` merged into the
  local-model branch and pull request 10 merged. The one conflict was in
  this file, where both branches had appended entries; both sets were kept,
  the one already on `main` first.
- `docs/milestones.md` brought from the status of Nov 2 to Nov 22 (pull
  request 11).
- Issue 3 rewritten, title and text: one question (can the reranker's
  margin let some items skip review), one input file
  (`results/confidence_rerank_hybrid.tsv`, the stage the LLM and the review
  read), dev items only with the exact lines that keep them, the quantities
  per threshold, the output files and what done means. "No threshold is good
  enough" is named as a valid result. The paragraph that depended on issue 1
  was dropped. The margin file went to Isabel directly, in Messages, not
  through the repo.

**What the AI got wrong, and how it was caught:**
- It named issue 3 as the next step and offered to send its input file
  before checking the issue against `CHECKPOINTS.md` or the data. Writing
  the instructions made it check. `CHECKPOINTS.md` (Nov 18 to 20) already
  lets no code into the mapping unread, and the rule the old issue text
  suggested, auto-accepted precision of at least 0.95, is met by no margin
  threshold on the dev items (a one-off check outside the repo; the
  notebook of issue 3 is what produces numbers that can be reported). The
  AI told Aram before anything was sent and proposed the rewrite.
- The margin files hold all 1,622 items, the 412 test items with their
  curated codes among them, and issue 3 was written before the split
  existed. The AI noticed this only when it opened the file to send it; the
  new text restricts the task to the dev items.
- The first commit of the milestones update said the review session covers
  "the items below the threshold"; a second commit changed it to follow the
  order `CHECKPOINTS.md` sets.

**How verified:** pull request 9's branch in a separate working copy before
merging: `ruff check src tests` clean, 137 tests passed. After both merges:
`ruff check src tests tools` clean, 147 tests passed, and `main` holds the
same files as the tested branch. The starting lines of code in the new
issue text were run on the real file: 961 rows.

**Not verified:** that the two messages to Isabel were delivered. Messages
accepted them without an error; macOS does not let the AI read the message
database, so Aram checks the thread.

**Not done:** the LLM rows of the ablation table and the run on the test
part.

## 2026-11-23: the LLM rows in the ablation tables (Aram)

**Model:** Claude Fable 5.2 via Claude Code.

**Prompt / ask:** to the AI's question "Add the LLM stage's rows to the
ablation table on dev items next?": "Yes, add them".

**What the AI found first:** `results/ablation.tsv` and
`results/ablation_by_split.tsv` on disk dated from Nov 9, before any LLM
run. Both commands read every file they find, so run again they would have
picked the LLM runs up, but `lablink ablation-by-split` would have scored a
run made on the dev items on `all` and on `test` as well, counting every
item the run never saw as a miss, and it would have scored the 25- and
100-item samples against all 961 dev items.

**What was kept** (`src/lablink/cli.py`, three new tests):
- `ablation-by-split` scores a run on a part only when the run has an answer
  for every scorable item of that part. An LLM run on dev gets a dev row and
  no other; a sample gets no row and is listed after the table.
- Two columns, `abstention_rate` and `precision_answered`, computed from the
  candidate table: an abstention is a rank-1 row with the code `ABSTAIN`. A
  stage that always answers has 0 and its recall@1.
- `ablation` (one row per metrics file) gains `part`, `sample`,
  `abstention_rate` and `precision_answered` from the metrics file, because
  its rows are not all over the same items.
- The stage `llm_rank` is ordered between the reranker and the adjudicator.

**Result** (`results/ablation_by_split.tsv`, rows with part `dev`, 961
items; nothing was run, the saved runs were scored again):

| Run | Stage | recall@1 | recall@5 | No answer | Precision when answering |
|---|---|---|---|---|---|
| `retrieval_v1` | retrieval | 0.217 | 0.497 | 0.000 | 0.217 |
| `retrieval` | retrieval | 0.226 | 0.512 | 0.000 | 0.226 |
| `hybrid` | hybrid | 0.264 | 0.563 | 0.000 | 0.264 |
| `rerank` | rerank | 0.279 | 0.594 | 0.000 | 0.279 |
| `rerank_hybrid` | rerank | 0.290 | 0.604 | 0.000 | 0.290 |
| `llm_cascade_haiku_dev` | llm_rank | 0.511 | 0.777 | 0.000 | 0.511 |
| `adjudicate_dev` | adjudicate | 0.510 | | 0.212 | 0.647 |
| `adjudicate_haiku_dev` | adjudicate | 0.469 | | 0.202 | 0.588 |
| `adjudicate_local_gemma4-12b_dev` | adjudicate | 0.464 | | 0.078 | 0.503 |
| `adjudicate_local_gemma4-12b_dev_nocheckpoints` | adjudicate | 0.459 | | 0.077 | 0.497 |
| `adjudicate_local_qwen3-5-9b_dev` | adjudicate | 0.383 | | 0.183 | 0.469 |

The adjudicator returns one code or none, so it has no recall@5.

**What the AI got wrong:** in the milestones update of Nov 22 it wrote that
the LLM rows "are not in `results/ablation.tsv` yet". That was true of the
file on disk, but the reason was that the table had not been rebuilt since
Nov 9, not that the command left them out. `docs/milestones.md` is
corrected in this change.

**How verified:** every LLM row agrees with the metrics file its own run
wrote (recall@1, recall@5 where there is one, abstention rate, precision
when answering; largest difference 4e-17); the `all` rows of the four
non-LLM runs repeat their metrics files; no LLM row has part `test`;
`tools/evaluation/leak_audit.py` reports `ok`; `ruff check src tests tools`
clean, `pytest` 150 passed.

**Limits:** dev items only. The test part has not been run for any LLM
stage, so the table has no LLM row there yet. Retrieval v2, the reranker
and the hybrid were developed before the split existed, so their test rows
are not a clean held-out estimate (README).

## 2026-11-24 - 2026-11-28: near-equivalent LOINC codes and LOINC's own structure (Aram)

**Model:** Claude Opus 5.5 via Claude Code, branch `claude/near-codes-71df70`
(the entries from here to Dec 2 are one session on that branch; it was kept
out of the assignment until Dec 2 and is logged now that it goes in).

**Prompt / ask:** why many of the adjudicator's wrong dev answers look nearly
right. On Nov 28 Aram redirected it: analyse the LOINC codes themselves (how
a code is built from parts, near-equivalents such as the same test with and
without a named specimen, umbrella codes), not MIMIC item names.

**AI-generated:** `src/lablink/near_codes.py` (kind of difference between an
answer and the gold code), `src/lablink/loinc_families.py` (umbrella and
near-equivalent rules), `src/lablink/loinc_index.py` (`lablink loinc-index`,
one row per code), `lablink loinc-browser` (a page on 127.0.0.1 to look a
code up), the drivers in `tools/near_codes/` and `tools/loinc_families/`, and
their tests.

**Error quoted:**
```text
ValueError: Usecols do not match columns, columns expected but not found: ['COMMON_SI_TEST_RANK']
```
**What the AI said it meant:** the code asked LOINC 2.83's `Loinc.csv` for a
column the release does not have (it has `COMMON_TEST_RANK` and
`COMMON_ORDER_RANK`). **Fix and check:** read `COMMON_TEST_RANK` only;
checked against the header of `Loinc.csv`.

**Rejected or corrected:** the first, MIMIC-based analysis was redirected as
above. Two tools built on Aram's request the same day, `lablink prep` (retrieval
options with dev scores) and a page for it, `lablink prep-gui`, were dropped
at his request and removed from the branch. The classes of `near_codes.py`
are not validated against Isabel's hand labels, so they are diagnostics, not
the report's error analysis (hand labels outrank rules).

**How verified:** unit tests on small hand-made tables; the umbrella rule
agrees with LOINC's own group archetypes in 2,398 of 2,456 pairs
(`results/loinc_families/STRATEGY.md`, from `tools/loinc_families/analyse.py`).

## 2026-11-28 - 2026-11-29: specimen, result type and code families in retrieval; the learned reranker (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** "build and test all" (use the code families in retrieval);
no paid API calls from Nov 28 on, so every idea is judged on saved runs.
Aram's points of Nov 29: no `labevents` download ("closer to a real-life
setup"), the embedder and cross-encoder downloaded to the Mac, a larger
cross-encoder only inside the Lima VM, and his review of the dictionary
before retrieval uses it. His specimen rule: "anytime hospital lab test is
not specifying the specimen, we can go with blood/serum or plasma". For the
learned reranker: "build it in".

**AI-generated:** `lablink family-prep`; `src/lablink/{family_retrieval,
family_eval,specimen,result_type,query_parts,learned_rerank}.py`;
`lablink learned-rerank` (stage `learned_rerank`, a gradient-boosted model on
the candidates' scores and LOINC features, trained on dev gold with folds
grouped by gold code); the experiment drivers in `tools/family_retrieval/`.

**Result** (dev, no LLM, `results/family_retrieval/FINDINGS.md` and
`results/label_only/label_only_breakdown.tsv`): the label's result-type cues
and the most-used default lift recall@1 from 0.290 to 0.407; the learned
reranker reaches 0.502 held out by fold; retrieval by LOINC parts adds under a
point. From the label alone, without the fluid, top-1 is 0.343 against 0.502:
the blood default only helps where the test is a blood test.

**Rejected or corrected:** a per-concept cap on a deeper candidate pool did
not help and was dropped. Aram's specimen rule replaced learned
fluid-and-category preferences (0.431 against 0.434, with no training); it
gave nothing inside the learned reranker, so it is not one of its features.

**How verified:** each number recomputed from saved candidate tables; the
reranker's folds keep every gold code inside one fold; its test option was
not run until the protocol of Nov 30 was fixed.

## 2026-11-29 - 2026-11-30: the label dictionary, reviewed by hand (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** a dictionary of the hospital's abbreviations, spellings and
phrase synonyms, proposed from the dev labels and LOINC's related names, that
Aram reviews before retrieval uses it; then guards (a code analyte that is not
the label's) and the specimen to assume per analyte.

**AI-generated:** `src/lablink/lab_dictionary.py` and
`tools/dictionary/build_proposals.py` (proposals from the 961 dev labels
only), `lablink dictionary-review` (a page on 127.0.0.1; each decision saved
at once), `src/lablink/approved_dictionary.py`, and
`tools/dictionary/apply_dictionary_experiment.py`.

**Human review:** Aram decided every proposal: 193 abbreviations (25 meanings
typed by him, 14 rejected), 39 phrase synonyms (3 rejected), 935 guards and
563 specimen defaults; 1,713 entries are approved
(`tools/dictionary/decisions.json`).

**Corrected by Aram:** the guards were first a yes/no "not a synonym". He
asked for the relation instead ("one is a broader term of the other:
creatinine vs creatinine.plr fld"), so they became different, narrower,
broader or same.

**Result** (dev, `results/dictionary_apply/FINDINGS.md`): with the dictionary,
top-1 after the reorder and result type goes from 0.431 to 0.448 held out by
fold (18 items gained, 2 lost); the guards give no held-out gain.

**How verified:** held out by fold (an item gets only the terms and guards
that other folds' labels also produced; folds grouped by gold code); tests
for the review page, the approved file and the loader.

## 2026-11-30: the LLM stage on the new lists, on Pegasus, and the test set scored once (Aram)

**Model:** Claude Opus 5.5 via Claude Code for the code and the prompt draft.
The product's LLM is gemma4:31b via Ollama in an Apptainer container on two
V100s on GW's Pegasus, without thinking; that is in-product use, scored below.

**Prompt / ask:** rerun the adjudicator on the new lists with a prompt that
explains the retrieval steps; every model run on Pegasus only; show the prompt
before running; the prompt must not be directive or overfitted ("we're just
creating a tool that should work with other hospital's data too"). Then
"Yes, check it" and "Yes, add it" (keep the reranker's first code when its
score is high), "add it to the sbatch script too. then, it's time to start
testning on our test dataset we separeted", and "all 3 but parallel".

**AI-generated:** `PIPELINE_SYSTEM_PROMPT` and the options `--prompt`,
`--notes` and `--keep-first-from` of `lablink adjudicate` (the default prompt,
cache key and output are unchanged); `tools/dictionary/{llm_prompt_inputs,
pipeline_lists,score_prompt_runs}.py`; `tools/dictionary/pegasus/`.

**Errors quoted:** `StopIteration` from a replay script whose glob found no
answer cache (the pattern was wrong; fixed to
`llm_cache_*_final_{key}_pegasus-v100x2.jsonl`); ruff
`E501 Line too long (101 > 100)` and four like it, fixed by wrapping.

**Test protocol, committed before any test item was scored** (commit 2810c55,
in `score_prompt_runs.py`): the lists, the model, the three dev prompts,
keep-first from 0.4 (the threshold every dev fold chose for the usual prompt
without notes), and the main result named in advance. Nothing changed after.

**Result** (`results/dictionary_apply/ablation/ablation_by_split.tsv`, from
`tools/dictionary/ablation_runs.py` and `lablink ablation-by-split`; dev
keep-first rows use the threshold chosen on the other folds, test rows the
fixed 0.4):

| Run | dev recall@1 | dev no answer | dev precision answering | test recall@1 | test no answer | test precision answering |
|---|---|---|---|---|---|---|
| learned reranker + label cues, no LLM | 0.510 | 0.000 | 0.510 | 0.510 | 0.000 | 0.510 |
| usual prompt, no notes | 0.518 | 0.124 | 0.591 | 0.510 | 0.133 | 0.588 |
| usual prompt, with notes | 0.537 | 0.135 | 0.621 | 0.532 | 0.136 | 0.615 |
| pipeline prompt, with notes | 0.523 | 0.182 | 0.640 | 0.539 | 0.177 | 0.655 |
| **usual prompt, no notes, keep first (main)** | 0.553 | 0.103 | 0.616 | 0.563 | 0.109 | 0.632 |
| usual prompt, with notes, keep first | 0.546 | 0.124 | 0.624 | 0.568 | 0.107 | 0.636 |
| pipeline prompt, with notes, keep first | 0.533 | 0.169 | 0.641 | 0.568 | 0.138 | 0.659 |

On test the main result is right on 38 items the reranker alone misses and
misses 16 it gets (exact sign test p = 0.0038,
`results/dictionary_apply/llm_prompt/prompt_runs_pairs_test.tsv`).

**What the AI got wrong:** a share range in the write-up was mistyped and
corrected to "31.7% to 33.3%".

**How verified:** the keep-first option, replayed on the saved dev answers,
reproduced the scorer's what-ifs exactly with no model call; the shared
evaluator gives the same counts as `score_prompt_runs.py` (main test result
232 of 412); `pytest` and `ruff` clean.

**Limits:** one model and one run per prompt. Retrieval v2, the rerank and
the hybrid were developed before the split existed while looking at every
item, test items included. The test numbers are spent.

## 2026-12-02: preparing the branch for main (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** "which part can create a conflict with the assignment?",
then "Yes, prepare it". For the dictionary: "we don't want anything to
conflict with work Isabel has already done. if this is not the case, commit,
otherwise, keep it private". For the overlap with her role: draft an issue
for her.

**What the AI checked:** main merges cleanly (after Isabel's PR #13); the
branch changes none of her files and no branch code reads `annotations/`;
the commands her labels come from are unchanged, and `lablink annotations
check` passes on the merged branch; the dictionary carries out the fixes her
error analysis recommends and changes none of her counts. So the decisions
were committed.

**Kept:** `tools/dictionary/decisions.json` and `lablink dictionary-review
--write-approved` (the proposals and `approved.tsv` are rebuilt from the
LOINC release; a rebuild loads to the same dictionary as the reviewed one);
`tools/dictionary/ablation_runs.py`, so the test runs are reported through
`lablink ablation-by-split` as CLAUDE.md asks; CLAUDE.md and README updated;
this log.

## 2026-11-23: the report draft and a build that fills its numbers from results/ (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** to the AI's question "Start the report draft now, with
marked placeholders for the pending results?": "Yes, start it".

**What the AI generated:**
- `docs/report/report.md`, the report source in journal form (abstract,
  introduction, methods, results, discussion, use of generative AI,
  contributions, data and code availability, references). Text drafted by
  the AI from the approved proposal, `README.md`, `CHECKPOINTS.md`, this log
  and the files in `results/`; every section is for the team to rewrite.
- `tools/report/build_report.py`: the source never contains a typed result.
  `{{name}}` and `{{table:name}}` are filled from named files in `results/`
  (each one defined in the script with its file); a value whose file or row
  does not exist yet builds as a visible PENDING marker, so the LLM stage's
  test rows and issue 3's threshold fill in by themselves once their files
  exist. It counts the hand-written markers (PENDING, DECIDE, ISABEL, CHECK,
  CITE, DRAFT) and warns about digits typed into the prose.
- `tests/test_build_report.py`: four offline tests, one of them checks that
  every placeholder in the real report is defined and that the report has
  no typed result.

**Left to the team** (DECIDE markers in the source): which LLM
configuration is reported, decided before the test run; whether the local
open-weights rows go in; how the dev–test twins are reported; how the
reliability of the hand-made error categories is described; access to the
private repository; the shared parts of the Contributions section. Isabel
writes her contributions, the error analysis and her AI use (ISABEL
markers).

**What the AI got wrong, and how it was caught:**
- The references were drafted from memory, not looked up. The reference
  list carries a CHECK marker saying so; each one must be verified before
  submission.
- The first build stopped: the author note at the top of the source
  contained two example placeholders, which the build tried to fill. HTML
  comments are now skipped.
- The digit check found six numbers typed into the prose (for example "the
  top 20", "among those 20"); they are placeholders now, read from the
  metrics files.
- While setting up the build the AI ran a command that created a symbolic
  link to `results/` inside `results/`; it was seen in the command's output
  and removed at once. Nothing else in `results/` was touched.

**How verified:** the built draft (`docs/report/build/report.md`,
git-ignored) was read in full; its tables are the dev and test rows of
`results/ablation_by_split.tsv`, the pairs of `results/local_sample_pairs.tsv`
and `results/checkpoint_routing_dev.tsv`; five values stay pending (the LLM
stage on test, issue 3). `ruff check src tests tools` clean, `pytest` 154
passed.

**Not done:** slides; the PDF of the report; the table of where each stage
loses the gold code; the review session.

## 2026-11-28: the calibration labels, and their agreement as a limitation in the report (Aram)

**Model:** Claude Fable 5.2 via Claude Code.

**Prompt / ask:** Isabel's request, passed on by Aram: to put
`error_labels_calibration.tsv` in git so that she can run the check on it,
since she could not download the calibration labels from the labelling
tool. Then, from Aram: "Am I right,
that if we'll use just Isabel's labelling, we'll have better numbers for
the next step? calibration gap is clearly for the assignment, and may be
presented as a limitation and possible future improvement", and to the
AI's question "Should the calibration result now go into the report as a
limitation?": "Yes, as limitation".

**Earlier, same topic:** on 2026-11-22 Aram asked the AI for "the best
answer" on calibration items 50943 and 51058 before saving them. For 50943
the AI suggested `axis` with `specimen` as the runner-up and Aram saved
`specimen`; for 51058 it suggested `specimen`, which he saved. The AI said
at the time that calibration items are meant to be answered alone.

**What the AI generated:**
- `annotations/error_labels_calibration.tsv` on the `error-taxonomy`
  branch: the labelling tool's `calibration` collection (100 documents: 50
  items, two reviewers) written as itemid, reviewer, error_category, note,
  labelled_at, sorted by itemid then reviewer; one row for it in
  `annotations/README.md`.
- In `docs/report/report.md`: a paragraph in Error analysis replacing the
  DECIDE marker on reliability, one clause in the limitations, one
  future-work point. Their three numbers (`calibration_n`,
  `calibration_n_agree`, `calibration_kappa`) are read by
  `tools/report/build_report.py` from `results/annotation_check.json`; one
  new test.

**Corrected or rejected:**
- Aram's "better numbers": the AI answered that Isabel's labels alone give
  consistent numbers, not better ones, since the next step uses her file
  either way and a second reviewer would split the categories differently.
  Kept: category counts use Isabel's labels only and are worded as one
  reviewer's reading.
- The AI did not upload the file when first asked, because on 2026-11-22
  Aram had said the comparison should stay out of the report; it exported
  the file to the git-ignored `results/` and asked. Aram reversed that
  decision on 2026-11-28.
- The first edit of `annotations/README.md` failed with "TypeError:
  write_text() got an unexpected keyword argument 'newline'" (the system
  Python is older than the conda one); seen in the command's output, redone
  and folded into the same commit before anything was pushed.

**How verified:** `lablink annotations check` on the branch exits 0: 673
rows, 673 labelled; "50 of 50 items labelled by both, agreement 0.140,
Cohen's kappa -0.014". The built draft shows the three values filled from
`results/annotation_check.json`. `ruff check src tests tools` clean,
`pytest` 155 passed.

**Not done:** the label of itemid 50802 in the main file was saved by Aram
on 2026-11-03, so Isabel has not labelled that item herself; no sharper
category definitions and no second labelling pass (named as future work);
the item-by-item comparison stays a working file outside the repository.

## 2026-12-09: the submission repository and a one-command reproduction (Aram)

**Model:** Claude Opus 5.5 via Claude Code (a Claude Sonnet subagent for the
independent grader dry run).

**Prompt / ask:** "check the requirements for the course's Code,
Documentation & Deliverables. your job is to create a separate github repo
specifically for the assignment submission which will be based on all the
features presented in the class and will be aligned with all the
requirements." Then: "most probably, the grader will use either a script or
an AI agent that would open the repo and try to reproduce the results. make
sure it will not face any errors, data access restrictions or etc", and "let
grader have an opportunity to download the loinc himself and run the pipeline
on his file". To the AI's question how a grader without LOINC access should
reproduce the numbers (commit codes-only per-item tables, commit codes-free
outcomes only, or require the LOINC download): "first option is fine. make
sure to disclose that limitation in the readme file"; on access: "make it
public".

**What the AI found** (checked against the course's `requirements.md` and
`rubrics/code_rubric.md`, the class presentation and this repository):
- The rubric scores commit history, so the new repository keeps the full
  history of `main`, merges the near-codes branch (PR #14, shown in class) and
  the committed report draft, and adds the submission work as new commits.
- `lablink fetch` downloaded the gold mapping from mimic-code `main`, which
  changed three codes on 2026-11-23 (commit 33b7cf4): the local file's SHA-256
  equals the file at commit 9d2d4dc, not at `main`, so a grader would have
  scored against a different gold file.
- No code wrote `results/rerank_movement.json`, which the report and Isabel's
  issue-4 notebook read; `environment.yml` lacked matplotlib and Jupyter for the
  notebooks (and scipy, joblib, reportlab used by tools).
- `tools/dictionary/pegasus/prompt_run.sbatch` needs a container helper that is
  not in this repository, so the LLM runs could not be repeated from it.

**What was generated:** `reproduce.sh` (default mode without LOINC, `--loinc
ZIP` rebuilds every non-LLM stage from the grader's own download);
`tools/reproduction/` (`export_tables.py`, `compare.py`,
`compare_tables.py`); the `reproduction/` package (per-item stage outputs with
LOINC codes and scores only, the LLM's text replies blanked, run records with
paths cut to file names, the catalog's codes, and the reference result files);
`lablink movement` and `lablink confidence` (rebuild their tables from saved
runs); the pinned and hash-checked `lablink fetch`; the error table on a
codes-only catalog; the leak audit without LOINC (its prompt check still needs
the release); `tools/dictionary/run_llm.sh` (the six gemma4:31b runs against
any Ollama server); the grader README; `docs/local_llm.md` (moved from the
README, unchanged); `.mailmap`.

**Errors hit, in the fresh clone, and the fixes:**
- `Error: Invalid value for '--queue': Path 'results/labeling_queue.json' does
  not exist.` The queue is git-ignored (LOINC names); `annotations check` also
  accepts the miss table it was made from, so `reproduce.sh` passes that.
- `TypeError: expected string or bytes-like object, got 'NoneType'` in
  `build_report.py`: the LOINC version was read from the zip path, which a run
  without LOINC does not have. The codes file now carries the release in its
  name (`catalog_codes_Loinc_2.83.parquet`) and the report reads it there.
- `KeyError: 'absent_by_status_classtype'`: that table needs the LOINC table;
  it is now a visible `[PENDING]` marker without it, not a crash.
- `FileNotFoundError: results/candidates_adjudicate_dev.parquet` in
  `build_proposals.py` during `--loinc`: the saved runs are now restored before
  the rebuild.
- `Error: decisions without a proposal in results/dictionary (rebuilt from
  other inputs?): specimens 36`: the specimen review rows had been built with
  `--data-dir` (adding the analytes only dev items name); the README omitted
  it. `reproduce.sh` and the README now pass it.

**How verified:** a fresh clone and a new conda environment built from
`environment.yml`: `bash reproduce.sh` exits 0 with every reference file
reproduced. `rerank_movement.json` and both confidence tables rebuilt from the
saved runs equal the original files exactly. The live network test passes on
the pinned URLs. A Sonnet subagent, told to follow only the README as a
grader without LOINC, ran it with no errors and spot-checked three report
numbers and the ablation table against their files. `bash reproduce.sh
--loinc` with LOINC 2.83 in the same fresh clone (11 min on an Apple M3) rebuilt
the six stage tables identical to the committed ones, with the same first code
on every item. It reproduced every reference file once the comparison ignored
run times and allowed float32 noise (absolute 1e-5): torch 2.15 against 2.14
moved cross-encoder scores in the sixth decimal. A scan
of every blob in the history found no API keys or tokens, no file under
`data/` or `results/`, and LOINC long names only in
`annotations/error_labels_retrieval.tsv` (as labelled), a few test fixtures
and two quotes in this log. `ruff check src tests tools` clean, `pytest` 284
passed.

**Rejected or not done:** committing the LOINC table or the LLM replies
(they quote LOINC names); committing the two public inputs (they are fetched,
pinned and hash-checked instead); rewriting history to drop the commit e-mail
addresses or the Pegasus login in earlier versions of `push.sh`. The report
draft was not changed: it still says the repository never stores LOINC
content and names `aram-yan/lablink` as the code, which the authors settle in
the final report.

## 2026-12-10: a grader with LOINC and a GPU can ask the LLM again (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** "what if grader wants to download loinc, and use gpu? can he
choose that path?" Then "push it and make the repo public", and, while the
end-to-end test ran: "do not run local llm on this machine".

**What was generated:** `reproduce.sh --llm` (with `--llm-model` and
`--llm-prompts main|all`): after everything `--loinc` does, it asks the LLM again
through `tools/dictionary/run_llm.sh` and prints the new answers beside the saved
ones; `tools/reproduction/check_ollama.py` (fails in seconds when the server or
the model is missing, before the rebuild); `tools/reproduction/compare_llm.py`
(share right first, share abstained and same answer, saved vs rerun, on the
items the rerun asked, plus the dev/test table with the keep-first runs);
`PROMPTS=main` in `run_llm.sh`; `ablation_runs.py` scores whichever prompts were
run; the README section "Your LOINC and your GPU" (Ollama 0.40.16 in Docker, the
GPU-hours summed from the `seconds` of the six saved run records). The LLM step
reports and never fails the script, since LLM runs repeat closely, not exactly.

**How verified:** `pytest` 286 passed (two new tests: `compare_runs` on a
sample, `check_ollama.py` without a server), `ruff check src tests tools` clean.
In a fresh clone with a new environment: `--llm` without `--loinc`, with no
server, and with the model not pulled each stop at once with exit status 2.
`SAMPLE=2 bash reproduce.sh --loinc Loinc_2.83.zip --llm --llm-model qwen3.5:9b`
passed every step before the LLM ("25 of 25 reference files reproduced") and had
made five of the six sample runs with the small stand-in model in the Lima VM
when it was stopped at Aram's instruction, with the VM; `compare_llm.py` did not
run end to end. The rerun's scoring step (`ablation_runs.py` on runs laid out
the way `run_llm.sh` writes them) had reproduced the saved table byte for byte
on 2026-12-09, when `run_llm.sh` also ran a six-run smoke test in the same VM.

**Not done:** no gemma4:31b run on a GPU (none here); no local LLM runs on this
machine from now on, the VM included.

## 2026-12-03: the report draft rewritten on the current results, and a Word export (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** "look at the report draft we have now, and rewrite it
based in the current data we have. make sure not to making up anything and
state clearly which parts are not yet decided by highlighting them. output a
docx document".

**What the AI generated:**
- `docs/report/report.md` rewritten. The Nov 23 draft was built around a
  Claude Sonnet 5.5 test run that was never made (no paid API calls since
  Nov 28); the new text reports the final pipeline of the near-codes branch
  (pull request 14: dictionary queries, learned reranker, `gemma4:31b` with
  keep-first), its test run scored once by the committed protocol, the
  earlier Claude and small local runs as dev-only, and Isabel's issues 1, 3
  and 4. Every number is a placeholder. 40 markers remain open (PENDING 3,
  DECIDE 6, ISABEL 5, DRAFT 2, CHECK 11, CITE 13).
- `tools/report/build_report.py`: `--results-dir` repeatable (first match
  wins), so the near-codes worktree's `results/dictionary_apply/` is read
  where it was built; the values and tables of the final runs, the prompt
  comparisons, the score bands, the dictionary, issue 3 and issue 4; the
  files read are written into the built file.
- `tools/report/to_docx.py` (standard library only; no pandoc, node or
  python-docx on this Mac): the built markdown as a Word file, markers
  highlighted (yellow: not decided or not done; turquoise: to verify), a
  legend with counts, an appendix listing every open item, and the source
  files. `tests/test_to_docx.py`.
- Isabel's outputs `threshold_rerank_hybrid.json`, `threshold_curve.tsv`
  and `error_categories_by_stage.tsv` in the git-ignored `results/`, made by
  running the code of her two notebooks (branches `review-threshold` and
  `error-categories-by-stage`) unchanged except for the plotting.

**Errors quoted:** running her notebooks in the conda env failed with
"ModuleNotFoundError: No module named 'matplotlib'"; the plotting calls were
stubbed instead of installing anything, since the plots carry no numbers. The
docx skill's XML validator failed with "ModuleNotFoundError: No module named
'defusedxml'", so the file was not checked against the schema.

**Corrected or rejected (by the AI, checking its own sentences against the
tables before keeping them):** "Retrieval, not the LLM, now limits accuracy"
was wrong (test: the gold code is shown for 0.830 of items, the pipeline is
right for 0.563, so more is lost in choosing than in retrieving) and was
reversed; "declined instead of giving a wrong code" claimed more than the
data shows and was cut; "a local open-weights model is enough" was replaced
by what was and was not tested; "the LLM declined on most items" where the
gold code was not shown became "about half" (test 35 of 70); "in a virtual
machine on a laptop" lost "on a laptop", which the log does not say; an
example of an AI error that is not in this log was dropped from the report's
list.

**How verified:** her notebooks' outputs match her pull requests (best
precision 0.707 at margin 1.95 with 75 items; 178 of 673 misses fixed, 495
left). The build fills every placeholder (no pending values) and finds no
digits typed into the prose. `pytest` 158 passed, `ruff check tools/report
tests` clean. The Word file's parts all parse, and Quick Look renders it
with both highlight colours, the tables and the appendix.

**Not done:** not opened in Word itself; no schema validation; references
still unverified (marked CHECK); nothing committed; the class presentation
was not rebuilt with Isabel's results.

## 2026-12-03: suggested answers to the report's open items, and a review page for Isabel (Aram)

**Model:** Claude Opus 5.5 via Claude Code; one subagent (same model) checked the references.

**Prompt / ask:** "for each of the open items add the best possible answer. transform this docx into an html. and let Isabel confirm each suggestion or write her own option instead. I'll share that artefact with her to finalize the report."

**What the AI generated:**
- `docs/report/open_items.md`: a suggested answer, with its reason, for each of the 40 open items. Its numbers are placeholders filled by `tools/report/build_report.py`, which now also builds this file; new values for the counts the suggestions use.
- `tools/report/to_review_html.py` and `tools/report/review_page.html`: the built report as a page, each open item numbered and highlighted with a card under it (accept the suggestion, or write your own, plus a note). Answers go to the artifact's database, one document per reviewer (`answers/<reviewer id>`); everyone signed in reads all, each writes only their own, the owner may tidy. Published privately as https://claude.ai/artifact/GYWAqh4rDWHoNEgMvjd8wz. `tests/test_to_review_html.py`.
- Reference check: every reference checked against PubMed, Crossref, the ACL Anthology, arXiv, PhysioNet or the project's own page, plus the citations still missing (Friedman 2001 and scikit-learn for the learned reranker, the Gemma 4 technical report) and the MIMIC-IV claim in the introduction.

**Corrected or rejected:** the proposal's "MIMIC-IV removed LOINC codes because the mappings were unreliable" is only partly supported: the v2.0 release notes give collaborative improvement as the reason, after errors were reported (mimic-code issue #938); the suggestion uses that wording. "Audits have found frequent errors" overstates Lin et al. 2010; the suggestion quotes its counts. The draft's FAISS citation is the GPU paper, but LabLink uses the CPU index; the suggestion cites the FAISS library paper. "Twelve" references corrected to thirteen before publishing.

**Found on the way:** the gold file in `data/raw/` is the mimic-code version before commit 33b7cf4 (2026-11-23), which restored two spreadsheet-mangled gold codes (items 51643 and 51777, both dev). Checked by comparing the local file's git blob with both upstream versions; these are the two "not in the release" gold codes of the recall ceiling. A fresh `lablink fetch` would get the corrected file, so the reproducibility suggestion is to pin the fetch to the scored commit.

**How verified:** every item matched to exactly one suggestion (the build stops otherwise); the filled numbers read against the tables; three PubMed records re-checked directly; the page rendered locally in light and dark at desktop and narrow widths; the database rules tested with the artifact tools (a contributor-level write to another reviewer's document refused, a view-level read allowed, an owner probe written and deleted). `pytest` 160 passed, `ruff check src tests tools` clean.

**Not verified:** the page inside claude.ai (the browser pane was not signed in), so saving from the page itself is untested; Isabel's view of it.

## 2026-12-03: every suggested reference opened at its source in Chrome (Aram)

**Model:** Claude Opus 5.5 via Claude Code, driving Aram's Chrome (Claude in Chrome).

**Prompt / ask:** "verify each suggested reference you have by opening it in chrome and looking into text. if you have any blocks, let me know, and I'll pass captchas for you, do not fall back".

**Checked:** the 13 references and the supporting pages behind the suggestions: publisher pages (Oxford Academic, Nature, NEJM AI, Project Euclid, PLOS, JMLR, Emerald, IEEE Xplore, ACM DL), PubMed Central, the ACL Anthology, arXiv, PhysioNet (the demo's "cite as" text and the MIMIC-IV v2.0 release notes), GitHub (mimic-code README and issue #938, the FAISS and Apptainer READMEs), scikit-learn, the Gemma 4 model card, Ollama and Hugging Face. Four browser checks (PMC, NEJM AI, Oxford Academic, Emerald) cleared on their own; none needed Aram. The Wayback Machine was refused by the session's permission check and was not tried another way.

**Corrected:** Robertson and Zaragoza is volume 4(1-2):1-174 (2009) on the DOI's publisher page and Crossref record, not the 3(4):333-89 the earlier check had kept; the PhysioNet platform paper's issue number was dropped (the article page gives none); the claim that Ollama's `gemma4:31b` tag does not state its build was wrong (its llama.cpp build is 30.7B parameters, Q4_K_M, digest 17ba34c06c80), so the suggestion now asks Aram to confirm the build on Pegasus. Cormack et al. gained the conference dates and ACM's place of publication.

**Not verified:** which `gemma4:31b` build ran on Pegasus (not recorded in the run files).

## 2026-12-03: class presentation updated with Isabel's issues #3 and #4 (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** "now look at the commits from isabel in github and update the presentation html accordingely".

**What the AI did:** read Isabel's merged pull requests #15 (review threshold) and #16 (errors by stage) and her edits to `docs/error_analysis.md` and `AI_USAGE.md`; reran the code cells of both notebooks as merged on `main` (plots stubbed, since matplotlib is not in the env) and compared their outputs with the files in `results/`. Then rebuilt the presentation (`learn/class-presentation/`, not committed): the review scene now draws her margin curve for thresholds where at least 50 items skip review, with the 80% target and her best point, and states her answer; the errors-by-stage scene shows, per category, the misses the cross-encoder moved into the top 5 and those left, plus the 79 items reranking pushed out of the top 5 (from `rerank_movement.json`); the takeaways gain one line for each issue. `build_data.py` reads the two extra files and stops if 495 labelled + 79 new misses do not equal the 574 rows of `errors_rerank.tsv`.

**Corrected before keeping:** the total row's bar was drawn on the category scale (673 of 344, twice too wide); a chart label sat on the precision line; the bars stacked under their labels at the figure's width, making the scene taller than the screen.

**How verified:** her notebooks reproduce `threshold_rerank_hybrid.json`, `threshold_curve.tsv` and `error_categories_by_stage.tsv` byte for byte; her category counts and calibration agreement (7 of 50, kappa -0.014) match `results/annotation_check.json`; each scene stepped through in the browser pane, no console errors.

**Published:** at Aram's go-ahead ("Publish it"; the artifact's link had been made public), to the same artifact; the served file's SHA-256 matches the local page. **Not verified:** the page inside claude.ai itself.

## 2026-12-03: making sure Isabel can answer on the review page (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** "make sure Isabel can accept the suggestions in the report".

**Found:** the review page's link had been made public. Its database lets a reviewer save only with Contributor or Editor access: a write at Viewer level was refused and one at Contributor level allowed (tested with the artifact tools, then deleted). The project's notes record that a public link turns an outside Editor read-only, and the page disabled every Accept button for anyone who could not save, so on a view-only share Isabel could not answer at all.

**What the AI changed:** `tools/report/review_page.html` now keeps each answer in the reviewer's browser first and removes it from there once the shared save succeeds. Without the right to save (view-only, signed out, or a refused save) the buttons still work, the top of the page says the answers are kept in this browser, and "Copy my answers" gives the text to send. On a later visit with the right to save, the kept answers are written to the reviewer's shared document in one save, and a newer shared answer is never overwritten by an older one kept in the browser. Republished to the same artifact; the report text did not change.

**How verified:** in the browser pane, with a stand-in for claude.ai's runtime (built in the git-ignored build folder, then deleted): view-only (answers kept, nothing written), a refused save (answer kept, page switches to keeping answers locally), and edit access with two answers already kept in the browser plus one older shared answer (one write with all three, browser copy emptied), then a normal save and a clear. `pytest` 160 passed, `ruff check src tests tools` clean; the answer store holds no documents after the test.

**Not verified:** the page on claude.ai as Isabel. Who the page is shared with, and at which role, can only be changed or seen by Aram in its share menu.

## 2026-12-03: report draft and class presentation aligned (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** "now make sure that the report is aligned with the presentation too".

**Compared:** every claim and number of the built report (`docs/report/build/report.md`) against the presentation's scenes, captions and takeaways (`learn/class-presentation/index.html`, git-ignored), with `CHECKPOINTS.md` as the source for the review rule. Every number shown on both agreed; the differences were in wording, in which part (dev or test) a takeaway used, and in notes made stale by Isabel's merges.

**Report changed:** the two ISABEL notes and the data-availability note no longer say pull requests #15 and #16 are unmerged (merged 2026-12-03; #14 still open, mergeable); the issue #4 paragraph gives the misses after the cross-encoder (673 to 574, new placeholder `misses_after_rerank` from `results/errors_rerank.tsv`), as the presentation and `docs/error_analysis.md` do, and says no reranker can return a code "not in the catalog" instead of "never retrieved". Matching suggestions in `docs/report/open_items.md` updated.

**Presentation changed (it was wrong on these):** it said only "the unsure ones" go to a person, where `CHECKPOINTS.md` and the report say every code does (the unsure first); "before tuning anything" the test set was locked, though the first three stages were built before the split; "rerankers" were tuned on dev (only the learned one was); the leak audit "checks the prompts" (only the earlier runs'); "nearly doubled" for 0.290 to 0.510, now "the largest single gain", as in the report; the dictionary's contents left out the analyte relations; "the prompt" for the three prompts; and the takeaways mixed dev and test numbers without saying so; they now use the test numbers of the report's abstract (22%, 51%, 56%, 15% not among the 50 candidates). The typed "0.4" in the test scene is now read from the data like the other numbers.

**How verified:** report rebuilt (no unfilled placeholders, no typed numbers), Word file and review page rebuilt, `pytest` 160 passed, `ruff check src tests tools` clean; the presentation's changed scenes read back from the page in the browser pane, no console errors.

**Published:** both pages, at Aram's go-ahead ("Publish both"); each served file's SHA-256 matches the local page. By then the review page was no longer public but private to its owner.

## 2026-12-09: class presentation waits for Play (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** "right now the class presentation animations are playing by default. change the default setting to stop and wait till the play button activation. let each next step appear after 3 seconds in automatic mode".

**What the AI changed** (`learn/class-presentation/index.html`, git-ignored, and its README): every figure, and the pipeline figure at the top, now loads at its first step and waits; scrolling a figure into view no longer starts it, and the arrow keys move to a scene and set its figure back to the start. Pressing Play shows the first step at once and each next one 3 seconds after the previous one has fully appeared (one constant, `STEP_MS`, replacing 44 per-step pauses of 1.2 to 3.4 s); play still loops until paused, and a playing figure pauses when it scrolls out of view.

**How verified:** in the browser pane: after load every figure read step 0 and not playing, and none started after being scrolled into view and left for 4 s; after Play, a figure's steps changed at 0.0, 3.0, 6.0 and 9.0 s, and the pipeline figure stepped every 3.0 s after its first wait; Pause stopped both; no console errors.

**Published:** at Aram's go-ahead ("Publish it") to the same public artifact; the served file's SHA-256 matches the local page.

## 2026-12-14: Isabel's answers put into the report, and the review form cut to what is left (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** "update the report with the new repo link. and check if Isabel has
submitted anything", then "put her answers into the report. fix the points you've
found, update the form, so I can work on just the remaining ones".

**What was done:**
- Data and code availability now names https://github.com/aram-yan/lablink-pubh6854
  and what `reproduce.sh` (default, `--loinc`, `--llm`) lets a reader do; the markers
  on the private repository and on pull request #14 went with it.
- Isabel's 24 answers on the review page (saved 2026-12-12) were applied: accepted
  suggestions as suggested, her own words where she wrote them, her typed figures
  replaced by placeholders (`{{n_misses}}`, `{{calibration_n}}`, and the new
  `{{cryptic_misses}}` and `{{cryptic_still_missing}}` from
  `results/error_categories_by_stage.tsv`).
- Points of hers that were corrected, each told to Aram: the limitation that put
  the new misses on the LLM (they came from the cross-encoder,
  `results/rerank_movement.json`); a citation of the embedder to a third-party
  GitHub copy (now the Sentence-BERT paper and the official Hugging Face card);
  her question whether gradient boosting needs a reference (yes: Friedman 2001 and
  scikit-learn, which the learned reranker uses); the cross-encoder cited by its
  card only (now the paper and the card); her discussion paragraph, which stopped
  mid-sentence (completed with "no stage, the LLM included, was accurate enough for
  its codes to be accepted without review"); her feature sentence, joined into one
  sentence with "LOINC category" read as "LOINC family".
- Also fixed: "the repository ... never stores LOINC content" (it keeps codes and the
  labellers' names, not the table); the fresh-clone re-run marked done, with what
  `reproduce.sh` showed; the Data section names the pinned gold version and its two
  mangled codes (items 51643 and 51777, both dev, checked by diffing the two upstream
  versions).
- Citations are now keys (`[@lin2010]`) that `tools/report/build_report.py` numbers in
  order of first citation (`number_citations`, three new tests), so accepting a
  pending reference no longer means renumbering by hand. The two unanswered
  references (Cormack et al., the Gemma report) are in the list with their markers
  kept for confirmation.
- `docs/report/open_items.md` keeps the 13 items no one has settled; the review page
  was rebuilt from it (with the search description the artifact server asks for) and
  republished to the same artifact.

**How verified:** each of the 28 text replacements matched exactly once; the build
reports 13 markers (CHECK 6, CITE 2, DECIDE 3, PENDING 2), equal to the 13 open items,
with no typed digits and no uncited entry; the built report shows the numbered
citations and Isabel's figures filled from the results files; `to_review_html.py`
matched every item to its marker; the published page's SHA-256 equals the local
build's; `pytest tests/test_build_report.py` passed.

**Not done:** the 13 open items; committing this report work; the Word export.

## 2026-12-14: the final draft, its style and references checked, and a package for Isabel (Aram)

**Model:** Claude Opus 5.5 via Claude Code.

**Prompt / ask:** "check my answers and create a final draft. then check that draft
against the writing preferences I have for all the sessions. then check the existence
of all the cited links. then make sure that the references are correct and fully
related to the cited article. after all those steps prepare all the parts of the
future submission to send to Isabel for the final check". Aram supplied the writing
preferences in the session; they were saved to memory for later sessions.

**What was done:** Aram's 13 answers on the review page (all "accept") were checked
before use: the MIMIC-IV release notes (v2.0, 12 June 2022) and mimic-code issue #938
confirm the sentence on the removed `loinc_code` column, and both were added as
references; the final list is stage 5 of `tools/dictionary/pipeline_lists.py`, so the
specimen defaults (stage 3 only) are indeed not used; the "which model did which part"
sentence matches the model lines of `AI_USAGE.md`. The suggestions that needed work
not possible today were applied as their own fallback texts (the leak audit and the
review session as limitations; the Gemma build as Ollama's library listing, since the
run files do not record it). The draft has no open markers. The style pass removed
colon reveals, "X, not Y" contrasts and a short aphoristic opener, wrote the
Discussion as paragraphs with one idea each, and removed repeated statements (one of
Isabel's sentences repeated the Results). The Word export drops its legend and the
open-items appendix when nothing is open.

**How verified:** every DOI is registered (doi.org handle API), every PMID, PMCID and
arXiv id resolves, and every URL returns HTTP 200. Each entry was compared with the
publisher's record: Pollard et al. gained its issue and full initials, scikit-learn its
issue and link; the Sentence-BERT pages stay 3982-92 as on the ACL Anthology page,
where the DOI record says 3980-90. The Lin et al. figures and the Soroush et al.
conclusion were read in their PubMed abstracts. Crossref and PubMed show no
retraction or expression of concern (the MIMIC-IV data paper has two author
corrections). Scite could not be used (no paid plan). The build reports no markers,
no typed digits and no uncited entries; `pytest` of the report tools passed.

**Not done:** committing the report work and these log entries to the submission
repository; that follows Isabel's check.

# Isabel

## 2026-11-20 - 2026-11-25: Verifying if two tests were the the same for error analysis

**Model:** Gemini 4 Hydrogen via Google Search.

**Prompt / ask:** Can you tell me if these two tests are clinically the same? 

Ex. Hemoglobin F and  APT Test

**Result** Gemini would provide either a yes or no result with explanations between tests.

Ex. No, Hemoglobin F (HbF) and the APT test are not the same thing—one is a protein, and the other is a lab test that checks for it.
• Hemoglobin F (HbF): This is a type of hemoglobin (the oxygen-carrying protein in red blood cells). It is the main form of hemoglobin in a fetus during pregnancy and normally drops to very low levels by around 6 months after birth.
• APT test (alkali denaturation test): This is a quick test used on a newborn's bloody stool, vomit, or diaper to tell if the blood came from the baby or from swallowed maternal blood (such as during birth or breastfeeding).
How they connect:
The APT test relies on a chemical trait of Hemoglobin F. When sodium hydroxide (an alkali) is mixed with the sample, adult hemoglobin breaks down and turns yellow-brown, while Hemoglobin F resists breaking down and stays pink—pointing to blood from the baby.

**Verification + Limits:** Generally unfamiliar with these tests, so in order to verify if google was correct I followed the citation links. 26 out of 26 tests were correctly catergoized as eihther the same or different tests. The verification took a substantial amount of time. 

## 2026-12-2: Help with coding for Issue 3 - Threshold & Plotting

**Model:** ChatGPT 

**Prompt / ask:** Can you give me a pseudo code outline for identifying thresholds for determing if a lab item can skip human review?


**Result** 
###  Load dataset and filter to development items

###  Generate margin thresholds in increments of 0.05

###  For each threshold:
    ####  Select items eligible to skip human review
    ####  Calculate number of automatically accepted items
    ####  Calculate automatic acceptance rate
    ####  Calculate precision among accepted items
    ####  Calculate proportion of incorrect items caught by review
    ####  Store results

###  Convert results into a dataframe
###  Export threshold table as TSV

###  Plotting:
    ####  Plot precision against threshold
    ####  Plot automatic acceptance rate against threshold
    ####  Add axis labels, title, and legend
    ####  Save figure as PNG

###  For each target precision (0.95, 0.90, 0.80):
    ####  Filter thresholds with at least 50 accepted items
    ####  Find smallest threshold meeting target precision
    ####  Record None if no threshold qualifies

###  Identify highest achievable precision with at least 50 items

###  Export final results as JSON

**Verification + Limits:**  Ran the notebook locally and verified that only the 961 development items were included. Compared with instructions given by Aram. 

**What was kept** This was actually a very helpful outline for my problem. It was a little vague, but for the most part helped establish a skeleton for the threshold code. 

2026-12-2: Help with coding for Issue 4 - Rerank Resuls

**Model:** ChatGPT 

**Prompt / ask:** Can you give me a pseudo code outline for identifying which errors the reranker successfully resolves? I need a TSV and a bar chart with the results, with how man missing per category before and after ranking. 


**Result**
###  Load retrieval misses, reranking misses, hand labels,
###  and reranker movement statistics

###  Join error category labels onto both miss tables by itemid

###  Identify original retrieval misses that:
    # Were fixed by reranking
    # Remain missing after reranking

###  Identify new misses introduced by reranking
###  Keep newly introduced misses separate from labeled misses

###  For each error category:
    ####  Count misses after retrieval
    #### Count labeled misses after reranking
    ####  Count misses fixed by reranking
    ####  Count unresolved misses
    ####  Calculate fix rate

###  Convert results into a summary dataframe
###  Export summary table as TSV

### Plotting:
    # Create grouped bar chart comparing retrieval and rerank misses
    # Add axis labels, title, and legend
    # Save figure as PNG

###  For each category of remaining misses:
    ####  Count items with gold code within the top 50
    ####  Count items with gold code outside the top 50

###  Identify unresolved cryptic items
###  Determine how many cannot be fixed using the existing candidate set

### Verify totals against reranker movement statistics

###  Interpret which categories benefit from reranking
### Identify potential retrieval, LLM adjudication, and human review cases


**Verification + Limits:**  Ran the notebook locally and verified that the category counts matched the 673 original retrieval misses and the reranker movement statistics (178 fixed, 495 remaining, and 79 newly introduced misses). Compared pseudocode to Arams instructions and went back and forth with ChatGPT as needed.

**What was kept** Similar to code for issue 3, this was actually a very helpful outline for my problem. 

