# AI usage

Running log of generative-AI assistance on LabLink, kept to the course
standard: which model, what was generated versus written by us, the exact
errors we hit, what we asked, and how each fix was verified. Entries are
appended as work happens, newest last.

**Models used so far:** Claude (Claude Fable 5.1, Anthropic) via Claude Code,
for scaffolding and code drafting. The pipeline's own LLM stage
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

## Template for new entries

```
## YYYY-MM-DD: <what> (<who>)
**Prompt / ask:** ...
**Error quoted (if any):** ```text ... ```
**What the AI said it meant:** ...
**Fix applied and how verified:** ...
**Rejected suggestions:** ...
```
