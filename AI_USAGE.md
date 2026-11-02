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

## Template for new entries

```
## YYYY-MM-DD: <what> (<who>)
**Prompt / ask:** ...
**Error quoted (if any):** ```text ... ```
**What the AI said it meant:** ...
**Fix applied and how verified:** ...
**Rejected suggestions:** ...
```
