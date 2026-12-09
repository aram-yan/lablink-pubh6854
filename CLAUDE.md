# LabLink: project instructions for Claude Code

Final project for PUBH 6854 Applied Computing in Health Data Science (GWU,
Fall 2026, instructor Matthew Bendall). Team: Aram Ghulijanyan (architecture,
retrieval + LLM stages, integration) and Isabel Berdecio (evaluation harness,
ablation, error analysis). Database layer and review CLI are shared.
Proposal: `docs/proposal/LabLink_proposal.pdf` (approved; text source in
`build_proposal_pdf.py` next to it). Course spec lives in the `project/`
folder of the course repo clone (`requirements.md`, `rubrics/`). The clone
is in OneDrive at `Desktop/Bioinformatics PhD/12. Applied Computing in
Health Data Science/applied-computing-HDS/`, below
`~/Library/CloudStorage/OneDrive-Personal/` on the MacBook and below
`C:\Users\Aram\OneDrive\` on the Windows computer.

## What LabLink does

Maps free-text hospital lab items (MIMIC-IV demo `d_labitems`: label, fluid,
category) to LOINC codes with a staged pipeline, scored against the curated
MIMIC mapping:

1. `normalize`  regex/abbreviation normalisation of labels
2. `catalog`    build the local LOINC catalog (lab-class, active codes)
3. `retrieve`   sentence-transformers embeddings + FAISS top-k candidates
4. `rerank`     cross-encoder reranking of the candidates
   `learned_rerank` gradient-boosted reranker trained on dev gold (folds
                grouped by gold code), then the label's result-type cues.
                Queries can be rewritten first with the reviewed label
                dictionary (`approved_dictionary`; decisions committed in
                `tools/dictionary/decisions.json`, the rest rebuilt from LOINC)
5. `adjudicate` optional LLM stage; it may ONLY choose among retrieved
                candidates (or abstain), never emit a code that is not a
                candidate. This is a design invariant, keep it.
                `--keep-first-from` keeps the reranker's first code without
                asking the model when its score is high enough
6. `evaluate`   precision@1 / precision@5 per stage (ablation) + error analysis
7. `review`     human-in-the-loop CLI for low-confidence mappings
8. `db`         DuckDB store for catalog, predictions, review decisions

## Data (verified 2026-11-01)

| What | Where | Committed? |
|---|---|---|
| Input: `d_labitems.csv.gz` (1,622 items) | https://physionet.org/files/mimic-iv-demo/2.2/hosp/d_labitems.csv.gz (ODbL, open) | no, fetched by `lablink fetch` |
| Gold: `d_labitems_to_loinc.csv` (1,630 rows, all LOINC, no duplicate itemids) | https://raw.githubusercontent.com/MIT-LCP/mimic-code/9d2d4dc6cbd40cf353de6e4dee6dfaae084b31a8/mimic-iv/mapping/d_labitems_to_loinc.csv, pinned since 2026-12-09: every result was scored on this version, and `main` changed three codes on 2026-11-23 (commit 33b7cf4). `lablink fetch` checks both inputs' SHA-256 (itemid column is literally named `itemid (omop_source_code)`; code is in `omop_concept_code`) | no, fetched |
| LOINC table (`Loinc.csv` inside the LOINC zip) | https://loinc.org/downloads/ , free registration; licence forbids redistribution | NEVER commit; user drops the zip in `data/raw/` |

Gold coverage measured 2026-11-01: 1,373 of the 1,622 demo items have a gold
LOINC code; 28 items are absent from the gold file; the rest are present
without a code. Evaluate on the 1,373; report the others separately.

## Working rules

- Environment: conda env `lablink` from `environment.yml` (conda-forge only).
  Run things with `conda run -n lablink ...` or after `conda activate lablink`
  (Terminal on the MacBook, Git Bash on the Windows computer; `conda activate`
  does not work in PowerShell there).
- Tests: `pytest` from the repo root. Tests must run offline; network tests
  carry `@pytest.mark.network` and are deselected by default.
- Style: `ruff check src tests tools` clean; modules small and single-purpose.
- Never commit anything under `data/` or `results/` except `.gitkeep`
  and `README.md`. Never commit LOINC names or other LOINC text, or API keys.
  Exception decided by Aram on 2026-12-09 for the course submission:
  `reproduction/` holds codes-only per-item stage outputs and the reference
  result files, written by `tools/reproduction/export_tables.py`, so a grader
  without a LOINC licence can reproduce every number (`bash reproduce.sh`).
  Re-export after any reported run changes; `bash reproduce.sh` must end with
  exit status 0 before a submission push. The Anthropic key
  is `ANTHROPIC_API_KEY`, read from a git-ignored `.env` file at the repo
  root (template: `.env.example`) or, without one, from the environment.
- AI assistance log: `AI_USAGE.md`, same standard as the labs: quote the
  exact error, ask what it means before asking for a fix, say how the fix
  was verified, record rejected suggestions. Append an entry whenever an AI
  suggestion is accepted, corrected, or rejected.
- Numbers in README/report must come from files in `results/` produced by
  code in this repo. Do not type numbers from memory into prose.
- Dev / test split: `tools/evaluation/split.json` (from `lablink split`,
  seed 6854, 30% test stratified by fluid and category) is fixed; do not
  redraw it. Rules, abbreviations, prompts and thresholds are developed and
  tuned on dev items only; test items are reported once, in the final
  report (`lablink ablation-by-split` -> `results/ablation_by_split.tsv`).
  Retrieval v2, rerank and the BM25 hybrid were developed before the split
  existed, while looking at every item, so say so wherever their test
  numbers appear. The dictionary, learned reranker, prompts and the
  keep-first threshold were developed on dev only; their test runs were
  scored once on 2026-11-30 by the protocol in
  `tools/dictionary/score_prompt_runs.py` and are spent: change nothing in
  them before the report.
- Commit small and often; the rubric scores commit history (15% of code).
  Commit messages: imperative, one line, body only if needed.
- Dates: check-in Nov 11 (in class), presentation Dec 7 or 9 (8 min + 2),
  final report + code Dec 14. Milestones in `docs/milestones.md`.

## Team workflow

- Isabel works without Claude Code (Excel/Sheets, a text editor, Jupyter).
  Her tasks are GitHub issues labelled `isabel`; write them so they need no
  AI tooling and no LOINC download unless stated. Do not assume she has the
  conda env until an issue says it is needed.
- Ownership. Aram: `src/lablink/{normalize,catalog,retrieve,rerank,adjudicate,
  review,db,cli,labeling,annotations}.py`, the dictionary, specimen, result-type,
  learned-reranker and LOINC-structure modules (`lab_dictionary`,
  `approved_dictionary`, `dictionary_review`, `specimen`, `result_type`,
  `query_parts`, `learned_rerank`, `family_retrieval`, `family_eval`,
  `loinc_families`, `loinc_index`, `loinc_browser`, `near_codes`), their tests and `tools/`.
  The automatic error classes in `tools/dictionary/` are Aram's diagnostics; the
  report's error analysis is Isabel's hand-labelled one. Isabel: `annotations/`, `notebooks/`,
  `docs/error_analysis.md`, and evaluation analyses built on `results/`.
  Shared: `README.md`, `docs/milestones.md`, `AI_USAGE.md`, the report.
  Changes across that line go through a pull request, never a direct push.
- `annotations/` holds hand-made labels (tracked in git, they are ground truth).
  `notebooks/` holds analysis notebooks committed with outputs cleared; any
  number they produce is also written to `results/` as a file.
- Hand labels in `annotations/` outrank automatic rules: an error classifier
  is validated against them, not the other way round.
- `AI_USAGE.md` entries are tool-agnostic: model or tool name, what was asked,
  what was kept, what was rejected, how it was checked. "No AI used" for a
  task is a valid entry.
- Git-ignored inputs Isabel needs (`results/*.tsv`, metrics JSON) are sent to
  her directly; the LOINC catalog parquet is LOINC-derived and is shared only
  privately, never through the repo.

## Labelling tool

Issue #1 (hand-labelling the 673 retrieval misses) is done in a private
claude.ai artifact with a shared database, not by emailing files:
https://claude.ai/artifact/DBw9Ws8roy3tHvTHM6yZyQ

- Access: private, shared with Isabel by email invitation as Editor. Never
  add a public link: every row shows LOINC long names, and a public link also
  turns an outside Editor read-only. Viewers must be signed in to claude.ai;
  signed-out visitors get no database.
- Source: `tools/labeling/index.html` (the page, no build step) and
  `tools/labeling/calibration_ids.json` (50 itemids, seed 6854, committed).
  The page loads `labeling_queue.json` and `calibration_ids.json` published
  next to it. `results/labeling_queue.json` is git-ignored (LOINC names).
  Code: `src/lablink/labeling.py` (`lablink export-queue`) and
  `src/lablink/annotations.py` (`lablink annotations check`).
- Database: collection `labels`, doc id = itemid, fields `category`, `note`,
  `reviewer`, `reviewer_id`, `labelled_at`, `itemid` (one main label per
  item, last save wins). Collection `calibration`, doc id
  `<itemid>--<reviewer slug>` (the viewer's opaque id when the name has no
  Latin letters), same fields, one per item and reviewer, so two reviewers
  never overwrite each other.
- Republish after a queue change: `lablink errors` (retrieval), then
  `lablink export-queue`, then publish with the Artifact tool:
  `file_path` `tools/labeling/index.html`, `url` the artifact URL above,
  `files` `{"labeling_queue.json": "results/labeling_queue.json",
  "calibration_ids.json": "tools/labeling/calibration_ids.json"}`, and no
  `capabilities` (omitting it keeps db, user and downloads). Labels survive
  republishing. Once calibration labelling has started, keep the committed
  50 ids: rerun `export-queue` with `--calibration-out` pointing elsewhere.
- Sync step: read the artifact db collection `labels` with ArtifactData and
  write `annotations/error_labels_retrieval.tsv` (input columns +
  error_category, note, reviewer, labelled_at), sorted by itemid, then
  commit. Input columns are those of `results/errors_retrieval.tsv`, one row
  per queue itemid, blank label cells where an item is not labelled yet; the
  db field `category` becomes `error_category`. Page through the collection
  with `query.limit` 1000 and `query.cursor`. Likewise write collection
  `calibration` to `annotations/error_labels_calibration.tsv` (itemid,
  reviewer, error_category, note, labelled_at), sorted by itemid then
  reviewer. Run `lablink annotations check` before committing; it must pass.
  `annotations/` is Isabel's folder, so the sync commit goes on the
  `error-taxonomy` branch and reaches `main` through her pull request.
