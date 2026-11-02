# LabLink: project instructions for Claude Code

Final project for PUBH 6854 Applied Computing in Health Data Science (GWU,
Fall 2026, instructor Matthew Bendall). Team: Aram Ghulijanyan (architecture,
retrieval + LLM stages, integration) and Isabel Berdecio (evaluation harness,
ablation, error analysis). Database layer and review CLI are shared.
Proposal: `docs/proposal/LabLink_proposal.pdf` (approved; text source in
`build_proposal_pdf.py` next to it). Course spec lives in the course repo
clone at `C:\Users\Aram\OneDrive\Desktop\Bioinformatics PhD\12. Applied
Computing in Health Data Science\applied-computing-HDS\project\`
(`requirements.md`, `rubrics/`).

## What LabLink does

Maps free-text hospital lab items (MIMIC-IV demo `d_labitems`: label, fluid,
category) to LOINC codes with a staged pipeline, scored against the curated
MIMIC mapping:

1. `normalize`  regex/abbreviation normalisation of labels
2. `catalog`    build the local LOINC catalog (lab-class, active codes)
3. `retrieve`   sentence-transformers embeddings + FAISS top-k candidates
4. `rerank`     cross-encoder reranking of the candidates
5. `adjudicate` optional LLM stage; it may ONLY choose among retrieved
                candidates (or abstain), never emit a code that is not a
                candidate. This is a design invariant, keep it.
6. `evaluate`   precision@1 / precision@5 per stage (ablation) + error analysis
7. `review`     human-in-the-loop CLI for low-confidence mappings
8. `db`         DuckDB store for catalog, predictions, review decisions

## Data (verified 2026-11-01)

| What | Where | Committed? |
|---|---|---|
| Input: `d_labitems.csv.gz` (1,622 items) | https://physionet.org/files/mimic-iv-demo/2.2/hosp/d_labitems.csv.gz (ODbL, open) | no, fetched by `lablink fetch` |
| Gold: `d_labitems_to_loinc.csv` (1,630 rows, all LOINC, no duplicate itemids) | https://raw.githubusercontent.com/MIT-LCP/mimic-code/main/mimic-iv/mapping/d_labitems_to_loinc.csv (itemid column is literally named `itemid (omop_source_code)`; code is in `omop_concept_code`) | no, fetched |
| LOINC table (`Loinc.csv` inside the LOINC zip) | https://loinc.org/downloads/ , free registration; licence forbids redistribution | NEVER commit; user drops the zip in `data/raw/` |

Gold coverage measured 2026-11-01: 1,373 of the 1,622 demo items have a gold
LOINC code; 28 items are absent from the gold file; the rest are present
without a code. Evaluate on the 1,373; report the others separately.

## Working rules

- Environment: conda env `lablink` from `environment.yml` (conda-forge only).
  Run things with `conda run -n lablink ...` or after `conda activate lablink`
  in Git Bash. `conda activate` does not work in PowerShell on this machine.
- Tests: `pytest` from the repo root. Tests must run offline; network tests
  carry `@pytest.mark.network` and are deselected by default.
- Style: `ruff check src tests` clean; modules small and single-purpose.
- Never commit anything under `data/` or `results/` except `.gitkeep`
  and `README.md`. Never commit LOINC content or API keys. The Anthropic key
  comes from the `ANTHROPIC_API_KEY` environment variable only.
- AI assistance log: `AI_USAGE.md`, same standard as the labs: quote the
  exact error, ask what it means before asking for a fix, say how the fix
  was verified, record rejected suggestions. Append an entry whenever an AI
  suggestion is accepted, corrected, or rejected.
- Numbers in README/report must come from files in `results/` produced by
  code in this repo. Do not type numbers from memory into prose.
- Commit small and often; the rubric scores commit history (15% of code).
  Commit messages: imperative, one line, body only if needed.
- Dates: check-in Nov 11 (in class), presentation Dec 7 or 9 (8 min + 2),
  final report + code Dec 14. Milestones in `docs/milestones.md`.
