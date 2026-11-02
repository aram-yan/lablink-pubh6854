# Milestones

From the approved proposal (Oct 7, 2026), with status. Course dates:
progress check-in Nov 11 (in class, Week 12 practical), presentations Dec 7
and Dec 9 (8 min + 2 min Q&A), final report and code Dec 14.

| By | Milestone | Owner | Status (2026-11-01) |
|---|---|---|---|
| Oct 17 | Repo scaffolded; LOINC downloaded and catalog built; baseline retrieval returns candidates | Aram | Scaffold done Nov 1 (late). LOINC download and `retrieve.py` pending |
| Oct 31 | Reranker + evaluation harness working; first precision numbers | Aram / Isabel | `evaluate.py` metrics implemented and unit-tested; reranker pending; no numbers yet |
| Nov 11 | LLM stage + ablation done; working MVP for check-in | Aram / Isabel | not started |
| Nov 25 | Human-in-the-loop review loop, DuckDB layer, error analysis complete | shared / Isabel | `db.py` schema done; review CLI pending |
| Dec 5 | Report draft and slides | shared | not started |
| Dec 7-9 | Presentation | shared | |
| Dec 14 | Final report (with Contributions section) and code | shared | |

## Immediate next steps

1. Aram: register at loinc.org, download the LOINC table zip to `data/raw/`,
   run `lablink build-catalog`, record the row counts.
2. Aram: implement `Retriever.build/search` (all-MiniLM-L6-v2 + FAISS
   IndexFlatIP), add `lablink retrieve` command, write `results/retrieval_p_at_k.json`.
3. Isabel: `lablink evaluate` command wrapping `evaluate.py`, plus the error
   table export; agree on the candidate-table schema in `retrieve.CANDIDATE_COLUMNS`.
4. Both: first ablation row (retrieval only) before Nov 11.
