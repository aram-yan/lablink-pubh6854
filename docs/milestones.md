# Milestones

From the approved proposal (Oct 7, 2026), with status. Course dates:
progress check-in Nov 11 (in class, Week 12 practical), presentations Dec 7
and Dec 9 (8 min + 2 min Q&A), final report and code Dec 14.

| By | Milestone | Owner | Status (2026-11-01) |
|---|---|---|---|
| Oct 17 | Repo scaffolded; LOINC downloaded and catalog built; baseline retrieval returns candidates | Aram | Done Nov 1 (late): LOINC 2.83 catalog built, `lablink retrieve` returns candidates |
| Oct 31 | Reranker + evaluation harness working; first precision numbers | Aram / Isabel | `evaluate.py` metrics implemented and unit-tested; retrieval-only numbers in `results/metrics_retrieval.json`; reranker pending |
| Nov 11 | LLM stage + ablation done; working MVP for check-in | Aram / Isabel | not started |
| Nov 25 | Human-in-the-loop review loop, DuckDB layer, error analysis complete | shared / Isabel | `db.py` schema done; `lablink errors` writes the miss table and recall ceiling for any stage; review CLI pending |
| Dec 5 | Report draft and slides | shared | not started |
| Dec 7-9 | Presentation | shared | |
| Dec 14 | Final report (with Contributions section) and code | shared | |

## Immediate next steps

1. ~~Aram: LOINC zip in `data/raw/`, `lablink build-catalog`~~ done Nov 1.
2. ~~Aram: `Retriever.build/search` (all-MiniLM-L6-v2 + FAISS IndexFlatIP),
   `lablink retrieve`, `results/metrics_retrieval.json`~~ done Nov 1.
3. Isabel: `lablink evaluate` command wrapping `evaluate.py` for the
   reranked and adjudicated candidate tables (`lablink errors` already covers
   the error-table export); the candidate-table schema is fixed in
   `retrieve.CANDIDATE_COLUMNS`.
4. ~~Both: first ablation row (retrieval only) before Nov 11~~ v1 and v2
   retrieval rows in `results/metrics_retrieval_v1.json` and
   `results/metrics_retrieval.json`.
5. Aram: cross-encoder reranker over the 50 retrieved candidates.
