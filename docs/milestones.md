# Milestones

From the approved proposal (Oct 7, 2026), with status. Course dates:
progress check-in Nov 11 (in class, Week 12 practical), presentations Dec 7
and Dec 9 (8 min + 2 min Q&A), final report and code Dec 14.

| By | Milestone | Owner | Status (2026-11-02) |
|---|---|---|---|
| Oct 17 | Repo scaffolded; LOINC downloaded and catalog built; baseline retrieval returns candidates | Aram | Done Nov 1 (late): LOINC 2.83 catalog built, `lablink retrieve` returns candidates |
| Oct 31 | Reranker + evaluation harness working; first precision numbers | Aram / Isabel | Done Nov 1 (late): `lablink rerank` (cross-encoder over the 50 retrieved candidates) and `lablink ablation`; numbers in `results/ablation.tsv` |
| Nov 11 | LLM stage + ablation done; working MVP for check-in | Aram / Isabel | not started |
| Nov 25 | Human-in-the-loop review loop, DuckDB layer, error analysis complete | shared / Isabel | `lablink errors` writes the miss table and recall ceiling for any stage. Nov 20: `lablink load-predictions` writes a stage's candidates and margins to DuckDB and `lablink review` records decisions; the threshold value (#3) and the review itself are still to do |
| Dec 5 | Report draft and slides | shared | not started |
| Dec 7-9 | Presentation | shared | |
| Dec 14 | Final report (with Contributions section) and code | shared | |

## Immediate next steps

1. ~~Aram: LOINC zip in `data/raw/`, `lablink build-catalog`~~ done Nov 1.
2. ~~Aram: `Retriever.build/search` (all-MiniLM-L6-v2 + FAISS IndexFlatIP),
   `lablink retrieve`, `results/metrics_retrieval.json`~~ done Nov 1.
3. Isabel (GitHub issues labelled `isabel`, no Claude Code assumed):
   #1 hand-label the 673 retrieval misses into error categories in the
   labelling artifact, https://claude.ai/artifact/DBw9Ws8roy3tHvTHM6yZyQ
   (private, live since Nov 3; labels sync into
   `annotations/error_labels_retrieval.tsv`, then `docs/error_analysis.md`;
   Aram and Isabel both label the 50 calibration items for an agreement check);
   #3 pick the review threshold from `results/confidence_rerank.tsv`
   (notebook); #4 which categories the reranker fixed, labels x stages
   (notebook). Target for #1: Nov 8, before the check-in.
4. ~~Both: first ablation row (retrieval only) before Nov 11~~ retrieval v1,
   retrieval v2 and rerank rows collected by `lablink ablation` into
   `results/ablation.tsv`.
5. ~~Aram: cross-encoder reranker over the 50 retrieved candidates~~ done Nov 1;
   `results/confidence_rerank.tsv` holds the top1 - top2 margin per item for
   choosing the review threshold.
6. Aram: LLM adjudication stage (`adjudicate.py`), restricted to the reranked
   candidates, as the next ablation row.
7. ~~Aram: review CLI and DuckDB write path~~ built Nov 20 (`lablink
   load-predictions`, `lablink review`). `--threshold` is an option without
   a default; after Isabel's #3 the chosen value becomes that default.
