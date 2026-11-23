# Milestones

From the approved proposal (Oct 7, 2026), with status. Course dates:
progress check-in Nov 11 (in class, Week 12 practical), presentations Dec 7
and Dec 9 (8 min + 2 min Q&A), final report and code Dec 14.

| By | Milestone | Owner | Status (2026-11-23) |
|---|---|---|---|
| Oct 17 | Repo scaffolded; LOINC downloaded and catalog built; baseline retrieval returns candidates | Aram | Done Nov 1 (late): LOINC 2.83 catalog built, `lablink retrieve` returns candidates |
| Oct 31 | Reranker + evaluation harness working; first precision numbers | Aram / Isabel | Done Nov 1 (late): `lablink rerank` (cross-encoder over the 50 retrieved candidates) and `lablink ablation`; numbers in `results/ablation.tsv` |
| Nov 11 | LLM stage + ablation done; working MVP for check-in | Aram / Isabel | Stages done Nov 20 (late): `lablink adjudicate` and `lablink llm-rank` choose among the reranked candidates only; `lablink hybrid` (BM25 fused with the embeddings) and the fixed dev/test split (`lablink split`, `lablink ablation-by-split`) landed the same day. The LLM stages have run on dev items only; since Nov 23 `lablink ablation-by-split` puts their dev rows next to the other stages (`results/ablation_by_split.tsv`). The test part has not been run. Nov 22: experimental local-model backend (`lablink adjudicate --backend local`) |
| Nov 25 | Human-in-the-loop review loop, DuckDB layer, error analysis complete | shared / Isabel | `lablink errors` writes the miss table and recall ceiling for any stage. `lablink load-predictions` writes a stage's candidates and margins to DuckDB and `lablink review` records decisions (built Nov 20, on `main` Nov 22). Still to do: the threshold value (#3), the review itself, the error analysis write-up |
| Dec 5 | Report draft and slides | shared | Report draft started Nov 23: `docs/report/report.md`, built with its numbers by `tools/report/build_report.py`; marked placeholders for the test run, issue 3, the review session and Isabel's sections. Slides not started |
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
   #3 pick the review threshold from the reranker's top1 - top2 margins
   (`results/confidence_<run>.tsv`, notebook), on dev items only
   (`tools/evaluation/split.json`); #4 which categories the reranker fixed,
   labels x stages (notebook). Open on Nov 22: #1, #3, #4.
4. ~~Both: first ablation row (retrieval only) before Nov 11~~ retrieval v1,
   retrieval v2 and rerank rows collected by `lablink ablation` into
   `results/ablation.tsv`.
5. ~~Aram: cross-encoder reranker over the 50 retrieved candidates~~ done Nov 1;
   `results/confidence_rerank.tsv` holds the top1 - top2 margin per item for
   choosing the review threshold.
6. ~~Aram: LLM adjudication stage (`adjudicate.py`), restricted to the reranked
   candidates~~ done Nov 20, run on dev items; its dev rows are in
   `results/ablation_by_split.tsv` since Nov 23.
7. ~~Aram: review CLI and DuckDB write path~~ built Nov 20, on `main` Nov 22
   (`lablink load-predictions`, `lablink review`). `--threshold` is an option
   without a default; after Isabel's #3 the chosen value becomes that default.
8. Aram: a review session on dev items with `lablink review`, in the order
   `CHECKPOINTS.md` sets, as the human-in-the-loop part of the results. #3
   decides whether a margin threshold can shorten that queue.
9. Aram: freeze prompts, rules and the LLM configuration that is reported,
   then run the LLM stage on the test part once; `lablink ablation-by-split`
   then adds its test rows.
10. Shared: report draft and slides by Dec 5, with the Contributions section;
    one re-run from a fresh clone that follows the README.
