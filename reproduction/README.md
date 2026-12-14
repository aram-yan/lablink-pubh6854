# reproduction/

What `reproduce.sh` needs to recompute every reported number without a LOINC
licence, a GPU or an API key. Written once by
`tools/reproduction/export_tables.py` from the authors' full run; see the
top-level README, "Reproducing the results", for how it is used and what it
cannot show.

| Path | What it is |
|---|---|
| `tables/candidates_<run>.parquet` | Per-item output of one stage run, as the run saved it: `query_idx` (row of `d_labitems`), `rank`, `loinc` (code only), `score`; LLM runs add the `outcome` (chosen, abstain, kept_first, ...). The LLM's free-text rationale and raw reply are blanked. |
| `tables/metrics_<run>.json` | The run record written next to it (stage, model, settings, metrics). Absolute paths are cut to the file name. |
| `tables/dictionary_apply/llm_prompt/` | The final candidate lists (dictionary queries, hybrid search, cross-encoder, learned reranker, result-type cues; dev held out by fold) and the gemma4:31b prompt runs on them (`runs/` dev, `runs_test/` test). |
| `catalog_codes_Loinc_2.83.parquet` | The LOINC codes of the lab catalog (active, laboratory class), codes only; the name records the LOINC release the catalog was built from. |
| `tables/dictionary/approved.tsv`, `tables/dictionary_apply/llm_prompt/prompt_runs*.tsv` | Report inputs that need the LOINC release to recompute: the approved dictionary (its `kind` column only, since the rows quote LOINC) and the tables of the saved LLM runs (right, near code, another code, by score). Without LOINC `reproduce.sh` restores them; with `--loinc` it rebuilds them and compares. |
| `expected/` | The result files the report, the class presentation and the notebooks read, as the original runs wrote them. LOINC name columns are dropped. `tools/reproduction/compare.py` compares the rebuilt files with these. |

Nothing here contains LOINC names or other LOINC text, only LOINC codes.
Paths under `tables/` and `expected/` mirror `results/`.
