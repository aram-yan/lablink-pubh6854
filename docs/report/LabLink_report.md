<!-- Built by tools/report/build_report.py from docs/report/report.md on 2026-12-14. Edit the source, not this file.
Read: results/ablation_by_split.tsv, results/annotation_check.json, results/checkpoint_routing_dev.tsv, results/coverage.json, results/dictionary/approved.tsv, results/dictionary_apply/ablation/ablation_by_split.tsv, results/dictionary_apply/ablation/metrics_adjudicate_local_gemma4-31b_final_plain_nonotes_keepfirst.json, results/dictionary_apply/llm_prompt/prompt_runs.tsv, results/dictionary_apply/llm_prompt/prompt_runs_by_score.tsv, results/dictionary_apply/llm_prompt/prompt_runs_by_score_test.tsv, results/dictionary_apply/llm_prompt/prompt_runs_pairs.tsv, results/dictionary_apply/llm_prompt/prompt_runs_pairs_test.tsv, results/dictionary_apply/llm_prompt/prompt_runs_test.tsv, results/error_categories_by_stage.tsv, results/errors_rerank.tsv, results/leak_audit.json, results/local_sample_pairs.tsv, results/metrics_hybrid.json, results/metrics_rerank_hybrid.json, results/metrics_retrieval.json, results/recall_ceiling.json, results/rerank_movement.json, results/threshold_rerank_hybrid.json, tools/evaluation/split.json -->


# LabLink: mapping free-text hospital laboratory items to LOINC with retrieval, reranking and a constrained LLM

Aram Ghulijanyan, Isabel Berdecio

PUBH 6854 Applied Computing in Health Data Science, The George Washington University, Fall 2026

*Rebuilt from the files in results/ on 2026-12-14. Every number below is read from a results file by `tools/report/build_report.py`; none is typed by hand.*

## Abstract

**Background.** Hospital laboratory dictionaries name tests in local free text, and reusing laboratory data across sites needs each local test mapped to LOINC, which is slow manual work. **Methods.** A staged pipeline maps the 1,622 laboratory items of the MIMIC-IV demo dictionary to LOINC. It combines label normalization and a reviewed label dictionary, dense and lexical retrieval over a local catalog of 62,148 codes, a cross-encoder and a learned reranker, and a local open-weights LLM (gemma4:31b) that may only choose among the top 20 candidates or decline. Where the reranker's score for its first code reaches 0.4, that code is kept without asking the LLM. Each stage is scored against the curated MIMIC mapping on 961 development items and, once, on 412 held-out test items. **Results.** On the test items, dense retrieval put the correct code first for 0.223 of items, hybrid retrieval with the cross-encoder for 0.284, and the dictionary queries with the learned reranker for 0.510. The full pipeline reached 0.563 (development items 0.553); it declined on 0.109 of test items and was right on 0.632 of those it answered. Against the learned reranker alone it was right on 38 test items the reranker missed and missed 16 the reranker got (exact p 0.0038). **Conclusion.** Most of the gain came from the dictionary queries and the learned reranker; the constrained LLM added a smaller gain and the option to decline. Precision when answering is too low for unreviewed use, so every proposed code goes to a person.

## Introduction

Laboratory results are widely used in clinical research, but each hospital names its tests in its own dictionary. Pooling those results, or comparing them across sites, needs a mapping of every local test to a standard vocabulary. LOINC is that standard for laboratory observations [1]. Each LOINC code fixes six axes of a test (component, property, timing, system, scale and method), so a correct mapping must match all six. Mapping is done by hand by experts, is slow, and is not always correct. A review of a sample of 884 mapped tests at three large institutions found 36 with at least one wrong LOINC axis and 4 mapped to unrelated codes [2].

MIMIC-IV is a public, de-identified database from a large academic hospital [3]. Its laboratory dictionary is free text, and a curated mapping of those items to LOINC is published alongside it [4, 5]. Earlier releases (MIMIC-III, and MIMIC-IV before version 2.0) carried a `loinc_code` column in `d_labitems`. After errors were reported in those codes [6], MIMIC-IV version 2.0 (June 2022) removed the column and moved the LOINC mapping to the MIMIC Code Repository so that it could be improved collaboratively [7]; it is distributed there as `mimic-iv/mapping/d_labitems_to_loinc.csv`. The dictionary and the curated mapping together make a realistic public testbed for automatic mapping.

Large language models can propose codes for free text, but used on their own they can return codes that do not exist or do not fit [8]. Retrieval narrows the choice to real codes from the terminology. This project combines the two. Retrieval and reranking propose candidates, and the LLM may only choose one of them or decline, so it cannot invent a code.

**Question.** How accurately can a retrieval pipeline with an LLM assign LOINC codes to free-text lab items, scored against the curated MIMIC mapping, and how much does each pipeline stage contribute?

## Methods

### Data

The input is the laboratory dictionary (`d_labitems`) of the MIMIC-IV Clinical Database Demo v2.2 on PhysioNet, openly licensed (ODbL) [9, 10]. It holds 1,622 items, each with a free-text label, a fluid and a lab category. The reference standard is the curated mapping `d_labitems_to_loinc.csv` from the MIT-LCP `mimic-code` repository. 1,373 items have a gold LOINC code and are scored; 221 are listed in the mapping without a code and 28 are absent from it. Those are not scored (`results/coverage.json`). Every result was scored against the mapping as it was at `mimic-code` commit `9d2d4dc`. In that version two gold codes (items `51643` and `51777`, both dev) were spreadsheet-mangled numbers rather than LOINC codes, so no stage could get those two items right; they were corrected upstream after the analysis (commit `33b7cf4`), and the report keeps the version it was scored on.

The LOINC table (release 2.83) was downloaded from loinc.org under its licence, which does not allow redistribution, so the repository builds the catalog locally and does not contain the LOINC table; it keeps only LOINC codes and the names shown to the labellers (see Data and code availability). The catalog keeps the 62,148 active laboratory-class codes. 35 gold codes fall outside it, so no stage can map more than 0.975 of the scorable items (`results/recall_ceiling.json`):

| LOINC status | Class type | Gold codes |
|---|---|---|
| ACTIVE | 2 | 15 |
| DISCOURAGED | 1 | 12 |
| DEPRECATED | 1 | 5 |
| ACTIVE | 3 | 1 |
| not in the release |  | 2 |

### Development and test parts

The scorable items were split once into a development (dev) part and a held-out test part, 30% test, stratified by fluid and lab category, with seed 6854, giving 961 dev and 412 test items (`tools/evaluation/split.json`, committed and never redrawn). The label dictionary, the learned reranker, the prompts and the keep-first threshold were developed on dev items only. The test protocol (the candidate lists, the model, the three prompts, the threshold, and which run is the main result) was written into `tools/dictionary/score_prompt_runs.py` and committed before any test item was scored; the test items were then scored once and nothing was changed afterwards. Dense retrieval in its second version, the cross-encoder and the hybrid retrieval were developed before the split existed, while looking at all items, so their test numbers are not a clean held-out estimate.

A leakage audit (`tools/evaluation/leak_audit.py`) checks that the two parts are disjoint and cover the scorable items exactly, that each of the 19 saved runs it reads stayed inside its part, and that no prompt sent to an LLM contains a gold code or an item identifier. It rebuilds the prompts from the older candidate lists, so it does not cover the final lists and the final LLM runs. It also counts 26 test items that have a dev item with the same label, fluid and category; 20 of these share the gold code.

### Pipeline

Every stage writes the same long table (item, rank, LOINC code), so one scoring function serves every stage.

1. **Normalization.** Labels are lower-cased and stripped of punctuation, unambiguous lab abbreviations are expanded from a small curated table, and the MIMIC fluid is turned into LOINC specimen words (`src/lablink/normalize.py`).
2. **Label dictionary.** Abbreviations, spellings, phrase synonyms, analyte relations and the specimen to assume per analyte were proposed from the dev labels and LOINC's related names, and Aram reviewed every proposal. The approved dictionary has 1,713 rows, among them 180 query terms (abbreviations, spellings and synonyms), 932 analyte relations and 563 specimen defaults (table below). Only the review decisions are committed (`tools/dictionary/decisions.json`); the rows that quote LOINC are rebuilt from the user's own LOINC release. Queries are rewritten with the dictionary before retrieval. On dev items an item gets only the terms that labels in other folds also produced, so its dev score does not use terms built from its own label; test queries use every approved term. The final lists use two parts of the dictionary, its query terms, which rewrite each label before the search, and the cue words the reviewer rejected, which are ignored when the label's result-type cues are applied. The analyte relations and the specimen defaults are not used in the final lists.
3. **Catalog text.** Each LOINC code is represented by its long common name, its component, its system (specimen) and, space permitting, its related names (`src/lablink/catalog.py`).
4. **Dense retrieval.** Queries and catalog texts are embedded with `sentence-transformers/all-MiniLM-L6-v2` [11, 12] and searched exactly by inner product with FAISS [13]; the top 50 candidates are kept.
5. **Hybrid retrieval.** BM25 over the same texts [14] is fused with the dense list by reciprocal rank fusion [15]; settings `bm25(k1=1.5,b=0.75)+rrf(c=60)`.
6. **Cross-encoder reranking.** A cross-encoder, `cross-encoder/ms-marco-MiniLM-L-6-v2` [16, 17], rescores every candidate. The difference between the top two scores is kept as a confidence margin.
7. **Learned reranker.** A gradient-boosted model [18, 19] trained on the dev gold codes re-orders the cross-encoder's candidates (`lablink learned-rerank`, `src/lablink/learned_rerank.py`). Dev scores are held out. The dev items are split into folds grouped by gold code, and each fold is ranked by a model trained on the other folds. The test items are ranked by a model trained on all dev items. After it, the label's result-type cues (for example a "#" or "%" in the label) are applied again (`src/lablink/result_type.py`). For each candidate the model looks at the cross-encoder's score and rank and the retrieval score; the candidate's place in its LOINC family; how often the test is used; the specimen preferred, learned on the training folds; whether it matches the label's result-type cue; and how the label's words meet the candidate's component.
8. **LLM adjudication.** The LLM sees the item's label, fluid, category and query with the reranker's top 20 candidates and their LOINC long names, and returns one of those codes or ABSTAIN with a short rationale. Any other output is turned into ABSTAIN by code (`enforce_candidate_set`, unit-tested). Where the learned reranker's score for its first code reaches 0.4, the first code is kept and the LLM is not asked (`--keep-first-from`); the threshold was picked on dev items, each fold choosing it on the other folds (0.4 in every fold). The reported model is gemma4:31b, an open-weights model run without thinking, with Ollama inside an Apptainer container on two V100 GPUs of GW's Pegasus cluster [20]. Ollama's library lists this model as Gemma 4 with 30.7B parameters in `Q4_K_M` quantisation; the run files do not record which build was pulled. The main result uses the usual prompt without notes. Two other prompts were run for comparison, the usual prompt with notes (the query the search ran with, the label's result-type cues, the specimen named, and the reranker's score per candidate) and a pipeline prompt that also explains the retrieval steps. Answers are cached by request, so tables can be rebuilt without new model calls.
9. **Earlier LLM runs (dev only).** Before the final lists existed, the same adjudication step was run on the cross-encoder's top candidates of the hybrid list with Claude Sonnet 5.5 and Claude Haiku 5.5 through the Anthropic API and with two smaller local models (gemma4:12b and qwen3.5:9b, in a virtual machine), and an experimental ranking design (`lablink llm-rank`) asked Claude Haiku 5.5 to reorder the candidates in two shrinking rounds. These runs cover dev items only; no paid model was run on the test items.
10. **Human review.** `lablink load-predictions` stores a run in a DuckDB database and `lablink review` shows a reviewer each item with its candidates and their LOINC axes. The reviewer accepts the proposed code, chooses another candidate, or skips; each decision is stored with reviewer, time and note. `CHECKPOINTS.md` sets the rule that no LLM-chosen code enters the mapping without a person's decision, and that the reviewer, like the LLM, chooses among the candidates only.

| Kind of entry | Approved rows |
|---|---|
| specimen default | 563 |
| narrower analyte | 532 |
| not a synonym | 226 |
| broader analyte | 174 |
| abbreviation | 127 |
| synonym | 39 |
| result-type cue | 18 |
| spelling | 14 |
| specimen word | 13 |
| method cue | 7 |

*Approved rows of the label dictionary by kind (`results/dictionary/approved.tsv`, rebuilt from the committed decisions).*

### Evaluation

Each scorable item has exactly one gold code, so the share of items whose gold code is in a stage's top k is recall@k; it equals precision@k as the proposal defines it. For the LLM stage, which returns one code or none, three numbers are reported: recall@1 (right answers over all items), the share of items it declined, and precision when answering. A run is scored on a part only if it answered every item of that part. Two runs are compared on the same items with an exact two-sided sign test on the items where exactly one of them is right (McNemar's exact test; `tools/dictionary/score_prompt_runs.py` for the final runs, `tools/local_llm/compare_sample.py` for the earlier ones). For the final lists an LLM answer that is not the gold code is further split into a near code (an equivalent code, a broader or narrower code, the same quantity in mass or moles, or the same test in another specimen or method) and another code.

**Error analysis.** Every item whose gold code dense retrieval did not place in its top 5 was hand-labelled: 673 of the 1,373 items. A shared labelling page showed each item's gold code and what retrieval returned (`annotations/error_labels_retrieval.tsv`, checked by `lablink annotations check`). Both authors labelled the same 50 calibration items separately to measure agreement. Each item was counted per category to determine how many of these misses the cross-encoder fixed, which is defined as moving the gold code into the top 5 (`notebooks/error_categories_by_stage.ipynb`). These labels describe the misses of dense retrieval and its cross-encoder; the errors of the final pipeline were not labelled.

### Software

LabLink is a Python package with a command-line interface (`lablink`), a conda environment from conda-forge (`environment.yml`), offline unit tests (`pytest`) and linting (`ruff`), developed in git. The README lists every command in order, including the scripts that rebuild the dictionary and the final lists and the batch scripts for the Pegasus runs (`tools/dictionary/pegasus/`). `reproduce.sh` re-runs the analysis. It was run from a fresh clone with a new environment. Without the LOINC table it reproduced every result file from the committed per-item outputs, and with the LOINC release it rebuilt the output of every stage and matched the committed outputs item for item.

## Results

### Stages side by side

| Stage | Configuration | Items | recall@1 | recall@5 | recall@20 | recall@50 | No answer | Precision when answering |
|---|---|---|---|---|---|---|---|---|
| Dense retrieval, first version | before LOINC synonyms and specimen words | 961 | 0.217 | 0.497 | 0.682 | – | 0.000 | 0.217 |
| Dense retrieval | MiniLM embeddings, FAISS | 961 | 0.226 | 0.512 | 0.720 | 0.793 | 0.000 | 0.226 |
| Hybrid retrieval | BM25 fused with dense (RRF) | 961 | 0.264 | 0.563 | 0.798 | 0.839 | 0.000 | 0.264 |
| Rerank of dense | cross-encoder | 961 | 0.279 | 0.594 | 0.766 | 0.793 | 0.000 | 0.279 |
| Rerank of hybrid | cross-encoder | 961 | 0.290 | 0.604 | 0.800 | 0.839 | 0.000 | 0.290 |
| Learned reranker | dictionary queries, hybrid, cross-encoder, learned reranker, result-type cues | 961 | 0.510 | 0.779 | 0.848 | 0.855 | 0.000 | 0.510 |
| LLM adjudication (main) | local LLM, usual prompt without notes, keep-first | 961 | 0.553 | – | – | – | 0.103 | 0.616 |

*Development items (`results/ablation_by_split.tsv`, `results/dictionary_apply/ablation/ablation_by_split.tsv`). The LLM stage returns one code or none, so it has no recall beyond rank 1.*

| Stage | Configuration | Items | recall@1 | recall@5 | recall@20 | recall@50 | No answer | Precision when answering |
|---|---|---|---|---|---|---|---|---|
| Dense retrieval, first version | before LOINC synonyms and specimen words | 412 | 0.223 | 0.471 | 0.682 | – | 0.000 | 0.223 |
| Dense retrieval | MiniLM embeddings, FAISS | 412 | 0.223 | 0.505 | 0.718 | 0.784 | 0.000 | 0.223 |
| Hybrid retrieval | BM25 fused with dense (RRF) | 412 | 0.269 | 0.585 | 0.782 | 0.840 | 0.000 | 0.269 |
| Rerank of dense | cross-encoder | 412 | 0.274 | 0.553 | 0.728 | 0.784 | 0.000 | 0.274 |
| Rerank of hybrid | cross-encoder | 412 | 0.284 | 0.568 | 0.774 | 0.840 | 0.000 | 0.284 |
| Learned reranker | dictionary queries, hybrid, cross-encoder, learned reranker, result-type cues | 412 | 0.510 | 0.772 | 0.830 | 0.850 | 0.000 | 0.510 |
| LLM adjudication (main) | local LLM, usual prompt without notes, keep-first | 412 | 0.563 | – | – | – | 0.109 | 0.632 |

*Test items, scored once. The first five rows come from stages developed before the split existed, while looking at all items.*

Dense retrieval put the gold code first for 0.223 of test items (dev 0.226). Lexical retrieval raised this to 0.269 and the cross-encoder to 0.284. The dictionary queries and the learned reranker brought the largest single step, to 0.510 (dev 0.510), with the gold code among the top 5 for 0.772 and among the top 50 for 0.850. The LLM stage with keep-first reached 0.563 (dev 0.553); it declined on 0.109 of test items and was right on 0.632 of the items it answered.

On all 1,373 scorable items (measured before the split), the cross-encoder over dense retrieval moved 178 of the 385 items whose gold code dense retrieval had ranked 6 to 50 into the top 5, 57 of them to rank 1, and lost 107 items that retrieval had right at rank 1 (`results/rerank_movement.json`). For 288 items the gold code was not among the 50 retrieved at all, which no later stage can repair.

### The LLM stage on the final lists

| Run | Dev recall@1 | Dev no answer | Dev precision when answering | Test recall@1 | Test no answer | Test precision when answering |
|---|---|---|---|---|---|---|
| Learned reranker alone (no LLM) | 0.510 | 0.000 | 0.510 | 0.510 | 0.000 | 0.510 |
| Usual prompt, no notes | 0.518 | 0.124 | 0.591 | 0.510 | 0.133 | 0.588 |
| Usual prompt, with notes | 0.537 | 0.135 | 0.621 | 0.532 | 0.136 | 0.615 |
| Pipeline prompt, with notes | 0.523 | 0.182 | 0.640 | 0.539 | 0.177 | 0.655 |
| Usual prompt, no notes, keep-first (main) | 0.553 | 0.103 | 0.616 | 0.563 | 0.109 | 0.632 |
| Usual prompt, with notes, keep-first | 0.546 | 0.124 | 0.624 | 0.568 | 0.107 | 0.636 |
| Pipeline prompt, with notes, keep-first | 0.533 | 0.169 | 0.641 | 0.568 | 0.138 | 0.659 |

*Every run was shown the same lists, the top 20 of the learned reranker. Keep-first rows on dev use the threshold chosen on the other folds, on test the fixed 0.4.*

| A vs B | Part | A right | B right | Only A right | Only B right | Exact p, two-sided |
|---|---|---|---|---|---|---|
| LLM with keep-first (main) vs learned reranker alone | dev | 531 | 490 | 89 | 48 | 0.0006 |
| LLM with keep-first (main) vs learned reranker alone | test | 232 | 210 | 38 | 16 | 0.0038 |
| LLM with keep-first (main) vs the same LLM run without it | dev | 531 | 498 | 63 | 30 | 0.0008 |
| LLM with keep-first (main) vs the same LLM run without it | test | 232 | 210 | 31 | 9 | 0.0007 |
| LLM, usual prompt without notes vs learned reranker alone | dev | 498 | 490 | 119 | 111 | 0.6445 |
| LLM, usual prompt without notes vs learned reranker alone | test | 210 | 210 | 47 | 47 | 1.0000 |
| usual prompt with notes vs without notes | dev | 516 | 498 | 31 | 13 | 0.0096 |
| usual prompt with notes vs without notes | test | 219 | 210 | 12 | 3 | 0.0352 |
| pipeline prompt vs usual prompt, both with notes | dev | 503 | 516 | 16 | 29 | 0.0725 |
| pipeline prompt vs usual prompt, both with notes | test | 222 | 219 | 12 | 9 | 0.6636 |

*Paired comparisons on the same items (`results/dictionary_apply/llm_prompt/prompt_runs_pairs.tsv` and `prompt_runs_pairs_test.tsv`).*

On its own, without keep-first, the LLM was not clearly better than the learned reranker it chose from. On test it was right on 47 items the reranker missed and missed 47 the reranker got (p 1.0000; dev p 0.6445). It answered fewer items, so it was right more often when it did answer (0.588 against 0.510 for the reranker on test). With keep-first the gain over the reranker alone was 38 against 16 items on test (p 0.0038) and 89 against 48 on dev (p 0.0006). Adding notes to the prompt helped on both parts (test p 0.0352, dev p 0.0096). Explaining the pipeline in the prompt did not significantly change the number of right answers against the usual prompt with notes (test p 0.6636, dev p 0.0725); it made the model decline more often.

| Part | Reranker's score for its first code | Items | Reranker alone right | LLM right | LLM declined |
|---|---|---|---|---|---|
| dev | 0.00 to 0.10 | 120 | 0.150 | 0.292 | 0.375 |
| dev | 0.10 to 0.25 | 220 | 0.336 | 0.391 | 0.150 |
| dev | 0.25 to 0.50 | 252 | 0.432 | 0.456 | 0.119 |
| dev | 0.50 to 0.75 | 161 | 0.640 | 0.621 | 0.056 |
| dev | 0.75 to 1.00 | 208 | 0.894 | 0.779 | 0.010 |
| test | 0.00 to 0.10 | 56 | 0.143 | 0.214 | 0.429 |
| test | 0.10 to 0.25 | 70 | 0.257 | 0.400 | 0.143 |
| test | 0.25 to 0.50 | 111 | 0.451 | 0.513 | 0.153 |
| test | 0.50 to 0.75 | 91 | 0.637 | 0.505 | 0.044 |
| test | 0.75 to 1.00 | 84 | 0.905 | 0.798 | 0.000 |

*Items grouped by the learned reranker's score for its first code; LLM = usual prompt without notes, without keep-first (`prompt_runs_by_score.tsv`, `prompt_runs_by_score_test.tsv`).*

The reranker and the LLM were right on different groups of items. In the highest score band (84 test items) the reranker's first code was right for 0.905 of items and the LLM's answer for 0.798; in the two lowest bands (126 items) the reranker was right for 0.206 and the LLM for 0.317. Keep-first uses this by keeping the reranker's code where the reranker is confident and asking the LLM elsewhere.

### Where the gold code is lost

| Part | Gold code among those shown | Items | Run | Right | Near code | Declined | Another code |
|---|---|---|---|---|---|---|---|
| dev | yes | 815 | Learned reranker alone | 490 | 70 | 0 | 255 |
| dev | yes | 815 | LLM, usual prompt without notes | 498 | 98 | 41 | 178 |
| dev | no | 146 | Learned reranker alone | 0 | 13 | 0 | 133 |
| dev | no | 146 | LLM, usual prompt without notes | 0 | 19 | 78 | 49 |
| test | yes | 342 | Learned reranker alone | 210 | 26 | 0 | 106 |
| test | yes | 342 | LLM, usual prompt without notes | 210 | 33 | 20 | 79 |
| test | no | 70 | Learned reranker alone | 0 | 10 | 0 | 60 |
| test | no | 70 | LLM, usual prompt without notes | 0 | 13 | 35 | 22 |

*Final lists. Near code: an equivalent, broader or narrower code, the same quantity in mass or moles, or the same test in another specimen or method (`prompt_runs.tsv`, `prompt_runs_test.tsv`).*

The LLM could only return the gold code where it was among the candidates shown. It was among the 20 candidates shown for 815 dev items (85%) and 342 test items (83%). Where it was not shown, the LLM declined on about half of these items and otherwise chose a near code or another code; where it was shown, more of its errors were another code than a near code. Of the 961 dev items, the gold code was ranked between the 20 shown and the 50 retrieved for 7, and was not among the 50 for 139 (test 8 and 62). Across all scorable items, 35 gold codes are not in the catalog. The main run takes, for each item, either the reranker's first code (where its score reaches 0.4) or this LLM run's answer, so its errors are a mix of the two runs in the table.

### Earlier LLM runs on the older lists (development items only)

| Stage | Configuration | Items | recall@1 | recall@5 | recall@20 | recall@50 | No answer | Precision when answering |
|---|---|---|---|---|---|---|---|---|
| LLM adjudication | Claude Sonnet 5.5 | 961 | 0.510 | – | – | – | 0.212 | 0.647 |
| LLM adjudication | Claude Haiku 5.5 | 961 | 0.469 | – | – | – | 0.202 | 0.588 |
| LLM adjudication | gemma4:12b, local | 961 | 0.464 | – | – | – | 0.078 | 0.503 |
| LLM adjudication | qwen3.5:9b, local | 961 | 0.383 | – | – | – | 0.183 | 0.469 |
| LLM ranking (experimental) | Claude Haiku 5.5, two rounds | 961 | 0.511 | 0.777 | 0.835 | 0.839 | 0.000 | 0.511 |

*The cross-encoder's top candidates of the hybrid list, before the dictionary and the learned reranker (`results/ablation_by_split.tsv`). These runs cannot be compared directly with the final runs, which were shown better lists.*

| A | B | A right | B right | Only A right | Only B right | Exact p, two-sided |
|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | reranker top 1 | 490 | 279 | 242 | 31 | < 0.0001 |
| Claude Haiku 5.5 | reranker top 1 | 451 | 279 | 223 | 51 | < 0.0001 |
| Claude Sonnet 5.5 | Claude Haiku 5.5 | 490 | 451 | 67 | 28 | 0.0001 |

On these older lists Claude Sonnet 5.5 was right on 0.510 of dev items, declined on 0.212 and was right on 0.647 of the items it answered. It was right where the cross-encoder's first code was wrong on 242 items, and the reverse happened on 31 (p < 0.0001). For comparison, the learned reranker alone, without any LLM, reaches 0.510 on the same dev items.

### Human review

The LLM stage's precision when answering (0.632 on test) is too low to accept its answers unread. Three ways to let some items skip review were examined on dev items.

Agreement between models, tested with the earlier Claude runs (`tools/checkpoints/route_dev.py`, `results/checkpoint_routing_dev.tsv`):

| Accept the LLM code unread when | Accepted unread | Wrong among them | Precision | Sent to a person |
|---|---|---|---|---|
| accept every LLM answer | 757 | 267 | 0.647 | 204 |
| accept when Sonnet = Haiku | 621 | 198 | 0.681 | 340 |
| accept when Sonnet = reranker top-1 | 342 | 94 | 0.725 | 619 |
| accept when Sonnet = Haiku = reranker top-1 | 297 | 72 | 0.758 | 664 |

No agreement rule reached a precision above 0.758.

Isabel tested the cross-encoder's margin between its top two scores (issue #3; `notebooks/review_threshold.ipynb`, `results/threshold_rerank_hybrid.json`). No margin threshold that accepts at least 50 dev items unread reached a precision of 0.95, 0.90 or 0.80. The best precision with at least 50 items accepted was 0.707, at a margin of 1.95, with 75 items accepted.

On dev items the learned reranker's score picked out confident answers better than the cross-encoder's margin did. In its highest band (0.75 to 1.00), which held 208 dev items (22%), its first code was right for 0.894 of items, against 0.707 for the best margin threshold with 75 items. This meets the lowest precision target of issue #3 on dev and misses the next one, and the band was not chosen in advance as a review rule. Every answer therefore goes to a person, and agreement only sets the order of the queue (`CHECKPOINTS.md`). The review command was built and tested, but no review session was run, so the time a review takes and how often a reviewer changes the proposed code are not measured.

### Error analysis

| Category | Label | Misses | Share |
|---|---|---|---|
| Same test, different name | `synonym` | 344 | 51% |
| Right test, different sample | `specimen` | 133 | 20% |
| Right test and sample, wrong kind of result | `axis` | 77 | 11% |
| Hospital name is too cryptic | `cryptic` | 50 | 7% |
| Gold code not in the catalog | `not_in_catalog` | 31 | 5% |
| Gold mapping doubtful | `gold_doubtful` | 19 | 3% |
| Unclear | `unclear` | 19 | 3% |

*Isabel's labels of the 673 misses of dense retrieval, all scorable items (`results/annotation_check.json`).*

The three largest categories, “same test, different name”, “right test, different sample” and “right test and sample, wrong kind of result”, together account for 82% of the misses, which points to terminology and LOINC metadata as the first things to improve (`docs/error_analysis.md`). The categories are one reviewer's reading. To see how far they depend on the reviewer, both authors labelled the same 50 misses separately and chose the same category for 7 of them (Cohen's kappa -0.014; `lablink annotations check`, `results/annotation_check.json`). The category counts therefore describe how one reviewer read the misses, and a second reviewer would have placed many of them in other categories.

| Category | Misses after dense retrieval | Still missed after the cross-encoder | Fixed | Fixed share |
|---|---|---|---|---|
| Same test, different name | 344 | 255 | 89 | 26% |
| Right test, different sample | 133 | 99 | 34 | 26% |
| Right test and sample, wrong kind of result | 77 | 44 | 33 | 43% |
| Hospital name is too cryptic | 50 | 42 | 8 | 16% |
| Gold code not in the catalog | 31 | 31 | 0 | 0% |
| Gold mapping doubtful | 19 | 18 | 1 | 5% |
| Unclear | 19 | 6 | 13 | 68% |
| All categories | 673 | 495 | 178 | 26% |

*Misses of dense retrieval that the cross-encoder fixed, by category (issue #4, `notebooks/error_categories_by_stage.ipynb`, `results/error_categories_by_stage.tsv`).*

The cross-encoder fixed 178 of the 673 misses (26%) and introduced 79 new ones, which are not labelled, so the misses fell from 673 to 574. It fixed 43% of the wrong-kind-of-result misses and 26% of the same-test-different-name misses. It fixed 0 of the misses whose gold code is not in the catalog, as expected, since no reranker can return a code that is not in the catalog.

## Discussion

The dictionary queries and the learned reranker gave the largest single gain. Accuracy at rank 1 rose from 0.284 to 0.510 on test items (0.290 to 0.510 on dev). Both were built on dev items only, and the test score matches the held-out dev score, so the gain held on items they were not built from.

The LLM added a smaller gain and the option to decline. Choosing from the same 20 candidates, the LLM alone was not clearly better than the reranker's first code. Combined with keep-first it was better (0.563 against 0.510 on test, p 0.0038), and it declined on 0.109 of test items, which reach the reviewer without a proposed code. Constraining the LLM to the candidates worked as designed and also sets a ceiling on what it can reach. The gold code was among the candidates shown for 0.830 of test items and among the 50 retrieved for 0.850. Below that ceiling, more items were lost in choosing among the candidates than in retrieving them, and in the error analysis of the earlier retrieval stage the largest category was the same test under a different name.

The reported LLM is a local open-weights model that ran on university GPUs, with no data sent to an outside service. Using a local LLM kept the data within the university's computing environment, but it remains unclear whether a larger API-based model would perform better on the final candidate lists. The Claude runs used the older lists, on which Claude Sonnet 5.5 was right on 0.510 of dev items; the learned reranker alone reaches 0.510 on the same items without any LLM. Because the Claude models never saw the final lists, the two results cannot be compared directly.

The results also support keeping human review as part of the pipeline. Precision when answering was 0.632 on test, and neither agreement between models nor the cross-encoder margin found a set of items safe to accept unread. Similarly, 42 of the 50 cryptic errors remained unresolved after reranking, showing how difficult it can be to interpret short or hospital-specific test names without additional context. Overall, although each stage contributed to improved performance, no stage, the LLM included, was accurate enough for its codes to be accepted without review.

The evaluation has several limitations. Dense retrieval in its second version, the cross-encoder and the hybrid retrieval were developed before the split, so their test numbers are optimistic. The dictionary and the learned reranker were built on dev items, so they may have learned the 26 test items that have a dev item with the same label, fluid and category through that dev item, and the test numbers may be slightly optimistic. The leak audit does not cover the final LLM runs. Each item has one curated gold code, which may itself be wrong; the reviewer doubted the gold code for 19 of the misses. All items come from one hospital's dictionary. Each prompt was run once with one LLM, and an earlier probe found that a local model's answers do not always repeat between runs (`results/local_repeat_probe.tsv`). The Claude runs cover dev items only.

The error analysis and the review step have limitations of their own. The error categories describe the misses of an earlier stage and are one reviewer's reading. Two reviewers chose the same category for only 7 of 50 calibration items (Cohen's kappa -0.014), which limits the reliability of the error taxonomy and suggests that the category definitions need refinement, and some misses could reasonably belong to more than one category, which makes the category counts subjective. The 79 misses that the cross-encoder introduced were not labelled. No review session was run, so the cost of review was not measured.

One area for future work is developing clearer definitions for the error categories, especially when a miss could reasonably fit into more than one category. Repeating the labeling process independently would help determine whether clearer guidelines improve agreement between reviewers. It would also be useful to evaluate the human review process itself by measuring how long reviewers spend on each item and how often they change the suggested code, and to test a review rule on the learned reranker's score, with its threshold chosen on dev and checked once on test. Since many errors were related to differences in terminology or ambiguous hospital test names, future work could explore better synonym recognition, abbreviation expansion, and the use of additional laboratory context. Expanding the number of retrieved candidates may also help when the correct code is missing from the candidate list. Finally, testing the pipeline on laboratory data from other hospitals would help determine how well the approach works across different institutions.

## Use of generative AI

### In the product

The pipeline's LLM stage is an in-product use of generative AI. It is evaluated like any other stage, in the tables above. Its outputs are constrained by code to the retrieved candidates, every answer is stored with its rationale, the prompts were checked for leaked gold codes, and no answer enters the mapping without review. The reported model is an open-weights model run on university hardware; the Claude models were used through the API for the earlier dev runs only.

### In development

Aram used Claude Code, Anthropic's coding agent, with three models. According to `AI_USAGE.md`, Claude Fable 5.1 drafted the project scaffold, the first retrieval and reranking stages and the fixed split, and began the LLM adjudication stage; Claude Fable 5.2 finished it and drafted the LLM ranking stage, the review command and DuckDB layer, the local-model runs and the calibration sync; and Claude Opus 5.5 drafted the labelling tool, the hybrid retrieval, the human-in-the-loop checkpoints, the dictionary, the learned reranker, the final LLM runs, the report build and draft, and the submission repository with its reproduction script. The log records, for each piece of work, what was asked, what the AI generated, what was kept, corrected or rejected, and how it was checked.

- **AI-generated:** most of the code and tests, drafted by Claude Code under Aram's direction and reviewed before commit. Isabel wrote her notebooks herself from pseudo-code outlines that ChatGPT gave; her labels and her analysis text are her own.
- **Decided by the team:** the candidate-set rule for the LLM, the fixed split and dev-only tuning, the test protocol committed before the test run, every entry of the label dictionary (reviewed by Aram), the hand labels of the misses (Isabel), the review rule that every LLM answer goes to a person and that reviewers choose among candidates only, that LLMs run only inside a virtual machine or container, and no further paid API runs after the dev runs.
- **How AI output was checked:** offline unit tests, numbers recomputed from the files rather than taken from the AI's account, the leakage audit, the test protocol committed before scoring, and reading raw logs.
- **Where the AI was wrong and was caught** (each in `AI_USAGE.md`): guessed download paths for the gold file that did not exist; a wrong explanation of why a local model's answers did not repeat, caught by reading the server's log; a rebuild of the ablation table that would have scored dev-only LLM runs on test items, caught before it was rebuilt; code that asked the LOINC table for a column the release does not have, caught by its error and checked against the table's header.
- **Isabel's use of AI:** Isabel used Gemini 4 Hydrogen through Google Search to check whether two laboratory tests were clinically the same while labelling, and checked each answer by following its cited sources. For issues #3 and #4 she asked ChatGPT for pseudo-code outlines, wrote and ran the notebooks herself, and checked that only the dev items were used (issue #3) and that the category counts matched the reranker's movement statistics (issue #4).

## Contributions

- **Aram Ghulijanyan:** architecture and integration; the normalization, catalog, retrieval, hybrid, cross-encoder, label dictionary (proposals and the review of every entry), learned reranker, LLM adjudication with keep-first, and LLM ranking stages; the local-model backend and the Pegasus runs; the dev/test split, the leakage audit and the test protocol; the review command and the DuckDB layer; the labelling page; the report build.
- **Isabel Berdecio:** Manually annotated all 673 retrieval misses and 50 calibration items, and conducted the retrieval error analysis (`docs/error_analysis.md`). Developed two Python-based Jupyter notebooks using Pandas, NumPy, and Matplotlib: `review_threshold.ipynb` (Issue #3), which evaluated reranker confidence thresholds, precision, and automatic acceptance rates to assess the need for human review; and `error_categories_by_stage.ipynb` (Issue #4), which joined datasets, calculated category-specific error counts and resolution rates, and evaluated the effectiveness and limitations of reranking. Contributions also included validation of evaluation results, technical documentation, report and repo review.
- **Both:** writing and revising the report, the class presentation, and the calibration labels (each labelled the same 50 items).

## Data and code availability

Code: https://github.com/aram-yan/lablink-pubh6854 (public), with the full development history, the final pipeline and Isabel's notebooks included. `bash reproduce.sh` recomputes every number in this report from the committed per-item stage outputs and checks each result file against a reference copy, with no LOINC licence, GPU or API key; `bash reproduce.sh --loinc ZIP` first rebuilds every stage from the reader's own LOINC download, and adding `--llm` asks `gemma4:31b` again on the reader's GPU server. Data: the MIMIC-IV demo dictionary and the curated mapping are downloaded by `lablink fetch`, the mapping pinned to the `mimic-code` version every result was scored against; the LOINC table needs a free registration at loinc.org and is not redistributed. The repository holds LOINC codes (the per-item stage outputs in `reproduction/`) and the LOINC names shown to the labellers (`annotations/`), not the LOINC table. The batch scripts of the final LLM runs on GW's Pegasus cluster are in `tools/dictionary/pegasus/`.

## References

1. McDonald CJ, Huff SM, Suico JG, Hill G, Leavelle D, Aller R, et al. LOINC, a universal standard for identifying laboratory observations: a 5-year update. Clin Chem. 2003;49(4):624-33. doi:10.1373/49.4.624. PMID: 12651816.
2. Lin MC, Vreeman DJ, McDonald CJ, Huff SM. Correctness of voluntary LOINC mapping for laboratory tests in three large institutions. AMIA Annu Symp Proc. 2010;2010:447-51. PMID: 21347018; PMCID: PMC3041457.
3. Johnson AEW, Bulgarelli L, Shen L, Gayles A, Shammout A, Horng S, et al. MIMIC-IV, a freely accessible electronic health record dataset. Sci Data. 2023;10(1):1. doi:10.1038/s41597-022-01899-x. PMID: 36596836; PMCID: PMC9810617.
4. MIT Laboratory for Computational Physiology. MIMIC Code Repository (mimic-code) [software]. GitHub; [cited 2026 Dec 3]. Available from: https://github.com/MIT-LCP/mimic-code
5. Johnson AEW, Stone DJ, Celi LA, Pollard TJ. The MIMIC Code Repository: enabling reproducibility in critical care research. J Am Med Inform Assoc. 2018;25(1):32-9. doi:10.1093/jamia/ocx084. PMID: 29036464; PMCID: PMC6381763.
6. Mauvila. Incorrect LOINC codes in d_labitems [Internet]. MIT-LCP/mimic-code issue #938. GitHub; 2020 Aug 28 [cited 2026 Dec 14]. Available from: https://github.com/MIT-LCP/mimic-code/issues/938
7. Johnson A, Bulgarelli L, Pollard T, Horng S, Celi LA, Mark R. MIMIC-IV (version 2.2) [Internet]. PhysioNet; 2023. doi:10.13026/6mm1-ek67. Release notes of version 2.0.
8. Soroush A, Glicksberg BS, Zimlichman E, Barash Y, Freeman R, Charney AW, et al. Large language models are poor medical coders: benchmarking of medical code querying. NEJM AI. 2024;1(5):AIdbp2300040. doi:10.1056/AIdbp2300040. PMID: 42932751.
9. Johnson A, Bulgarelli L, Pollard T, Horng S, Celi LA, Mark R. MIMIC-IV Clinical Database Demo (version 2.2) [Internet]. PhysioNet; 2023. doi:10.13026/dp1f-ex47.
10. Pollard T, Moody BE, Lehman LWH, Gow BJ, Fernandes C, Xie C, et al. PhysioNet as a global platform for biomedical research. Nat Health. 2026;1(8):792-5. doi:10.1038/s44360-026-00096-z.
11. Reimers N, Gurevych I. Sentence-BERT: sentence embeddings using Siamese BERT-networks. In: Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP); 2019; Hong Kong, China. Association for Computational Linguistics; 2019. p. 3982-92. doi:10.18653/v1/D19-1410.
12. Sentence Transformers. all-MiniLM-L6-v2 [model card on the Internet]. Hugging Face; [cited 2026 Dec 14]. Available from: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
13. Douze M, Guzhva A, Deng C, Johnson J, Szilvasy G, Mazaré PE, et al. The Faiss library [Internet]. arXiv:2401.08281. 2024. doi:10.48550/arXiv.2401.08281.
14. Robertson S, Zaragoza H. The probabilistic relevance framework: BM25 and beyond. Found Trends Inf Retr. 2009;4(1-2):1-174. doi:10.1561/1500000019.
15. Cormack GV, Clarke CLA, Buettcher S. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. In: Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '09); 2009 Jul 19-23; Boston, MA, USA. New York (NY): ACM; 2009. p. 758-9. doi:10.1145/1571941.1572114.
16. Nogueira R, Cho K. Passage re-ranking with BERT [Internet]. arXiv:1901.04085. 2019. doi:10.48550/arXiv.1901.04085.
17. Cross-encoder. ms-marco-MiniLM-L6-v2 [model card on the Internet]. Hugging Face; [cited 2026 Dec 14]. Available from: https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 (the runs recorded the earlier id cross-encoder/ms-marco-MiniLM-L-6-v2, which now redirects here).
18. Friedman JH. Greedy function approximation: a gradient boosting machine. Ann Stat. 2001;29(5):1189-232. doi:10.1214/aos/1013203451.
19. Pedregosa F, Varoquaux G, Gramfort A, Michel V, Thirion B, Grisel O, et al. Scikit-learn: machine learning in Python. J Mach Learn Res. 2011;12(85):2825-30. Available from: https://jmlr.org/papers/v12/pedregosa11a.html
20. Gemma Team. Gemma 4 technical report [Internet]. arXiv:2607.02770. 2026. doi:10.48550/arXiv.2607.02770.
