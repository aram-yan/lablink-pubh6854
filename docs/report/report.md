<!--
Source of the LabLink final report (PUBH 6854). Draft started 2026-11-23,
rewritten 2026-12-03 on the results of the final pipeline (pull request 14),
the test set scored once, and Isabel's issues 1, 3 and 4.

Build (both results folders: this checkout's and the near-codes worktree's,
where the final lists and LLM runs were made):

    conda run -n lablink python tools/report/build_report.py \
        --results-dir results \
        --results-dir .claude/worktrees/near-codes-71df70/results
    python3 tools/report/to_docx.py      # -> docs/report/build/LabLink_report.docx
    python3 tools/report/to_review_html.py  # -> docs/report/build/review/index.html

The review page shows every open item with a suggested answer from
docs/report/open_items.md (built with the report, so its numbers come from
results/ too). It is published as a private artifact; reviewers accept a
suggestion or write their own, saved per reviewer in its database collection
`answers` (one document per reviewer: items -> choice, text, note, saved_at).

Numbers are never typed here. {{name}} and {{table:name}} are filled from the
files in results/ by tools/report/build_report.py, which says which file each
one comes from. A value whose file does not exist yet builds as a PENDING
marker and fills itself in once the file appears.

Markers (highlighted in the Word file):
  not decided or not done yet:  [PENDING: ...] result not in yet
                                [DECIDE: ...] team decision
                                [ISABEL: ...] Isabel writes or confirms
                                [DRAFT: ...] a point still to be written out
  written, to verify:           [CHECK: ...] verify before submitting
                                [CITE: ...] reference to add or verify
-->

# LabLink: mapping free-text hospital laboratory items to LOINC with retrieval, reranking and a constrained LLM

Aram Ghulijanyan, Isabel Berdecio

PUBH 6854 Applied Computing in Health Data Science, The George Washington University, Fall 2026

*Rebuilt from the files in results/ on {{built_date}}. Every number below is read from a results file by `tools/report/build_report.py`; none is typed by hand.*

## Abstract

**Background.** Hospital laboratory dictionaries name tests in local free text, and reusing laboratory data across sites needs each local test mapped to LOINC, which is slow manual work. **Methods.** A staged pipeline maps the {{n_items}} laboratory items of the MIMIC-IV demo dictionary to LOINC. It combines label normalization and a reviewed label dictionary, dense and lexical retrieval over a local catalog of {{n_catalog}} codes, a cross-encoder and a learned reranker, and a local open-weights LLM ({{final_llm_model}}) that may only choose among the top {{final_top_n}} candidates or decline. Where the reranker's score for its first code reaches {{keep_first}}, that code is kept without asking the LLM. Each stage is scored against the curated MIMIC mapping on {{n_dev}} development items and, once, on {{n_test}} held-out test items. **Results.** On the test items, dense retrieval put the correct code first for {{test_retrieval_r1}} of items, hybrid retrieval with the cross-encoder for {{test_rerank_hybrid_r1}}, and the dictionary queries with the learned reranker for {{test_learned_r1}}. The full pipeline reached {{test_final_r1}} (development items {{dev_final_r1}}); it declined on {{test_final_abstain}} of test items and was right on {{test_final_precision}} of those it answered. Against the learned reranker alone it was right on {{test_main_vs_base_a_only}} test items the reranker missed and missed {{test_main_vs_base_b_only}} the reranker got (exact p {{test_main_vs_base_p}}). **Conclusion.** Most of the gain came from the dictionary queries and the learned reranker; the constrained LLM added a smaller gain and the option to decline. Precision when answering is too low for unreviewed use, so every proposed code goes to a person.

## Introduction

Laboratory results are widely used in clinical research, but each hospital names its tests in its own dictionary. Pooling those results, or comparing them across sites, needs a mapping of every local test to a standard vocabulary. LOINC is that standard for laboratory observations [@mcdonald2003]. Each LOINC code fixes six axes of a test (component, property, timing, system, scale and method), so a correct mapping must match all six. Mapping is done by hand by experts, is slow, and is not always correct. A review of a sample of 884 mapped tests at three large institutions found 36 with at least one wrong LOINC axis and 4 mapped to unrelated codes [@lin2010].

MIMIC-IV is a public, de-identified database from a large academic hospital [@johnson2023mimiciv]. Its laboratory dictionary is free text, and a curated mapping of those items to LOINC is published alongside it [@mimiccode; @johnson2018code]. Earlier releases (MIMIC-III, and MIMIC-IV before version 2.0) carried a `loinc_code` column in `d_labitems`. After errors were reported in those codes [@issue938], MIMIC-IV version 2.0 (June 2022) removed the column and moved the LOINC mapping to the MIMIC Code Repository so that it could be improved collaboratively [@mimiciv22]; it is distributed there as `mimic-iv/mapping/d_labitems_to_loinc.csv`. The dictionary and the curated mapping together make a realistic public testbed for automatic mapping.

Large language models can propose codes for free text, but used on their own they can return codes that do not exist or do not fit [@soroush2024]. Retrieval narrows the choice to real codes from the terminology. This project combines the two. Retrieval and reranking propose candidates, and the LLM may only choose one of them or decline, so it cannot invent a code.

**Question.** How accurately can a retrieval pipeline with an LLM assign LOINC codes to free-text lab items, scored against the curated MIMIC mapping, and how much does each pipeline stage contribute?

## Methods

### Data

The input is the laboratory dictionary (`d_labitems`) of the MIMIC-IV Clinical Database Demo v2.2 on PhysioNet, openly licensed (ODbL) [@mimicdemo; @pollard2026physionet]. It holds {{n_items}} items, each with a free-text label, a fluid and a lab category. The reference standard is the curated mapping `d_labitems_to_loinc.csv` from the MIT-LCP `mimic-code` repository. {{n_scorable}} items have a gold LOINC code and are scored; {{n_in_gold_without_loinc}} are listed in the mapping without a code and {{n_absent_from_gold}} are absent from it. Those are not scored (`results/coverage.json`). Every result was scored against the mapping as it was at `mimic-code` commit `9d2d4dc`. In that version two gold codes (items `51643` and `51777`, both dev) were spreadsheet-mangled numbers rather than LOINC codes, so no stage could get those two items right; they were corrected upstream after the analysis (commit `33b7cf4`), and the report keeps the version it was scored on.

The LOINC table (release {{loinc_version}}) was downloaded from loinc.org under its licence, which does not allow redistribution, so the repository builds the catalog locally and does not contain the LOINC table; it keeps only LOINC codes and the names shown to the labellers (see Data and code availability). The catalog keeps the {{n_catalog}} active laboratory-class codes. {{n_gold_absent}} gold codes fall outside it, so no stage can map more than {{ceiling}} of the scorable items (`results/recall_ceiling.json`):

{{table:ceiling_absent}}

### Development and test parts

The scorable items were split once into a development (dev) part and a held-out test part, {{test_share}} test, stratified by fluid and lab category, with seed {{split_seed}}, giving {{n_dev}} dev and {{n_test}} test items (`tools/evaluation/split.json`, committed and never redrawn). The label dictionary, the learned reranker, the prompts and the keep-first threshold were developed on dev items only. The test protocol (the candidate lists, the model, the three prompts, the threshold, and which run is the main result) was written into `tools/dictionary/score_prompt_runs.py` and committed before any test item was scored; the test items were then scored once and nothing was changed afterwards. Dense retrieval in its second version, the cross-encoder and the hybrid retrieval were developed before the split existed, while looking at all items, so their test numbers are not a clean held-out estimate.

A leakage audit (`tools/evaluation/leak_audit.py`) checks that the two parts are disjoint and cover the scorable items exactly, that each of the {{leak_runs_checked}} saved runs it reads stayed inside its part, and that no prompt sent to an LLM contains a gold code or an item identifier. It rebuilds the prompts from the older candidate lists, so it does not cover the final lists and the final LLM runs. It also counts {{twins_same_fields}} test items that have a dev item with the same label, fluid and category; {{twins_same_gold}} of these share the gold code.

### Pipeline

Every stage writes the same long table (item, rank, LOINC code), so one scoring function serves every stage.

1. **Normalization.** Labels are lower-cased and stripped of punctuation, unambiguous lab abbreviations are expanded from a small curated table, and the MIMIC fluid is turned into LOINC specimen words (`src/lablink/normalize.py`).
2. **Label dictionary.** Abbreviations, spellings, phrase synonyms, analyte relations and the specimen to assume per analyte were proposed from the dev labels and LOINC's related names, and Aram reviewed every proposal. The approved dictionary has {{dict_rows}} rows, among them {{dict_terms}} query terms (abbreviations, spellings and synonyms), {{dict_relations}} analyte relations and {{dict_specimen_defaults}} specimen defaults (table below). Only the review decisions are committed (`tools/dictionary/decisions.json`); the rows that quote LOINC are rebuilt from the user's own LOINC release. Queries are rewritten with the dictionary before retrieval. On dev items an item gets only the terms that labels in other folds also produced, so its dev score does not use terms built from its own label; test queries use every approved term. The final lists use two parts of the dictionary, its query terms, which rewrite each label before the search, and the cue words the reviewer rejected, which are ignored when the label's result-type cues are applied. The analyte relations and the specimen defaults are not used in the final lists.
3. **Catalog text.** Each LOINC code is represented by its long common name, its component, its system (specimen) and, space permitting, its related names (`src/lablink/catalog.py`).
4. **Dense retrieval.** Queries and catalog texts are embedded with `{{retrieval_model}}` [@reimers2019; @minilmcard] and searched exactly by inner product with FAISS [@douze2024faiss]; the top {{retrieval_k}} candidates are kept.
5. **Hybrid retrieval.** BM25 over the same texts [@robertson2009] is fused with the dense list by reciprocal rank fusion [@cormack2009]; settings `{{hybrid_model}}`.
6. **Cross-encoder reranking.** A cross-encoder, `{{rerank_model}}` [@nogueira2019; @crossencodercard], rescores every candidate. The difference between the top two scores is kept as a confidence margin.
7. **Learned reranker.** A gradient-boosted model [@friedman2001; @pedregosa2011] trained on the dev gold codes re-orders the cross-encoder's candidates (`lablink learned-rerank`, `src/lablink/learned_rerank.py`). Dev scores are held out. The dev items are split into folds grouped by gold code, and each fold is ranked by a model trained on the other folds. The test items are ranked by a model trained on all dev items. After it, the label's result-type cues (for example a "#" or "%" in the label) are applied again (`src/lablink/result_type.py`). For each candidate the model looks at the cross-encoder's score and rank and the retrieval score; the candidate's place in its LOINC family; how often the test is used; the specimen preferred, learned on the training folds; whether it matches the label's result-type cue; and how the label's words meet the candidate's component.
8. **LLM adjudication.** The LLM sees the item's label, fluid, category and query with the reranker's top {{final_top_n}} candidates and their LOINC long names, and returns one of those codes or ABSTAIN with a short rationale. Any other output is turned into ABSTAIN by code (`enforce_candidate_set`, unit-tested). Where the learned reranker's score for its first code reaches {{keep_first}}, the first code is kept and the LLM is not asked (`--keep-first-from`); the threshold was picked on dev items, each fold choosing it on the other folds ({{keep_first_dev}}). The reported model is {{final_llm_model}}, an open-weights model run {{final_effort}}, with Ollama inside an Apptainer container on two V100 GPUs of GW's Pegasus cluster [@gemma4report]. Ollama's library lists this model as Gemma 4 with 30.7B parameters in `Q4_K_M` quantisation; the run files do not record which build was pulled. The main result uses the usual prompt without notes. Two other prompts were run for comparison, the usual prompt with notes (the query the search ran with, the label's result-type cues, the specimen named, and the reranker's score per candidate) and a pipeline prompt that also explains the retrieval steps. Answers are cached by request, so tables can be rebuilt without new model calls.
9. **Earlier LLM runs (dev only).** Before the final lists existed, the same adjudication step was run on the cross-encoder's top candidates of the hybrid list with Claude Sonnet 5.5 and Claude Haiku 5.5 through the Anthropic API and with two smaller local models (gemma4:12b and qwen3.5:9b, in a virtual machine), and an experimental ranking design (`lablink llm-rank`) asked Claude Haiku 5.5 to reorder the candidates in two shrinking rounds. These runs cover dev items only; no paid model was run on the test items.
10. **Human review.** `lablink load-predictions` stores a run in a DuckDB database and `lablink review` shows a reviewer each item with its candidates and their LOINC axes. The reviewer accepts the proposed code, chooses another candidate, or skips; each decision is stored with reviewer, time and note. `CHECKPOINTS.md` sets the rule that no LLM-chosen code enters the mapping without a person's decision, and that the reviewer, like the LLM, chooses among the candidates only.

{{table:dictionary}}

*Approved rows of the label dictionary by kind (`results/dictionary/approved.tsv`, rebuilt from the committed decisions).*

### Evaluation

Each scorable item has exactly one gold code, so the share of items whose gold code is in a stage's top k is recall@k; it equals precision@k as the proposal defines it. For the LLM stage, which returns one code or none, three numbers are reported: recall@1 (right answers over all items), the share of items it declined, and precision when answering. A run is scored on a part only if it answered every item of that part. Two runs are compared on the same items with an exact two-sided sign test on the items where exactly one of them is right (McNemar's exact test; `tools/dictionary/score_prompt_runs.py` for the final runs, `tools/local_llm/compare_sample.py` for the earlier ones). For the final lists an LLM answer that is not the gold code is further split into a near code (an equivalent code, a broader or narrower code, the same quantity in mass or moles, or the same test in another specimen or method) and another code.

**Error analysis.** Every item whose gold code dense retrieval did not place in its top 5 was hand-labelled: {{n_misses}} of the {{n_scorable}} items. A shared labelling page showed each item's gold code and what retrieval returned (`annotations/error_labels_retrieval.tsv`, checked by `lablink annotations check`). Both authors labelled the same {{calibration_n}} calibration items separately to measure agreement. Each item was counted per category to determine how many of these misses the cross-encoder fixed, which is defined as moving the gold code into the top 5 (`notebooks/error_categories_by_stage.ipynb`). These labels describe the misses of dense retrieval and its cross-encoder; the errors of the final pipeline were not labelled.

### Software

LabLink is a Python package with a command-line interface (`lablink`), a conda environment from conda-forge (`environment.yml`), offline unit tests (`pytest`) and linting (`ruff`), developed in git. The README lists every command in order, including the scripts that rebuild the dictionary and the final lists and the batch scripts for the Pegasus runs (`tools/dictionary/pegasus/`). `reproduce.sh` re-runs the analysis. It was run from a fresh clone with a new environment. Without the LOINC table it reproduced every result file from the committed per-item outputs, and with the LOINC release it rebuilt the output of every stage and matched the committed outputs item for item.

## Results

### Stages side by side

{{table:climb_dev}}

*Development items (`results/ablation_by_split.tsv`, `results/dictionary_apply/ablation/ablation_by_split.tsv`). The LLM stage returns one code or none, so it has no recall beyond rank 1.*

{{table:climb_test}}

*Test items, scored once. The first five rows come from stages developed before the split existed, while looking at all items.*

Dense retrieval put the gold code first for {{test_retrieval_r1}} of test items (dev {{dev_retrieval_r1}}). Lexical retrieval raised this to {{test_hybrid_r1}} and the cross-encoder to {{test_rerank_hybrid_r1}}. The dictionary queries and the learned reranker brought the largest single step, to {{test_learned_r1}} (dev {{dev_learned_r1}}), with the gold code among the top 5 for {{test_learned_r5}} and among the top {{retrieval_k}} for {{test_learned_r50}}. The LLM stage with keep-first reached {{test_final_r1}} (dev {{dev_final_r1}}); it declined on {{test_final_abstain}} of test items and was right on {{test_final_precision}} of the items it answered.

On all {{movement_n}} scorable items (measured before the split), the cross-encoder over dense retrieval moved {{moved_6_50_to_top5}} of the {{moved_6_50}} items whose gold code dense retrieval had ranked 6 to {{retrieval_k}} into the top 5, {{moved_6_50_to_top1}} of them to rank 1, and lost {{lost_top1_after_rerank}} items that retrieval had right at rank 1 (`results/rerank_movement.json`). For {{gold_beyond_50}} items the gold code was not among the {{retrieval_k}} retrieved at all, which no later stage can repair.

### The LLM stage on the final lists

{{table:prompt_runs}}

*Every run was shown the same lists, the top {{final_top_n}} of the learned reranker. Keep-first rows on dev use the threshold chosen on the other folds, on test the fixed {{keep_first}}.*

{{table:pairs_final}}

*Paired comparisons on the same items (`results/dictionary_apply/llm_prompt/prompt_runs_pairs.tsv` and `prompt_runs_pairs_test.tsv`).*

On its own, without keep-first, the LLM was not clearly better than the learned reranker it chose from. On test it was right on {{test_plain_vs_base_a_only}} items the reranker missed and missed {{test_plain_vs_base_b_only}} the reranker got (p {{test_plain_vs_base_p}}; dev p {{dev_plain_vs_base_p}}). It answered fewer items, so it was right more often when it did answer ({{test_plain_precision}} against {{test_learned_r1}} for the reranker on test). With keep-first the gain over the reranker alone was {{test_main_vs_base_a_only}} against {{test_main_vs_base_b_only}} items on test (p {{test_main_vs_base_p}}) and {{dev_main_vs_base_a_only}} against {{dev_main_vs_base_b_only}} on dev (p {{dev_main_vs_base_p}}). Adding notes to the prompt helped on both parts (test p {{test_notes_vs_plain_p}}, dev p {{dev_notes_vs_plain_p}}). Explaining the pipeline in the prompt did not significantly change the number of right answers against the usual prompt with notes (test p {{test_pipe_vs_notes_p}}, dev p {{dev_pipe_vs_notes_p}}); it made the model decline more often.

{{table:bands_final}}

*Items grouped by the learned reranker's score for its first code; LLM = usual prompt without notes, without keep-first (`prompt_runs_by_score.tsv`, `prompt_runs_by_score_test.tsv`).*

The reranker and the LLM were right on different groups of items. In the highest score band ({{test_top_band_n}} test items) the reranker's first code was right for {{test_top_band_base}} of items and the LLM's answer for {{test_top_band_llm}}; in the two lowest bands ({{test_low_band_n}} items) the reranker was right for {{test_low_band_base}} and the LLM for {{test_low_band_llm}}. Keep-first uses this by keeping the reranker's code where the reranker is confident and asking the LLM elsewhere.

### Where the gold code is lost

{{table:shown_final}}

*Final lists. Near code: an equivalent, broader or narrower code, the same quantity in mass or moles, or the same test in another specimen or method (`prompt_runs.tsv`, `prompt_runs_test.tsv`).*

The LLM could only return the gold code where it was among the candidates shown. It was among the {{final_top_n}} candidates shown for {{dev_shown_n}} dev items ({{dev_shown_share}}) and {{test_shown_n}} test items ({{test_shown_share}}). Where it was not shown, the LLM declined on about half of these items and otherwise chose a near code or another code; where it was shown, more of its errors were another code than a near code. Of the {{n_dev}} dev items, the gold code was ranked between the {{final_top_n}} shown and the {{retrieval_k}} retrieved for {{dev_21_50}}, and was not among the {{retrieval_k}} for {{dev_not_in_50}} (test {{test_21_50}} and {{test_not_in_50}}). Across all scorable items, {{n_gold_absent}} gold codes are not in the catalog. The main run takes, for each item, either the reranker's first code (where its score reaches {{keep_first}}) or this LLM run's answer, so its errors are a mix of the two runs in the table.

### Earlier LLM runs on the older lists (development items only)

{{table:earlier_llm_dev}}

*The cross-encoder's top candidates of the hybrid list, before the dictionary and the learned reranker (`results/ablation_by_split.tsv`). These runs cannot be compared directly with the final runs, which were shown better lists.*

{{table:paired_dev}}

On these older lists Claude Sonnet 5.5 was right on {{dev_sonnet_r1}} of dev items, declined on {{dev_sonnet_abstain}} and was right on {{dev_sonnet_precision}} of the items it answered. It was right where the cross-encoder's first code was wrong on {{sonnet_vs_rerank_only_sonnet}} items, and the reverse happened on {{sonnet_vs_rerank_only_rerank}} (p {{sonnet_vs_rerank_p}}). For comparison, the learned reranker alone, without any LLM, reaches {{dev_learned_r1}} on the same dev items.

### Human review

The LLM stage's precision when answering ({{test_final_precision}} on test) is too low to accept its answers unread. Three ways to let some items skip review were examined on dev items.

Agreement between models, tested with the earlier Claude runs (`tools/checkpoints/route_dev.py`, `results/checkpoint_routing_dev.tsv`):

{{table:routing_dev}}

No agreement rule reached a precision above {{routing_best_precision}}.

Isabel tested the cross-encoder's margin between its top two scores (issue #3; `notebooks/review_threshold.ipynb`, `results/threshold_rerank_hybrid.json`). No margin threshold that accepts at least {{threshold_min_auto}} dev items unread reached a precision of {{threshold_targets}}. The best precision with at least {{threshold_min_auto}} items accepted was {{threshold_best_precision}}, at a margin of {{threshold_best_threshold}}, with {{threshold_best_n_auto}} items accepted.

On dev items the learned reranker's score picked out confident answers better than the cross-encoder's margin did. In its highest band ({{top_band_label}}), which held {{dev_top_band_n}} dev items ({{dev_top_band_share}}), its first code was right for {{dev_top_band_base}} of items, against {{threshold_best_precision}} for the best margin threshold with {{threshold_best_n_auto}} items. This meets the lowest precision target of issue #3 on dev and misses the next one, and the band was not chosen in advance as a review rule. Every answer therefore goes to a person, and agreement only sets the order of the queue (`CHECKPOINTS.md`). The review command was built and tested, but no review session was run, so the time a review takes and how often a reviewer changes the proposed code are not measured.

### Error analysis

{{table:error_categories}}

*Isabel's labels of the {{n_misses}} misses of dense retrieval, all scorable items (`results/annotation_check.json`).*

The three largest categories, {{top3_names}}, together account for {{top3_share}} of the misses, which points to terminology and LOINC metadata as the first things to improve (`docs/error_analysis.md`). The categories are one reviewer's reading. To see how far they depend on the reviewer, both authors labelled the same {{calibration_n}} misses separately and chose the same category for {{calibration_n_agree}} of them (Cohen's kappa {{calibration_kappa}}; `lablink annotations check`, `results/annotation_check.json`). The category counts therefore describe how one reviewer read the misses, and a second reviewer would have placed many of them in other categories.

{{table:error_by_stage}}

*Misses of dense retrieval that the cross-encoder fixed, by category (issue #4, `notebooks/error_categories_by_stage.ipynb`, `results/error_categories_by_stage.tsv`).*

The cross-encoder fixed {{fixed_total}} of the {{n_misses}} misses ({{fix_rate_total}}) and introduced {{new_misses_after_rerank}} new ones, which are not labelled, so the misses fell from {{n_misses}} to {{misses_after_rerank}}. It fixed {{axis_fix_rate}} of the wrong-kind-of-result misses and {{synonym_fix_rate}} of the same-test-different-name misses. It fixed {{not_in_catalog_fixed}} of the misses whose gold code is not in the catalog, as expected, since no reranker can return a code that is not in the catalog.

## Discussion

The dictionary queries and the learned reranker gave the largest single gain. Accuracy at rank 1 rose from {{test_rerank_hybrid_r1}} to {{test_learned_r1}} on test items ({{dev_rerank_hybrid_r1}} to {{dev_learned_r1}} on dev). Both were built on dev items only, and the test score matches the held-out dev score, so the gain held on items they were not built from.

The LLM added a smaller gain and the option to decline. Choosing from the same {{final_top_n}} candidates, the LLM alone was not clearly better than the reranker's first code. Combined with keep-first it was better ({{test_final_r1}} against {{test_learned_r1}} on test, p {{test_main_vs_base_p}}), and it declined on {{test_final_abstain}} of test items, which reach the reviewer without a proposed code. Constraining the LLM to the candidates worked as designed and also sets a ceiling on what it can reach. The gold code was among the candidates shown for {{test_shown_prop}} of test items and among the {{retrieval_k}} retrieved for {{test_learned_r50}}. Below that ceiling, more items were lost in choosing among the candidates than in retrieving them, and in the error analysis of the earlier retrieval stage the largest category was the same test under a different name.

The reported LLM is a local open-weights model that ran on university GPUs, with no data sent to an outside service. Using a local LLM kept the data within the university's computing environment, but it remains unclear whether a larger API-based model would perform better on the final candidate lists. The Claude runs used the older lists, on which Claude Sonnet 5.5 was right on {{dev_sonnet_r1}} of dev items; the learned reranker alone reaches {{dev_learned_r1}} on the same items without any LLM. Because the Claude models never saw the final lists, the two results cannot be compared directly.

The results also support keeping human review as part of the pipeline. Precision when answering was {{test_final_precision}} on test, and neither agreement between models nor the cross-encoder margin found a set of items safe to accept unread. Similarly, {{cryptic_still_missing}} of the {{cryptic_misses}} cryptic errors remained unresolved after reranking, showing how difficult it can be to interpret short or hospital-specific test names without additional context. Overall, although each stage contributed to improved performance, no stage, the LLM included, was accurate enough for its codes to be accepted without review.

The evaluation has several limitations. Dense retrieval in its second version, the cross-encoder and the hybrid retrieval were developed before the split, so their test numbers are optimistic. The dictionary and the learned reranker were built on dev items, so they may have learned the {{twins_same_fields}} test items that have a dev item with the same label, fluid and category through that dev item, and the test numbers may be slightly optimistic. The leak audit does not cover the final LLM runs. Each item has one curated gold code, which may itself be wrong; the reviewer doubted the gold code for {{n_gold_doubtful}} of the misses. All items come from one hospital's dictionary. Each prompt was run once with one LLM, and an earlier probe found that a local model's answers do not always repeat between runs (`results/local_repeat_probe.tsv`). The Claude runs cover dev items only.

The error analysis and the review step have limitations of their own. The error categories describe the misses of an earlier stage and are one reviewer's reading. Two reviewers chose the same category for only {{calibration_n_agree}} of {{calibration_n}} calibration items (Cohen's kappa {{calibration_kappa}}), which limits the reliability of the error taxonomy and suggests that the category definitions need refinement, and some misses could reasonably belong to more than one category, which makes the category counts subjective. The {{new_misses_after_rerank}} misses that the cross-encoder introduced were not labelled. No review session was run, so the cost of review was not measured.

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
- **Isabel Berdecio:** Manually annotated all {{n_misses}} retrieval misses and {{calibration_n}} calibration items, and conducted the retrieval error analysis (`docs/error_analysis.md`). Developed two Python-based Jupyter notebooks using Pandas, NumPy, and Matplotlib: `review_threshold.ipynb` (Issue #3), which evaluated reranker confidence thresholds, precision, and automatic acceptance rates to assess the need for human review; and `error_categories_by_stage.ipynb` (Issue #4), which joined datasets, calculated category-specific error counts and resolution rates, and evaluated the effectiveness and limitations of reranking. Contributions also included validation of evaluation results, technical documentation, report and repo review.
- **Both:** writing and revising the report, the class presentation, and the calibration labels (each labelled the same {{calibration_n}} items).

## Data and code availability

Code: https://github.com/aram-yan/lablink-pubh6854 (public), with the full development history, the final pipeline and Isabel's notebooks included. `bash reproduce.sh` recomputes every number in this report from the committed per-item stage outputs and checks each result file against a reference copy, with no LOINC licence, GPU or API key; `bash reproduce.sh --loinc ZIP` first rebuilds every stage from the reader's own LOINC download, and adding `--llm` asks `gemma4:31b` again on the reader's GPU server. Data: the MIMIC-IV demo dictionary and the curated mapping are downloaded by `lablink fetch`, the mapping pinned to the `mimic-code` version every result was scored against; the LOINC table needs a free registration at loinc.org and is not redistributed. The repository holds LOINC codes (the per-item stage outputs in `reproduction/`) and the LOINC names shown to the labellers (`annotations/`), not the LOINC table. The batch scripts of the final LLM runs on GW's Pegasus cluster are in `tools/dictionary/pegasus/`.

## References

[@mcdonald2003]: McDonald CJ, Huff SM, Suico JG, Hill G, Leavelle D, Aller R, et al. LOINC, a universal standard for identifying laboratory observations: a 5-year update. Clin Chem. 2003;49(4):624-33. doi:10.1373/49.4.624. PMID: 12651816.
[@lin2010]: Lin MC, Vreeman DJ, McDonald CJ, Huff SM. Correctness of voluntary LOINC mapping for laboratory tests in three large institutions. AMIA Annu Symp Proc. 2010;2010:447-51. PMID: 21347018; PMCID: PMC3041457.
[@johnson2023mimiciv]: Johnson AEW, Bulgarelli L, Shen L, Gayles A, Shammout A, Horng S, et al. MIMIC-IV, a freely accessible electronic health record dataset. Sci Data. 2023;10(1):1. doi:10.1038/s41597-022-01899-x. PMID: 36596836; PMCID: PMC9810617.
[@mimiccode]: MIT Laboratory for Computational Physiology. MIMIC Code Repository (mimic-code) [software]. GitHub; [cited 2026 Dec 3]. Available from: https://github.com/MIT-LCP/mimic-code
[@johnson2018code]: Johnson AEW, Stone DJ, Celi LA, Pollard TJ. The MIMIC Code Repository: enabling reproducibility in critical care research. J Am Med Inform Assoc. 2018;25(1):32-9. doi:10.1093/jamia/ocx084. PMID: 29036464; PMCID: PMC6381763.
[@soroush2024]: Soroush A, Glicksberg BS, Zimlichman E, Barash Y, Freeman R, Charney AW, et al. Large language models are poor medical coders: benchmarking of medical code querying. NEJM AI. 2024;1(5):AIdbp2300040. doi:10.1056/AIdbp2300040. PMID: 42932751.
[@mimicdemo]: Johnson A, Bulgarelli L, Pollard T, Horng S, Celi LA, Mark R. MIMIC-IV Clinical Database Demo (version 2.2) [Internet]. PhysioNet; 2023. doi:10.13026/dp1f-ex47.
[@pollard2026physionet]: Pollard T, Moody BE, Lehman LWH, Gow BJ, Fernandes C, Xie C, et al. PhysioNet as a global platform for biomedical research. Nat Health. 2026;1(8):792-5. doi:10.1038/s44360-026-00096-z.
[@reimers2019]: Reimers N, Gurevych I. Sentence-BERT: sentence embeddings using Siamese BERT-networks. In: Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP); 2019; Hong Kong, China. Association for Computational Linguistics; 2019. p. 3982-92. doi:10.18653/v1/D19-1410.
[@minilmcard]: Sentence Transformers. all-MiniLM-L6-v2 [model card on the Internet]. Hugging Face; [cited 2026 Dec 14]. Available from: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
[@douze2024faiss]: Douze M, Guzhva A, Deng C, Johnson J, Szilvasy G, Mazaré PE, et al. The Faiss library [Internet]. arXiv:2401.08281. 2024. doi:10.48550/arXiv.2401.08281.
[@robertson2009]: Robertson S, Zaragoza H. The probabilistic relevance framework: BM25 and beyond. Found Trends Inf Retr. 2009;4(1-2):1-174. doi:10.1561/1500000019.
[@cormack2009]: Cormack GV, Clarke CLA, Buettcher S. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. In: Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '09); 2009 Jul 19-23; Boston, MA, USA. New York (NY): ACM; 2009. p. 758-9. doi:10.1145/1571941.1572114.
[@nogueira2019]: Nogueira R, Cho K. Passage re-ranking with BERT [Internet]. arXiv:1901.04085. 2019. doi:10.48550/arXiv.1901.04085.
[@crossencodercard]: Cross-encoder. ms-marco-MiniLM-L6-v2 [model card on the Internet]. Hugging Face; [cited 2026 Dec 14]. Available from: https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 (the runs recorded the earlier id cross-encoder/ms-marco-MiniLM-L-6-v2, which now redirects here).
[@friedman2001]: Friedman JH. Greedy function approximation: a gradient boosting machine. Ann Stat. 2001;29(5):1189-232. doi:10.1214/aos/1013203451.
[@pedregosa2011]: Pedregosa F, Varoquaux G, Gramfort A, Michel V, Thirion B, Grisel O, et al. Scikit-learn: machine learning in Python. J Mach Learn Res. 2011;12(85):2825-30. Available from: https://jmlr.org/papers/v12/pedregosa11a.html
[@gemma4report]: Gemma Team. Gemma 4 technical report [Internet]. arXiv:2607.02770. 2026. doi:10.48550/arXiv.2607.02770.
[@issue938]: Mauvila. Incorrect LOINC codes in d_labitems [Internet]. MIT-LCP/mimic-code issue #938. GitHub; 2020 Aug 28 [cited 2026 Dec 14]. Available from: https://github.com/MIT-LCP/mimic-code/issues/938
[@mimiciv22]: Johnson A, Bulgarelli L, Pollard T, Horng S, Celi LA, Mark R. MIMIC-IV (version 2.2) [Internet]. PhysioNet; 2023. doi:10.13026/6mm1-ek67. Release notes of version 2.0.
