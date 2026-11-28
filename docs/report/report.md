<!--
Source of the LabLink final report (PUBH 6854). Draft started 2026-11-23.

Build:  conda run -n lablink python tools/report/build_report.py
        -> docs/report/build/report.md (git-ignored; read that one)

Numbers are never typed here. {{name}} and {{table:name}} are filled from the
files in results/ by tools/report/build_report.py, which says which file each
one comes from. A value whose file does not exist yet builds as a PENDING
marker and fills itself in once the file appears.

Markers:  [PENDING: ...] result not in yet   [DECIDE: ...] team decision
          [ISABEL: ...] Isabel writes        [CHECK: ...] verify before submitting
          [CITE: ...] reference to add or verify
          [DRAFT: ...] a point still to be written out
-->

# LabLink: mapping free-text hospital laboratory items to LOINC with retrieval, reranking and a constrained LLM

Aram Ghulijanyan, Isabel Berdecio

PUBH 6854 Applied Computing in Health Data Science, The George Washington University, Fall 2026

*Draft. Sections marked ISABEL are hers to write; every marker is listed by the build.*

## Abstract

[PENDING: written last, once the test-split numbers are in. Outline below.]

**Background.** Hospital laboratory dictionaries are local free text; reusing lab data across sites needs a mapping to LOINC, which is slow manual work. **Methods.** A staged pipeline maps the {{n_items}} laboratory items of the MIMIC-IV demo dictionary to LOINC: normalization, dense and lexical retrieval over a local catalog of {{n_catalog}} codes, cross-encoder reranking, and an LLM that may only choose among the retrieved candidates or decline. Each stage is scored against the curated MIMIC mapping on a fixed development part and, once, on a held-out test part. **Results.** On the {{n_dev}} development items the reranked candidates put the correct code first for {{dev_rerank_hybrid_r1}} of items; the LLM stage raised this to {{dev_sonnet_r1}}, declined on {{dev_sonnet_abstain}} and was right on {{dev_sonnet_precision}} of the items it answered. On the test items: {{test_sonnet_r1}}. **Conclusion.** [PENDING: conclusion, after the test run.]

## Introduction

Laboratory results are widely used in clinical research, but each hospital names its tests in its own dictionary. Pooling those results, or comparing them across sites, needs a mapping of every local test to a standard vocabulary. LOINC is that standard for laboratory observations [CITE: McDonald et al., Clin Chem 2003]. Each LOINC code fixes six axes of a test (component, property, timing, system, scale and method), so a correct mapping must get all six right, not only the analyte. Mapping is done by hand by experts and is slow, and audits of existing mappings have found frequent errors [CITE: Lin et al., AMIA 2010, correctness of voluntary LOINC mapping].

MIMIC-IV is a public, de-identified database from a large academic hospital [CITE: Johnson et al., Sci Data 2023]. Its laboratory dictionary is free text, and a curated mapping of those items to LOINC is published alongside it [CITE: MIT-LCP mimic-code repository]. [CHECK: the proposal says MIMIC-IV removed LOINC codes from its lab items table because the mappings were unreliable; find the source before keeping this.] The dictionary and the curated mapping together make a realistic public testbed for automatic mapping.

Large language models can propose codes for free text, but used on their own they can return codes that do not exist or do not fit [CITE: Soroush et al., NEJM AI 2024, LLMs as medical coders]. Retrieval narrows the choice to real codes from the terminology. This project combines the two: retrieval and reranking propose candidates, and the LLM may only choose one of them or decline, so it cannot invent a code.

**Question.** How accurately can a retrieval pipeline with an LLM assign LOINC codes to free-text lab items, scored against the curated MIMIC mapping, and which pipeline stages earn their place?

## Methods

### Data

The input is the laboratory dictionary (`d_labitems`) of the MIMIC-IV Clinical Database Demo v2.2 on PhysioNet, openly licensed (ODbL) [CITE: PhysioNet demo dataset]: {{n_items}} items, each with a free-text label, a fluid and a lab category. The reference standard is the curated mapping `d_labitems_to_loinc.csv` from the MIT-LCP `mimic-code` repository. {{n_scorable}} items have a gold LOINC code and are scored; {{n_in_gold_without_loinc}} are listed in the mapping without a code and {{n_absent_from_gold}} are absent from it. Those are not scored (`results/coverage.json`).

The LOINC table (release {{loinc_version}}) was downloaded from loinc.org under its licence, which does not allow redistribution, so the repository builds the catalog locally and never stores LOINC content. The catalog keeps active laboratory-class codes: {{n_catalog}} codes. {{n_gold_absent}} gold codes fall outside it, so no stage can map more than {{ceiling}} of the scorable items (`results/recall_ceiling.json`):

{{table:ceiling_absent}}

### Development and test parts

The scorable items were split once into a development (dev) part and a held-out test part, {{test_share}} test, stratified by fluid and lab category, with seed {{split_seed}}: {{n_dev}} dev and {{n_test}} test items (`tools/evaluation/split.json`, committed and never redrawn). Prompts, rules and thresholds were developed on dev items only, and the test part is scored once for this report. Dense retrieval in its second version, the reranker and the hybrid retrieval were developed before the split existed, while looking at all items, so their test numbers are not a clean held-out estimate.

A leakage audit (`tools/evaluation/leak_audit.py`) checks that the two parts are disjoint and cover the scorable items exactly, that each of the {{leak_runs_checked}} saved runs stayed inside its part, and that no prompt sent to an LLM contains a gold code or an item identifier. It also counts {{twins_same_fields}} test items that have a dev item with the same label, fluid and category; {{twins_same_gold}} of these share the gold code. [DECIDE: report the dev–test twins as a limitation only, or also give test numbers without them.]

### Pipeline

Every stage writes the same long table (item, rank, LOINC code), so one scoring function serves every stage.

1. **Normalization.** Labels are lower-cased and stripped of punctuation, unambiguous lab abbreviations are expanded from a small curated table, and the MIMIC fluid is turned into LOINC specimen words (`src/lablink/normalize.py`).
2. **Catalog text.** Each LOINC code is represented by its long common name, its component, its system (specimen) and, space permitting, its related names (`src/lablink/catalog.py`).
3. **Dense retrieval.** Queries and catalog texts are embedded with `{{retrieval_model}}` [CITE: Reimers and Gurevych, EMNLP 2019] and searched exactly by inner product with FAISS [CITE: Johnson, Douze and Jégou, IEEE Trans Big Data]; the top {{retrieval_k}} candidates are kept.
4. **Hybrid retrieval.** BM25 over the same texts [CITE: Robertson and Zaragoza 2009] is fused with the dense list by reciprocal rank fusion [CITE: Cormack et al., SIGIR 2009]; settings `{{hybrid_model}}`.
5. **Reranking.** A cross-encoder, `{{rerank_model}}` [CITE: Nogueira and Cho 2019, passage re-ranking], rescores every candidate. The difference between the top two scores is kept as a confidence margin.
6. **LLM adjudication.** The LLM (`{{adjudicate_model}}`, effort `{{adjudicate_effort}}`) sees the item's label, fluid, category and normalized query with the reranker's top {{adjudicate_top_n}} candidates and their LOINC long names, and returns one of those codes or ABSTAIN with a short rationale. Any other output is turned into ABSTAIN by code (`enforce_candidate_set`, unit-tested). Answers are cached by request, so tables can be rebuilt without new calls.
7. **LLM ranking (experimental).** A second design, `lablink llm-rank`, asks the LLM to reorder the top {{cascade_k}} candidates in two shrinking rounds; it cannot add a code and never declines. [CHECK: the dev run used the default rounds of `llm_rank.DEFAULT_SHOWS`; the metrics file does not record them.]
8. **Human review.** `lablink load-predictions` stores a run in a DuckDB database and `lablink review` shows a reviewer each item with its candidates and their LOINC axes. The reviewer accepts the proposed code, chooses another candidate, or skips; each decision is stored with reviewer, time and note. `CHECKPOINTS.md` sets the rule that no LLM-chosen code enters the mapping without a person's decision, and that the reviewer, like the LLM, chooses among the candidates only.

### Evaluation

Each scorable item has exactly one gold code, so the share of items whose gold code is in a stage's top k is recall@k; it equals precision@k as the proposal defines it. For the LLM adjudicator, which returns one code or none, three numbers are reported: recall@1 (right answers over all items), the share of items it declined, and precision when answering. A run is scored on a part only if it answered every item of that part. Two stages are compared on the same items with an exact two-sided binomial test on the items where exactly one of them is right (McNemar's test; `tools/local_llm/compare_sample.py`). [DECIDE: move `compare_sample.py`, which compares API runs too, out of `tools/local_llm/`.]

### Software

LabLink is a Python package with a command-line interface (`lablink`), a conda environment from conda-forge (`environment.yml`), offline unit tests (`pytest`) and linting (`ruff`), developed in git. The README lists every command in order. [CHECK: re-run the whole pipeline from a fresh clone following the README before submission.]

## Results

### Stages side by side on the development items

{{table:ablation_dev}}

*All rows are over the same {{n_dev}} dev items (`results/ablation_by_split.tsv`). The LLM adjudicator returns one code or none, so it has no recall beyond rank 1.*

Dense retrieval put the gold code first for {{dev_retrieval_r1}} of dev items. Lexical retrieval and reranking raised this to {{dev_rerank_hybrid_r1}}, with the gold code among the top {{adjudicate_top_n}} for {{dev_rerank_hybrid_r20}} and among the top {{retrieval_k}} for {{dev_rerank_hybrid_r50}}. Choosing among those {{adjudicate_top_n}}, the LLM adjudicator was right on {{dev_sonnet_r1}} of all dev items: it declined on {{dev_sonnet_abstain}} and was right on {{dev_sonnet_precision}} of the items it answered. It returned a code outside its candidates {{dev_sonnet_out_of_set}} times. The smaller model, Claude Haiku 5.5, reached {{dev_haiku_r1}} with precision {{dev_haiku_precision}}. The experimental ranking design reached {{dev_cascade_r1}} at rank 1 and {{dev_cascade_r5}} within the top 5 without declining, so it is not directly comparable with the adjudicator. [DECIDE: add the local open-weights rows (gemma4:12b, qwen3.5:9b), which are in the same table, as a secondary result.]

On all {{movement_n}} scorable items (measured before the split), the reranker over dense retrieval moved {{moved_6_50_to_top5}} of the {{moved_6_50}} items whose gold code dense retrieval had ranked 6 to {{retrieval_k}} into the top 5, {{moved_6_50_to_top1}} of them to rank 1, and lost {{lost_top1_after_rerank}} items that retrieval had right at rank 1 (`results/rerank_movement.json`). For {{gold_beyond_50}} items the gold code was not among the {{retrieval_k}} retrieved at all, which no later stage can repair.

### Paired comparisons on the development items

{{table:paired_dev}}

Claude Sonnet 5.5 was right where the reranker's top 1 was wrong on {{sonnet_vs_rerank_only_sonnet}} items, and the reverse happened on {{sonnet_vs_rerank_only_rerank}} (p {{sonnet_vs_rerank_p}}). Against Claude Haiku 5.5 the counts were {{sonnet_vs_haiku_only_sonnet}} and {{sonnet_vs_haiku_only_haiku}} (p {{sonnet_vs_haiku_p}}).

### Held-out test items

{{table:ablation_test}}

[DECIDE: which LLM configuration is the pipeline's reported LLM stage, fixed before the test run.] [PENDING: the LLM stage run once on the {{n_test}} test items.] On the test items the reranked candidates put the gold code first for {{test_rerank_hybrid_r1}}; the LLM stage reached {{test_sonnet_r1}}, declined on {{test_sonnet_abstain}} and had precision {{test_sonnet_precision}} when answering.

### Where the gold code is lost

[PENDING: a table, computed by code, of where each dev item loses its gold code: not in the catalog, not retrieved, retrieved below the candidates shown to the LLM, shown but not chosen, or declined.]

### Human review

The adjudicator's precision is too low to accept its answers unread. On dev items, agreement between models was tested as a way to decide which answers may skip review (`tools/checkpoints/route_dev.py`, `results/checkpoint_routing_dev.tsv`):

{{table:routing_dev}}

No rule reached a precision above {{routing_best_precision}}, so every answer goes to a person, and agreement only sets the order of the queue (`CHECKPOINTS.md`).

[PENDING: whether the reranker's margin lets some items skip review (issue 3, Isabel; `results/threshold_rerank_hybrid.json`).] The best precision above any margin threshold was {{threshold_best_precision}}, with {{threshold_best_n_auto}} items above it.

[PENDING: a review session with `lablink review` on dev items: items reviewed, codes accepted, changed and skipped, from `lablink review --summary`.]

### Error analysis

[ISABEL: error analysis of the misses (issue 1, `docs/error_analysis.md`) and which error types each stage fixed (issue 4).]

The error categories were assigned by one reviewer. To see how far they depend on the reviewer, both authors labelled the same {{calibration_n}} misses separately and chose the same category for {{calibration_n_agree}} of them (Cohen's kappa {{calibration_kappa}}; `lablink annotations check`, `results/annotation_check.json`). The category counts are therefore one reviewer's reading: they describe the misses and are not a measurement that a second reviewer would reproduce.

## Discussion

[DRAFT: points to write up; Aram and Isabel]

- The LLM stage is the largest single gain: rank-1 accuracy from {{dev_rerank_hybrid_r1}} to {{dev_sonnet_r1}} on dev items, a difference the paired test does not attribute to chance (p {{sonnet_vs_rerank_p}}).
- Constraining the LLM to retrieved candidates worked as designed: {{dev_sonnet_out_of_set}} out-of-set answers. The cost is that the LLM can never be better than the candidate list: the gold code was among the {{adjudicate_top_n}} shown for {{dev_rerank_hybrid_r20}} of dev items.
- Declining is useful: on the items it answered the LLM was right {{dev_sonnet_precision}} of the time. That is still too low for unreviewed use, which is why review is part of the pipeline and not an option.
- [DRAFT: what retrieval and reranking each contributed, from the ablation table.]
- Limitations: retrieval v2, reranker and hybrid were developed before the split, so their test numbers are optimistic; dev–test twins; one curated gold code per item, which may itself be wrong; one hospital's dictionary; the LLM models and prices change over time; the cached LLM answers contain LOINC names and cannot be shared, so reproducing the LLM rows needs new API calls; the error categories are one reviewer's reading, and two reviewers chose the same category for only {{calibration_n_agree}} of {{calibration_n}} calibration items. [CHECK: anything else from the error analysis.]
- Future work: sharper definitions of the error categories, with a rule for misses that fit more than one, followed by a second independent labelling pass, so that the category counts can be checked between reviewers. [DRAFT: other future work.]

## Use of generative AI

### In the product

The pipeline's LLM stage is an in-product use of generative AI. It is evaluated like any other stage, in the ablation above. Its outputs are constrained by code to the retrieved candidates, every answer is stored with its rationale, the prompts were checked for leaked gold codes, and no answer enters the mapping without review.

### In development

Development used Claude Code, Anthropic's coding agent, with the models named in `AI_USAGE.md` (Claude Fable 5.1, Claude Opus 5.5 and Claude Fable 5.2). [CHECK: which model did which part, from the log.] The log records, for each piece of work, what was asked, what the AI generated, what was kept, corrected or rejected, and how it was checked.

- **AI-generated:** most of the code and tests, drafted under Aram's direction and reviewed before commit. [CHECK: Aram]
- **Decided by the team, not the AI:** the candidate-set rule for the LLM, the fixed split and dev-only tuning, the review rule that every LLM answer goes to a person, that reviewers choose among candidates only, and that local models run only in a virtual machine.
- **How AI output was checked:** offline unit tests, numbers recomputed from the files rather than taken from the AI's account, the leakage audit, and reading raw logs.
- **Where the AI was wrong and was caught** (each in `AI_USAGE.md`): guessed download paths for the gold file that did not exist; a wrong explanation of why a local model's answers did not repeat, caught by reading the server's log; a task handed to Isabel without checking it against the data and the review rule, rewritten before it was sent; and a rebuild of the ablation table that would have scored dev-only LLM runs on test items, caught before it was rebuilt. [CHECK: choose the examples for the final report.]
- [ISABEL: AI use in her part of the work, or "no AI used".]

## Contributions

- **Aram Ghulijanyan:** architecture and integration; the normalization, catalog, retrieval, hybrid, reranking, LLM adjudication and LLM ranking stages; the experimental local-model backend; the dev/test split and the leakage audit; the review command and the DuckDB layer; the labelling tool; the report build. [CHECK: Aram]
- **Isabel Berdecio:** [ISABEL: her contributions, in her words.]
- **Both:** [DECIDE: report writing, presentation, and anything shared.]

## Data and code availability

Code: the `aram-yan/lablink` repository on GitHub. [DECIDE: the repository is private; give the instructor access or make it public before submission.] Data: the MIMIC-IV demo dictionary and the curated mapping are downloaded by `lablink fetch`; the LOINC table needs a free registration at loinc.org and is not redistributed.

## References

[CHECK: every reference below was drafted from memory by the AI; verify each against the source before submission.]

1. McDonald CJ, Huff SM, Suico JG, et al. LOINC, a universal standard for identifying laboratory observations: a 5-year update. Clin Chem. 2003;49(4):624-633.
2. Lin MC, Vreeman DJ, McDonald CJ, Huff SM. Correctness of voluntary LOINC mapping for laboratory tests in three large institutions. AMIA Annu Symp Proc. 2010:447-451.
3. Johnson AEW, Bulgarelli L, Shen L, et al. MIMIC-IV, a freely accessible electronic health record dataset. Sci Data. 2023;10:1.
4. Johnson A, Bulgarelli L, Pollard T, et al. MIMIC-IV Clinical Database Demo (version 2.2). PhysioNet. 2023.
5. MIT Laboratory for Computational Physiology. mimic-code: MIMIC code repository. GitHub.
6. Soroush A, Glicksberg BS, Zimlichman E, et al. Large language models are poor medical coders. NEJM AI. 2024;1(5).
7. Reimers N, Gurevych I. Sentence-BERT: sentence embeddings using Siamese BERT-networks. EMNLP-IJCNLP 2019.
8. Johnson J, Douze M, Jégou H. Billion-scale similarity search with GPUs. IEEE Trans Big Data. 2021;7(3):535-547.
9. Robertson S, Zaragoza H. The probabilistic relevance framework: BM25 and beyond. Found Trends Inf Retr. 2009;3(4):333-389.
10. Cormack GV, Clarke CLA, Büttcher S. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. SIGIR 2009.
11. Nogueira R, Cho K. Passage re-ranking with BERT. arXiv:1901.04085. 2019.
