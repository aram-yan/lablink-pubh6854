# Checkpoints

Where a person checks an AI step in LabLink, and what code checks first.
Started in the Week 13 practical (2026-11-18). Numbers come from files in
`results/` named next to them.

## LLM adjudication (`lablink adjudicate`)

- **What the AI does:** for each lab item, an LLM (Claude Sonnet 5.5) reads
  the item's label, fluid and category plus the reranker's top 20 LOINC
  candidates, and returns one of those codes or ABSTAIN.
- **Stakes if wrong: high.** A wrong code in the mapping table files a lab
  under another analyte, specimen, property or scale, and any analysis that
  pools labs by LOINC inherits it without any sign. On the 961 dev items the
  adjudicator answered 757 and 267 of those answers disagree with the
  curated mapping (precision 0.647; `results/metrics_adjudicate_dev.json`).
- **Can code detect it? Partly.**
  - Built: a code outside the candidate list becomes ABSTAIN
    (`enforce_candidate_set`, outcome `out_of_set`). 0 cases on dev.
  - Built today: agreement routing, measured on dev only
    (`tools/checkpoints/route_dev.py`, `results/checkpoint_routing_dev.tsv`).
    No agreement rule makes unread acceptance safe:

    | Accept the LLM code unread when | Accepted unread | Wrong among them | Precision | Sent to a person |
    |---|---|---|---|---|
    | it answered at all | 757 | 267 | 0.647 | 204 |
    | Sonnet and Haiku agree | 621 | 198 | 0.681 | 340 |
    | Sonnet agrees with the reranker top 1 | 342 | 94 | 0.725 | 619 |
    | all three agree | 297 | 72 | 0.758 | 664 |

  - Not built yet: a specimen rule (the item's fluid against the chosen
    code's System axis, using `normalize.FLUID_TO_SPECIMEN`) and a scale
    rule (quantitative item, ordinal or nominal code).
  - Code cannot choose between candidates that pass every rule, for example
    mass versus molar concentration of the same analyte.
- **Who checks what code can't, against what source:** Aram, against the
  LOINC table's axes for the chosen code (component, property, system,
  scale, method) and the MIMIC `d_labitems` row (label, fluid, category).
  Isabel's labelling page could carry this queue if the team extends
  issue #1 to LLM choices; that is a proposal, not agreed. The curated
  mapping is used to measure the checkpoint, never as the review source. For
  the 249 items with no curated code, a person is the only check.
- **Trigger:** every adjudication run whose output will enter the mapping
  table (new candidates, prompt or model).
- **Pass criterion:** the code is in the candidate list (hard rule). Beyond
  that, no code enters the final mapping as accepted without a person's
  decision, because the best rule found on dev still lets 72 of 297 wrong
  codes through. Agreement sets the review order: the 664 items where the
  three disagree first (399 of them wrong or abstained, 0.60 per item read),
  then the 297 where all agree (72 wrong, 0.24 per item read). A blind
  sample, where the reviewer picks from the candidates before seeing the
  LLM's choice, measures anchoring on the LLM answer.
- **On fail:** the item keeps ABSTAIN in the mapping table and stays in the
  review queue; an item the reviewer cannot resolve stays unmapped and is
  counted, not guessed.
- **Record:** the LLM side is already logged per item (outcome, rationale,
  raw response in `results/candidates_adjudicate_*.parquet`, answers in
  `results/llm_cache_*.jsonl`). Review decisions go to the
  `review_decisions` table in `src/lablink/db.py` (run, reviewer, decision,
  code, time, note), written by `lablink review` (`src/lablink/review.py`).
- **How it is run:** `lablink load-predictions` puts the reranked candidates
  and each adjudication table into DuckDB and refuses an adjudication code
  that is not a candidate of its input run. `lablink review --run <the
  adjudication run> --agree-with <the other runs>` then queues every item,
  those where the runs disagree first. The reviewer accepts the LLM's code,
  picks another candidate or skips; a skipped item stays unmapped and is
  counted. Like the LLM, the reviewer can only choose among the item's
  candidates; a code from outside them cannot be entered (decided by Aram,
  2026-11-20). Not built: the blind sample.
- **Where it sits in the pipeline:** after `lablink adjudicate` (input: the
  reranked hybrid candidates), before the mapping is written to DuckDB and
  before any test-split number is reported. The rule above was chosen on
  dev items only; the test split has not been touched.
