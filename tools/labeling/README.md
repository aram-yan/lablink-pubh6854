# tools/labeling/

Browser tool for hand-labelling the retrieval misses (GitHub issue #1). It
is published as a private claude.ai artifact with a shared database, so labels
are saved as they are made and nothing is emailed:
https://claude.ai/artifact/DBw9Ws8roy3tHvTHM6yZyQ (opens only for people it is
shared with, signed in to claude.ai).

| File | What | Committed? |
|---|---|---|
| `index.html` | the page: one item at a time, category keys 1-7, note, filters, progress, TSV export | yes |
| `calibration_ids.json` | the 50 items both reviewers label for the agreement check (seed 6854, spread over fluid x gold_in_catalog) | yes |
| `results/labeling_queue.json` | one record per miss with the top-5 reranked candidates; published next to the page | no: it holds LOINC long names |

Both JSON files are written by `lablink export-queue`. The artifact URL, how to
republish and how labels are synced back into `annotations/` are in the
"Labelling tool" section of `CLAUDE.md`.

## Where labels are stored

- `labels/<itemid>`: the main label for an item (`category`, `note`,
  `reviewer`, `labelled_at`). One per item; a later save replaces it.
- `calibration/<itemid>--<reviewer>`: calibration answers, one per item and
  reviewer, so two reviewers never overwrite each other. Calibration mode
  shows only your own answers.

The artifact must stay private (shared by email invitation, never by public
link) because every row shows LOINC long names.
