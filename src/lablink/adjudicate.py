"""Stage 5: optional LLM adjudication among retrieved candidates.

Owner: Aram. INVARIANT: the model is shown the candidate list and must return
either one of those LOINC codes or ABSTAIN. Any other output is treated as
ABSTAIN and logged. The model can therefore never hallucinate a code.
API key from the ANTHROPIC_API_KEY environment variable only.
"""
from __future__ import annotations

import pandas as pd

ABSTAIN = "ABSTAIN"
DEFAULT_MODEL = "claude-sonnet-5-5"


def enforce_candidate_set(choice: str | None, allowed: set[str]) -> str:
    """Pure helper used by adjudicate and tested offline: out-of-set -> ABSTAIN."""
    choice = (choice or "").strip()
    return choice if choice in allowed else ABSTAIN


def adjudicate(
    candidates: pd.DataFrame,
    queries: list[str],
    catalog: pd.DataFrame,
    model_name: str = DEFAULT_MODEL,
    top_n: int = 5,
) -> pd.DataFrame:
    """One row per query: query_idx, loinc (or ABSTAIN), rationale, raw_response."""
    raise NotImplementedError("TODO(Aram): prompt with top_n candidates, parse strictly")
