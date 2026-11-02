"""Stage 7: human-in-the-loop review CLI for low-confidence mappings.

Shared. Shows a lab item plus its top candidates, records accept/override/skip
decisions in the database (db.py) with reviewer id and timestamp.
"""
from __future__ import annotations

from pathlib import Path


def review_session(db_path: Path, reviewer: str, threshold: float, limit: int = 50) -> int:
    """Interactive loop over low-confidence predictions; returns decisions recorded."""
    raise NotImplementedError("TODO(shared): iterate low-confidence predictions, record decisions")
