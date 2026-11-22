"""Stage 8: DuckDB store for lab items, predictions, and review decisions.

Shared. One database file (default `results/lablink.duckdb`, git-ignored)
holds what the review step reads and what it records:

- `lab_items`: the d_labitems rows under review, with the normalised query;
- `runs`: one row per loaded candidate table; `run_id` is the <run> of
  `results/candidates_<run>.parquet`, `input_run` the run an adjudication
  table chose its codes from;
- `predictions`: the candidates of each run, one row per item and rank. An
  adjudication run has rank 1 only, and its code is the string ABSTAIN when
  the model abstained;
- `confidence`: one number per item and run where the stage has one (the
  reranker's top1 - top2 margin);
- `review_decisions`: the log written by `lablink review`. Rows are only
  ever added; the latest row per item and run is the decision in force.

Times (`loaded_at`, `reviewed_at`) are UTC.

The curated mapping is never loaded: it measures the pipeline and is not a
review source (CHECKPOINTS.md). LOINC names are not stored either; the
review command reads them from the local catalog.
"""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from lablink.adjudicate import ABSTAIN

ACCEPT, OVERRIDE, SKIP = "accept", "override", "skip"
DECISIONS = (ACCEPT, OVERRIDE, SKIP)

SCHEMA = """
CREATE TABLE IF NOT EXISTS lab_items (
    itemid INTEGER PRIMARY KEY,
    label TEXT NOT NULL,
    fluid TEXT,
    category TEXT,
    query_text TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    input_run TEXT,
    source TEXT,
    loaded_at TIMESTAMP NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    itemid INTEGER NOT NULL,
    stage TEXT NOT NULL,
    rank INTEGER NOT NULL,
    loinc TEXT NOT NULL,
    score DOUBLE,
    run_id TEXT NOT NULL,
    PRIMARY KEY (itemid, stage, rank, run_id)
);
CREATE TABLE IF NOT EXISTS confidence (
    itemid INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    confidence DOUBLE,
    PRIMARY KEY (itemid, run_id)
);
CREATE TABLE IF NOT EXISTS review_decisions (
    itemid INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    decision TEXT NOT NULL,
    loinc TEXT,
    reviewed_at TIMESTAMP NOT NULL,
    note TEXT
);
"""
TABLES = ("lab_items", "runs", "predictions", "confidence", "review_decisions")


def utc_now() -> datetime:
    """Current time in UTC without tzinfo, the form the TIMESTAMP columns hold."""
    return datetime.now(UTC).replace(tzinfo=None)


def init_db(path: Path):
    """Create the database file and tables; return an open DuckDB connection."""
    import duckdb  # imported here so the rest of the package has no hard dependency

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    return con


def to_predictions(
    candidates: pd.DataFrame, itemids, top: int | None = None
) -> pd.DataFrame:
    """A candidate table (query_idx, rank, loinc[, score]) keyed by itemid.

    `itemids` is the itemid per query_idx, that is, the itemid column of
    d_labitems in file order. `top` keeps the best ranks only. An
    adjudication table has no score; the column is then all missing.
    """
    out = candidates[candidates["rank"].le(top)] if top is not None else candidates
    itemids = pd.Series(list(itemids))
    if len(out) and out["query_idx"].max() >= len(itemids):
        raise ValueError(f"candidate table has a query_idx beyond the {len(itemids)} lab items")
    return pd.DataFrame({
        "itemid": itemids.to_numpy()[out["query_idx"].to_numpy()].astype("int64"),
        "rank": out["rank"].to_numpy().astype("int64"),
        "loinc": out["loinc"].astype(str).to_numpy(),
        "score": (out["score"].to_numpy() if "score" in out.columns else float("nan")),
    })


def to_confidence(table: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """itemid + confidence from a `lablink rerank` confidence table (its `margin`).

    Only itemid and margin are taken; the table's gold and correct columns
    are left behind. When the table names its top-1 code, that code must be
    the rank-1 prediction of the same item, which catches a confidence file
    that belongs to another run.
    """
    missing = {"itemid", "margin"} - set(table.columns)
    if missing:
        raise ValueError(f"confidence table lacks columns {sorted(missing)}")
    if "top1" in table.columns:
        top1 = predictions[predictions["rank"].eq(1)].set_index("itemid")["loinc"]
        both = table[table["itemid"].isin(top1.index)]
        differ = both["top1"].astype(str).to_numpy() != top1.reindex(both["itemid"]).to_numpy()
        if differ.any():
            raise ValueError(
                f"confidence table disagrees with the rank-1 prediction for {int(differ.sum())} "
                "items; it was made from another candidate table"
            )
    return table[["itemid", "margin"]].rename(columns={"margin": "confidence"})


def load_items(con, items: pd.DataFrame) -> int:
    """Insert or refresh lab items (itemid, label, fluid, category, query_text)."""
    frame = items[["itemid", "label", "fluid", "category", "query_text"]]
    con.register("_incoming_items", frame)
    try:
        con.execute(
            "INSERT OR REPLACE INTO lab_items "
            "SELECT itemid, label, fluid, category, query_text FROM _incoming_items"
        )
    finally:
        con.unregister("_incoming_items")
    return len(frame)


def _check_predictions(predictions: pd.DataFrame) -> None:
    if predictions.empty:
        raise ValueError("no predictions to load")
    if predictions.duplicated(["itemid", "rank"]).any():
        raise ValueError("predictions repeat an (itemid, rank) pair")
    without_top = set(predictions["itemid"]) - set(
        predictions.loc[predictions["rank"].eq(1), "itemid"]
    )
    if without_top:
        raise ValueError(f"{len(without_top)} items have no rank-1 prediction")


def _check_chosen_among_candidates(con, input_run: str) -> None:
    """Hard rule of the adjudication checkpoint: a chosen code is one of the candidates."""
    if con.execute("SELECT count(*) FROM runs WHERE run_id = ?", [input_run]).fetchone()[0] == 0:
        raise ValueError(f"input run {input_run!r} is not loaded; load its candidate table first")
    outside = con.execute(
        "SELECT p.itemid FROM _incoming_predictions p WHERE p.loinc <> ? AND NOT EXISTS ("
        "SELECT 1 FROM predictions c WHERE c.run_id = ? AND c.itemid = p.itemid "
        "AND c.loinc = p.loinc) ORDER BY p.itemid",
        [ABSTAIN, input_run],
    ).fetchall()
    if outside:
        shown = ", ".join(str(r[0]) for r in outside[:5])
        raise ValueError(
            f"{len(outside)} codes are not among the loaded candidates of {input_run!r} "
            f"(itemids {shown}{', ...' if len(outside) > 5 else ''}); "
            "load that run with at least the depth the model was shown"
        )


def load_run(
    con, predictions: pd.DataFrame, *, run_id: str, stage: str, input_run: str | None = None,
    source: str | None = None, confidence: pd.DataFrame | None = None, replace: bool = False,
    loaded_at: datetime | None = None,
) -> int:
    """Write one run's predictions (from `to_predictions`) and its confidences.

    confidence: itemid + confidence, at most one row per item; items the run
    does not hold are ignored and a missing value stays missing.
    input_run: for an adjudication table, the loaded run whose candidates
    the model chose from. Every chosen code must be one of that run's
    candidates for the item, otherwise nothing is written.
    A run that is already loaded is replaced only with `replace`, and never
    once it has review decisions or another run chose its codes from it:
    both rest on the old rows. Returns the number of prediction rows written.
    """
    _check_predictions(predictions)
    if confidence is not None and confidence["itemid"].duplicated().any():
        raise ValueError("confidence table repeats an itemid")
    exists = con.execute("SELECT count(*) FROM runs WHERE run_id = ?", [run_id]).fetchone()[0]
    if exists and not replace:
        raise ValueError(f"run {run_id!r} is already loaded (replace=True loads it again)")
    n_decided = con.execute(
        "SELECT count(*) FROM review_decisions WHERE run_id = ?", [run_id]
    ).fetchone()[0]
    if exists and n_decided:
        raise ValueError(
            f"run {run_id!r} has {n_decided} review decisions and cannot be replaced; "
            "load the new table under another run name"
        )
    chosen_from_it = [
        r[0] for r in con.execute(
            "SELECT run_id FROM runs WHERE input_run = ? ORDER BY run_id", [run_id]
        ).fetchall()
    ]
    if exists and chosen_from_it:
        raise ValueError(
            f"run {run_id!r} holds the candidates of {', '.join(chosen_from_it)} "
            "and cannot be replaced; load the new table under another run name"
        )

    con.register("_incoming_predictions", predictions)
    if confidence is not None:
        con.register("_incoming_confidence", confidence[["itemid", "confidence"]])
    con.execute("BEGIN")
    try:
        if input_run is not None:
            _check_chosen_among_candidates(con, input_run)
        for table in ("predictions", "confidence", "runs"):
            con.execute(f"DELETE FROM {table} WHERE run_id = ?", [run_id])
        con.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
            [run_id, stage, input_run, source, loaded_at or utc_now()],
        )
        con.execute(
            "INSERT INTO predictions SELECT itemid, ?, rank, loinc, "
            "CASE WHEN isnan(score) THEN NULL ELSE score END, ? FROM _incoming_predictions",
            [stage, run_id],
        )
        if confidence is not None:
            con.execute(
                "INSERT INTO confidence SELECT itemid, ?, "
                "CASE WHEN isnan(confidence) THEN NULL ELSE confidence END "
                "FROM _incoming_confidence WHERE itemid IN "
                "(SELECT itemid FROM _incoming_predictions)",
                [run_id],
            )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.unregister("_incoming_predictions")
        if confidence is not None:
            con.unregister("_incoming_confidence")
    return len(predictions)


def record_decision(
    con, *, itemid: int, run_id: str, reviewer: str, decision: str, loinc: str | None,
    reviewed_at: datetime, note: str | None = None,
) -> None:
    """Append one review decision. accept and override carry a code, skip never does."""
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}, got {decision!r}")
    if (decision == SKIP) != (loinc is None):
        raise ValueError("accept and override need a code; skip must not have one")
    if not reviewer.strip():
        raise ValueError("a decision needs a reviewer name")
    con.execute(
        "INSERT INTO review_decisions VALUES (?, ?, ?, ?, ?, ?, ?)",
        [int(itemid), run_id, reviewer.strip(), decision, loinc, reviewed_at, note or None],
    )
