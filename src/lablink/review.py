"""Stage 7: human-in-the-loop review of one run's predictions.

Shared. `lablink review` walks the items of a run loaded into the database
(db.py) and records what a person decides for each: accept the proposed
code, choose another of the item's candidates, or skip. What the step has
to do is set in CHECKPOINTS.md; this module follows it:

- Queue: every item whose confidence is below the threshold, plus every
  item without a confidence. An adjudication run has none, so each of its
  items is read by a person. Without a threshold every item is queued.
- Order: items where the named runs disagree (`agree_with`) come before
  those where all agree, then lowest confidence first, then itemid.
- Sources shown: the d_labitems row and, per candidate, the LOINC long name
  and axes from the local catalog. The curated mapping is never shown.
- A reviewer can only pick one of the item's candidates. For an
  adjudication run those are the candidates of its input run.
- skip leaves the item unmapped. It is recorded and counted, and the item
  is not shown again unless `revisit_skipped` is set.
- Each decision is written as it is made, and decided items are left out
  of the queue, so a session can be stopped and resumed.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from lablink import db
from lablink.adjudicate import ABSTAIN

# LOINC's six axes in the catalog's column names, shown under each long name
AXES = ("COMPONENT", "PROPERTY", "TIME_ASPCT", "SYSTEM", "SCALE_TYP", "METHOD_TYP")
NAME_COLUMN = "LONG_COMMON_NAME"
NOT_IN_CATALOG = "(not in the local catalog)"
KEYS = "a accept proposed | number: choose that candidate | m more | s skip (unmapped) | q quit"
NO_KEYBOARD = (
    "input ended, so the session stopped. `conda run` does not pass the keyboard on: run "
    "`conda activate lablink` first, or use `conda run --no-capture-output -n lablink ...`"
)


@dataclass(frozen=True)
class QueueItem:
    itemid: int
    proposed: str | None  # None when the stage abstained
    confidence: float | None
    all_agree: bool


@dataclass(frozen=True)
class Candidate:
    rank: int
    loinc: str


def loaded_runs(con) -> list[str]:
    return [r[0] for r in con.execute("SELECT run_id FROM runs ORDER BY run_id").fetchall()]


def resolve_run(con, run_id: str | None) -> str:
    """The run to review: the named one, or the only one loaded."""
    runs = loaded_runs(con)
    if run_id is None and len(runs) == 1:
        return runs[0]
    if run_id not in runs:
        asked = "no run named;" if run_id is None else f"run {run_id!r} is not loaded;"
        raise ValueError(f"{asked} loaded runs: {', '.join(runs) or 'none'}")
    return run_id


def review_queue(
    con, run_id: str, threshold: float | None = None, agree_with: Sequence[str] = (),
    revisit_skipped: bool = False,
) -> list[QueueItem]:
    """Items of `run_id` still waiting for a decision, in review order."""
    params: dict = {"run": run_id}
    joins, agree = [], ["p.loinc <> $abstain"]  # an abstention agrees with nothing
    if agree_with:
        params["abstain"] = ABSTAIN
    for i, other in enumerate(agree_with):
        joins.append(
            f"LEFT JOIN predictions a{i} ON a{i}.run_id = $agree{i} AND a{i}.rank = 1 "
            f"AND a{i}.itemid = p.itemid"
        )
        agree.append(f"coalesce(a{i}.loinc = p.loinc, FALSE)")
        params[f"agree{i}"] = other
    waiting = "d.decision IS NULL"
    if revisit_skipped:
        waiting = f"({waiting} OR d.decision = '{db.SKIP}')"
    below = ""
    if threshold is not None:
        below = "AND (c.confidence IS NULL OR c.confidence < $threshold)"
        params["threshold"] = float(threshold)
    rows = con.execute(
        f"""
        SELECT p.itemid, p.loinc, c.confidence,
               {' AND '.join(agree) if agree_with else 'FALSE'} AS all_agree
        FROM predictions p
        LEFT JOIN confidence c ON c.run_id = p.run_id AND c.itemid = p.itemid
        LEFT JOIN (
            SELECT itemid, arg_max(decision, reviewed_at) AS decision
            FROM review_decisions WHERE run_id = $run GROUP BY itemid
        ) d ON d.itemid = p.itemid
        {' '.join(joins)}
        WHERE p.run_id = $run AND p.rank = 1 AND {waiting} {below}
        ORDER BY all_agree, c.confidence NULLS FIRST, p.itemid
        """,
        params,
    ).fetchall()
    return [
        QueueItem(int(i), None if code == ABSTAIN else code, conf, bool(agrees))
        for i, code, conf, agrees in rows
    ]


def candidates_for(con, run_id: str, itemid: int) -> list[Candidate]:
    """The candidates a reviewer may pick from: the input run's when there is one."""
    source = con.execute(
        "SELECT coalesce(input_run, run_id) FROM runs WHERE run_id = ?", [run_id]
    ).fetchone()[0]
    rows = con.execute(
        "SELECT rank, loinc FROM predictions WHERE run_id = ? AND itemid = ? "
        "AND loinc <> ? ORDER BY rank",
        [source, itemid, ABSTAIN],
    ).fetchall()
    return [Candidate(int(rank), code) for rank, code in rows]


def summary(con, run_id: str, threshold: float | None = None) -> dict[str, int]:
    """Counts for one run: items, decisions in force by kind, items still queued."""
    n_items = con.execute(
        "SELECT count(*) FROM predictions WHERE run_id = ? AND rank = 1", [run_id]
    ).fetchone()[0]
    in_force = dict(con.execute(
        "SELECT decision, count(*) FROM (SELECT arg_max(decision, reviewed_at) AS decision "
        "FROM review_decisions WHERE run_id = ? GROUP BY itemid) GROUP BY decision",
        [run_id],
    ).fetchall())
    return {
        "n_items": int(n_items),
        **{f"n_{kind}": int(in_force.get(kind, 0)) for kind in db.DECISIONS},
        "n_queued": len(review_queue(con, run_id, threshold)),
    }


def describer(catalog: pd.DataFrame | None) -> Callable[[str], tuple[str, str]]:
    """code -> (long name, axes joined by ' | ') from the catalog; '-' for an empty axis."""
    if catalog is None:
        return lambda code: (NOT_IN_CATALOG, "")
    table = catalog.set_index("loinc")
    axes = [a for a in AXES if a in table.columns]

    def text(value) -> str:
        return "-" if pd.isna(value) or not str(value).strip() else str(value)

    def describe(code: str) -> tuple[str, str]:
        if code not in table.index:
            return NOT_IN_CATALOG, ""
        row = table.loc[code]
        name = text(row[NAME_COLUMN]) if NAME_COLUMN in table.columns else "-"
        return name, " | ".join(text(row[a]) for a in axes)

    return describe


def format_item(
    item: tuple, entry: QueueItem, candidates: list[Candidate], shown: int,
    describe: Callable[[str], tuple[str, str]], position: str,
) -> str:
    """The screen for one item: the d_labitems row, then the candidates with names and axes."""
    label, fluid, category, query = item
    confidence = "none" if entry.confidence is None else f"{entry.confidence:.4f}"
    lines = [
        "",
        f"[{position}] itemid {entry.itemid}   confidence {confidence}",
        f"  label:    {label}",
        f"  fluid:    {'-' if fluid is None else fluid}",
        f"  category: {'-' if category is None else category}",
        f"  query:    {'-' if query is None else query}",
    ]
    proposed_rank = next((c.rank for c in candidates if c.loinc == entry.proposed), None)
    if entry.proposed is None:
        lines.append("  proposed: none, the stage abstained")
    else:
        lines.append(f"  proposed: {entry.proposed} (candidate {proposed_rank}, marked *)")
    for c in candidates:
        if c.rank > shown and c.loinc != entry.proposed:
            continue
        name, axes = describe(c.loinc)
        mark = "*" if c.loinc == entry.proposed else " "
        lines.append(f"  {mark}{c.rank:>3}) {c.loinc:<10} {name}")
        if axes:
            lines.append(f"{'':<19}{axes}")
    hidden = sum(1 for c in candidates if c.rank > shown and c.loinc != entry.proposed)
    if hidden:
        lines.append(f"{'':<8}... {hidden} more (m shows them)")
    return "\n".join(lines)


def ask_decision(
    item: tuple, entry: QueueItem, candidates: list[Candidate], *, top: int, position: str,
    describe: Callable[[str], tuple[str, str]], read: Callable[[str], str | None],
    say: Callable[[str], None],
) -> tuple[str, str | None, str | None] | None:
    """Show one item until the reviewer decides: (decision, code, note), or None to stop.

    `read` returns one stripped line, or None when no more input will come.
    """
    shown = top
    by_rank = {c.rank: c.loinc for c in candidates}
    say(format_item(item, entry, candidates, shown, describe, position))
    while True:
        answer = read(f"{KEYS}\n> ")
        if answer is None or answer.lower() == "q":
            return None
        answer = answer.lower()
        if answer == "m":
            shown += top
            say(format_item(item, entry, candidates, shown, describe, position))
            continue
        if answer == "a" and entry.proposed is None:
            say("nothing to accept: the stage abstained. Choose a candidate or skip.")
            continue
        if answer == "a":
            choice = (db.ACCEPT, entry.proposed)
        elif answer == "s":
            choice = (db.SKIP, None)
        elif answer.isdigit() and by_rank.get(int(answer)) is not None and (
            int(answer) <= shown or by_rank[int(answer)] == entry.proposed
        ):
            code = by_rank[int(answer)]
            choice = (db.ACCEPT if code == entry.proposed else db.OVERRIDE, code)
        else:
            say(f"not understood: {answer!r}")
            continue
        note = read("note (Enter for none)> ")
        if note is None:
            return None  # stopped before confirming: nothing is recorded for this item
        return (*choice, note or None)


def review_session(
    db_path: Path, reviewer: str, threshold: float | None, limit: int = 50, *,
    run_id: str | None = None, catalog: pd.DataFrame | None = None, top: int = 10,
    agree_with: Sequence[str] = (), revisit_skipped: bool = False,
    ask: Callable[[str], str] = input, say: Callable[[str], None] = print,
    clock: Callable[[], datetime] = db.utc_now,
) -> int:
    """Interactive loop over the review queue of one run; returns decisions recorded.

    threshold: items with a confidence below it are queued, together with
    every item that has no confidence; None queues every item. The value is
    the caller's to give, there is no default (GitHub issue #3 picks it).
    limit: most items shown in this session. ask / say / clock are the
    console and the time source, replaceable for scripted tests.
    """
    if not reviewer.strip():
        raise ValueError("a reviewer name is needed; it is stored with every decision")
    input_ended = False

    def read(prompt: str) -> str | None:
        nonlocal input_ended
        try:
            return ask(prompt).strip()
        except KeyboardInterrupt:
            return None
        except EOFError:
            input_ended = True
            return None

    con = db.init_db(db_path)
    try:
        run_id = resolve_run(con, run_id)
        for other in agree_with:
            resolve_run(con, other)
        queue = review_queue(con, run_id, threshold, agree_with, revisit_skipped)
        describe = describer(catalog)
        todo = queue[:limit]
        say(
            f"run {run_id}, reviewer {reviewer.strip()}: {len(queue)} items queued "
            f"(threshold {'none' if threshold is None else threshold}), "
            f"showing {len(todo)}"
        )
        recorded = 0
        for n, entry in enumerate(todo, start=1):
            item = con.execute(
                "SELECT label, fluid, category, query_text FROM lab_items WHERE itemid = ?",
                [entry.itemid],
            ).fetchone() or (f"(itemid {entry.itemid} is not in lab_items)", None, None, None)
            outcome = ask_decision(
                item, entry, candidates_for(con, run_id, entry.itemid), top=top,
                position=f"{n}/{len(todo)}", describe=describe, read=read, say=say,
            )
            if outcome is None:
                break
            decision, code, note = outcome
            db.record_decision(
                con, itemid=entry.itemid, run_id=run_id, reviewer=reviewer, decision=decision,
                loinc=code, reviewed_at=clock(), note=note,
            )
            recorded += 1
        if input_ended:
            say(NO_KEYBOARD)
        counts = summary(con, run_id, threshold)
        say(
            f"\n{recorded} decisions recorded. run {run_id}: {counts['n_items']} items, "
            f"{counts['n_accept']} accepted, {counts['n_override']} changed to another "
            f"candidate, {counts['n_skip']} skipped (unmapped), {counts['n_queued']} still queued"
        )
        return recorded
    finally:
        con.close()
