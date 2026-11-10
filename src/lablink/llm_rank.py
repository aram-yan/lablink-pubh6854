"""LLM ranking of retrieved candidates, in one or more shrinking rounds.

Owner: Aram. Experimental (branch claude/llm-cascade). A cross-encoder scores
each (item, candidate) pair on its own, so running it again on fewer
candidates cannot change the order. An LLM reads the whole list at once, so
a cascade can matter: round 1 ranks the top 50 and keeps 10, round 2 ranks
those 10.

Same invariant as `adjudicate`: the model answers with positions in the
list it was shown, so it can only reorder retrieved candidates. Numbers
outside the list are dropped and counted. The output is a full candidate
table (CANDIDATE_COLUMNS), so recall@k scores it like any other stage.
"""
from __future__ import annotations

import re

import pandas as pd

from lablink import adjudicate as adj
from lablink.retrieve import CANDIDATE_COLUMNS

DEFAULT_SHOWS = (50, 10)
LLM_RANK_COLUMNS = CANDIDATE_COLUMNS + ["input_rank", "llm_ranked"]
LOG_COLUMNS = ["round", "query_idx", "shown", "outcome", "n_ranked", "n_invalid", "raw_response"]

PROMPT = """\
Lab test: {name}
Candidates:
{candidates}
Rank the candidates by how well they match the lab test, best first. \
Answer with {ask} only, comma-separated, no explanation."""

_NUMBER = re.compile(r"\d+")


def build_prompt(
    label: str, fluid: str | None, category: str | None, names: list[str], keep: int
) -> str:
    """The whole request: the item, the numbered candidate names, and what to return."""
    extra = ", ".join(x for x in (adj._field(fluid), adj._field(category)) if x)
    name = adj._field(label) + (f" ({extra})" if extra else "")
    listing = "\n".join(f"{i}. {text}" for i, text in enumerate(names, start=1))
    ask = "their numbers" if keep >= len(names) else f"the numbers of the best {keep}"
    return PROMPT.format(name=name, candidates=listing, ask=ask)


def parse_ranking(text: str, n_shown: int) -> tuple[list[int], int]:
    """(valid positions in the model's order without repeats, count of invalid numbers).

    Only the last line that holds a number is read: when the model explains
    itself first, the numbers in the explanation are not the ranking.
    """
    lines = [line for line in (text or "").splitlines() if _NUMBER.search(line)]
    order: list[int] = []
    invalid = 0
    for token in _NUMBER.findall(lines[-1] if lines else ""):
        position = int(token)
        if not 1 <= position <= n_shown:
            invalid += 1
        elif position not in order:
            order.append(position)
    return order, invalid


def rank_round(
    candidates: pd.DataFrame,
    items: pd.DataFrame,
    catalog: pd.DataFrame,
    show: int,
    keep: int | None = None,
    round_no: int = 1,
    **ask_options,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One round: the model ranks each query's top `show` candidates.

    Returns (candidate table, per-query log). In the table the candidates the
    model named come first in its order, then every other candidate in input
    order, so nothing is dropped and a failed call leaves the input order.
    `keep` is how many the model is asked to return (default: all shown).
    `ask_options` go to `adjudicate.ask_all` (model_name, effort, client,
    workers, progress, usage).
    """
    missing = set(CANDIDATE_COLUMNS) - set(candidates.columns)
    if missing:
        raise ValueError(f"candidates lack columns {sorted(missing)}")
    names = catalog.set_index("loinc")["LONG_COMMON_NAME"]
    unknown = candidates.loc[~candidates["loinc"].isin(names.index), "loinc"].unique()
    if len(unknown):
        raise ValueError(f"{len(unknown)} candidate codes are not in the catalog: {unknown[:5]}")
    if len(candidates) and candidates["query_idx"].max() >= len(items):
        raise ValueError("candidates refer to a query_idx beyond the items table")
    keep = show if keep is None else keep

    ordered = candidates.sort_values(["query_idx", "rank"])
    groups = [(int(q), g["loinc"].tolist()) for q, g in ordered.groupby("query_idx", sort=True)]
    prompts = []
    for q, codes in groups:
        row = items.iloc[q]
        shown = codes[:show]
        prompts.append(build_prompt(
            row["label"], row.get("fluid"), row.get("category"), names.loc[shown].tolist(), keep
        ))
    answers = adj.ask_all(
        prompts, system="", desc=f"llm-rank round {round_no}", **ask_options
    )

    rows, log = [], []
    for (q, codes), (text, stop_reason, error) in zip(groups, answers, strict=True):
        n_shown = min(show, len(codes))
        order, invalid = ([], 0)
        if stop_reason in ("error", "refusal"):
            outcome = stop_reason
        else:
            order, invalid = parse_ranking(text, n_shown)
            outcome = "truncated" if stop_reason == "max_tokens" else "ranked"
            if not order:
                outcome = "unparsed"
        picked = [codes[p - 1] for p in order]
        rest = [c for c in codes if c not in set(picked)]
        input_rank = {c: r for r, c in enumerate(codes, start=1)}
        for rank, code in enumerate(picked + rest, start=1):
            rows.append((q, rank, code, 1.0 / rank, input_rank[code], rank <= len(picked)))
        log.append((round_no, q, n_shown, outcome, len(order), invalid, error or text))
    return (
        pd.DataFrame(rows, columns=LLM_RANK_COLUMNS),
        pd.DataFrame(log, columns=LOG_COLUMNS),
    )


def cascade(
    candidates: pd.DataFrame,
    items: pd.DataFrame,
    catalog: pd.DataFrame,
    shows: tuple[int, ...] = DEFAULT_SHOWS,
    **ask_options,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank the top shows[0], then the top shows[1] of that result, and so on.

    Each round asks for as many candidates as the next round will show; the
    last round ranks everything it is shown. `input_rank` in the result is
    the rank in the table given to `cascade`, whatever the number of rounds.
    """
    if not shows or any(n < 1 for n in shows):
        raise ValueError("shows needs at least one positive list size")
    if any(b > a for a, b in zip(shows, shows[1:], strict=False)):
        raise ValueError("each round must show no more candidates than the one before")
    first_rank = candidates.set_index(["query_idx", "loinc"])["rank"]
    current, logs = candidates, []
    for i, show in enumerate(shows):
        keep = shows[i + 1] if i + 1 < len(shows) else show
        current, log = rank_round(
            current, items, catalog, show=show, keep=keep, round_no=i + 1, **ask_options
        )
        logs.append(log)
    keys = pd.MultiIndex.from_frame(current[["query_idx", "loinc"]])
    current["input_rank"] = first_rank.reindex(keys).to_numpy()
    return current, pd.concat(logs, ignore_index=True)
