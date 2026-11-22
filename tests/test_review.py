"""Offline tests for `lablink review` and `lablink load-predictions`.

Scripted input and a temporary database: no network and no LOINC file.
Every code, name and lab item below is made up.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import pandas as pd
import pytest
from click.testing import CliRunner

from lablink import cli, db, review

pytest.importorskip("duckdb")

ITEMIDS = [101, 102, 103, 104]
LABELS = ["Alphazyme", "Betalin", "Gammase", "Deltose"]
MARGINS = {101: 0.9, 102: 0.05, 103: 0.3}  # item 104 has no margin


def _items():
    return pd.DataFrame({
        "itemid": ITEMIDS, "label": LABELS, "fluid": ["Blood", "Urine", "Blood", None],
        "category": ["Chemistry", "Chemistry", "Hematology", "Chemistry"],
    })


def _candidates():
    # query_idx q holds codes Kq1..Kq4 at ranks 1..4
    rows = [(q, r, f"K{q}{r}", 1.0 - r / 10) for q in range(4) for r in (1, 2, 3, 4)]
    return pd.DataFrame(rows, columns=["query_idx", "rank", "loinc", "score"])


def _catalog():
    codes = [f"K{q}{r}" for q in range(4) for r in (1, 2, 3, 4)]
    return pd.DataFrame({
        "loinc": codes, "LONG_COMMON_NAME": [f"Made-up long name {c}" for c in codes],
        "COMPONENT": [f"Analyte {c}" for c in codes], "PROPERTY": "MCnc", "TIME_ASPCT": "Pt",
        "SYSTEM": "Ser", "SCALE_TYP": "Qn", "METHOD_TYP": None,
    })


def _adjudicated(codes):
    return pd.DataFrame(
        [(q, 1, code) for q, code in enumerate(codes)], columns=["query_idx", "rank", "loinc"]
    )


@pytest.fixture
def db_path(tmp_path):
    """A database with the reranked run `rr` (margins for three of four items)."""
    path = tmp_path / "lablink.duckdb"
    con = db.init_db(path)
    db.load_items(con, _items().assign(query_text=[x.lower() for x in LABELS]))
    confidence = pd.DataFrame({"itemid": list(MARGINS), "confidence": list(MARGINS.values())})
    db.load_run(con, db.to_predictions(_candidates(), ITEMIDS), run_id="rr", stage="rerank",
                confidence=confidence)
    con.close()
    return path


def _load_adjudicated(db_path, run_id, codes):
    con = db.init_db(db_path)
    db.load_run(con, db.to_predictions(_adjudicated(codes), ITEMIDS), run_id=run_id,
                stage="adjudicate", input_run="rr")
    con.close()


class Console:
    """Scripted reviewer: answers come from a list, everything printed is kept."""

    def __init__(self, *answers, start=datetime(2026, 3, 1, 9, 0, 0)):
        self.answers = list(answers)
        self.lines: list[str] = []
        self._tick = start  # a later session of the same test starts later

    def ask(self, prompt):
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    def say(self, text):
        self.lines.append(text)

    def clock(self):
        self._tick += timedelta(minutes=1)
        return self._tick

    @property
    def text(self):
        return "\n".join(self.lines)

    def run(self, db_path, threshold=None, limit=50, **kwargs):
        kwargs.setdefault("run_id", "rr")
        kwargs.setdefault("catalog", _catalog())
        return review.review_session(db_path, "ada", threshold, limit, ask=self.ask,
                                     say=self.say, clock=self.clock, **kwargs)


def _decisions(db_path, run_id="rr"):
    con = db.init_db(db_path)
    rows = con.execute(
        "SELECT itemid, reviewer, decision, loinc, reviewed_at, note FROM review_decisions "
        "WHERE run_id = ? ORDER BY reviewed_at", [run_id],
    ).fetchall()
    con.close()
    return rows


def _queue(db_path, run_id="rr", **kwargs):
    con = db.init_db(db_path)
    out = review.review_queue(con, run_id, **kwargs)
    con.close()
    return out


def test_queue_holds_items_below_the_threshold_and_those_without_confidence(db_path):
    # no confidence first, then lowest margin first; 0.3 is not below 0.3
    assert [q.itemid for q in _queue(db_path, threshold=0.3)] == [104, 102]
    assert [q.itemid for q in _queue(db_path, threshold=0.31)] == [104, 102, 103]
    # without a threshold nothing is accepted unread
    assert [q.itemid for q in _queue(db_path)] == [104, 102, 103, 101]
    assert _queue(db_path, threshold=0.0) == [review.QueueItem(104, "K31", None, False)]


def test_session_records_accept_override_and_skip(db_path):
    console = Console("a", "", "3", "method fits the label", "s", "two candidates fit equally")
    assert console.run(db_path, threshold=0.31) == 3
    assert _decisions(db_path) == [
        (104, "ada", "accept", "K31", datetime(2026, 3, 1, 9, 1), None),
        (102, "ada", "override", "K13", datetime(2026, 3, 1, 9, 2), "method fits the label"),
        (103, "ada", "skip", None, datetime(2026, 3, 1, 9, 3), "two candidates fit equally"),
    ]
    # the item row and the catalog's long name and axes are on screen
    assert "label:    Betalin" in console.text and "fluid:    Urine" in console.text
    assert "category: Chemistry" in console.text and "query:    betalin" in console.text
    assert "Made-up long name K13" in console.text
    assert "Analyte K13 | MCnc | Pt | Ser | Qn | -" in console.text
    assert "fluid:    -" in console.text  # item 104 has no fluid
    assert "3 decisions recorded" in console.lines[-1]
    assert "1 accepted, 1 changed to another candidate, 1 skipped (unmapped), 0 still queued" in (
        console.lines[-1])


def test_decided_items_are_not_shown_again_so_a_session_resumes(db_path):
    first = Console("2", "", "q")
    assert first.run(db_path) == 1  # item 104 decided, then stopped at item 102
    assert "itemid 102" in first.text

    second = Console("s", "", "a", "", start=datetime(2026, 3, 2))
    assert second.run(db_path) == 2
    assert "itemid 104" not in second.text
    assert [(i, d) for i, _, d, *_ in _decisions(db_path)] == [
        (104, "override"), (102, "skip"), (103, "accept")]

    # the skipped item stays out of the queue until it is asked for again
    third = Console()
    assert third.run(db_path) == 0
    assert "1 items queued" in third.text and "itemid 101" in third.text
    assert "itemid 102" not in third.text
    again = Console("1", "read the label again", start=datetime(2026, 3, 3))
    assert again.run(db_path, revisit_skipped=True) == 1
    assert "itemid 102" in again.lines[1]

    con = db.init_db(db_path)
    counts = review.summary(con, "rr")
    con.close()
    # the later decision on item 102 is the one in force
    assert counts == {"n_items": 4, "n_accept": 2, "n_override": 1, "n_skip": 0, "n_queued": 1}


def test_session_stops_on_q_end_of_input_and_limit(db_path):
    stopped = Console("q")
    assert stopped.run(db_path) == 0 and review.NO_KEYBOARD not in stopped.lines
    ended = Console()  # no input at all, as under a plain `conda run`
    assert ended.run(db_path) == 0 and review.NO_KEYBOARD in ended.lines
    assert Console("a").run(db_path) == 0  # stopped at the note prompt: not recorded
    assert _decisions(db_path) == []

    limited = Console("a", "", "a", "", "a", "")
    assert limited.run(db_path, limit=2) == 2
    assert "4 items queued (threshold none), showing 2" in limited.lines[0]
    assert len(_decisions(db_path)) == 2


def test_only_shown_candidates_can_be_chosen(db_path):
    console = Console("3", "x", "0", "m", "3", "")
    assert console.run(db_path, threshold=0.0, top=2) == 1
    # with top 2 the third candidate is hidden until m is pressed
    assert console.text.count("not understood") == 3
    assert "... 2 more (m shows them)" in console.text
    assert _decisions(db_path)[0][2:4] == ("override", "K33")

    # a number that names the proposed code is an accept, and 9 is no candidate at all
    console = Console("9", "1", "")
    assert console.run(db_path, limit=1) == 1
    assert _decisions(db_path)[-1][2:4] == ("accept", "K11")


def test_adjudication_run_is_reviewed_against_its_input_candidates(db_path):
    # item 101: the model's choice is candidate 4, item 102: abstained
    _load_adjudicated(db_path, "adj", ["K04", "ABSTAIN", "K21", "K31"])
    console = Console("a", "", "a", "2", "specimen matches", "s", "")
    assert console.run(db_path, run_id="adj", top=2, limit=3) == 3
    # the chosen code is shown and marked although it is below the first two
    assert "proposed: K04 (candidate 4, marked *)" in console.text
    assert "*  4) K04" in console.text and "  3) K03" not in console.text
    assert "proposed: none, the stage abstained" in console.text
    assert "nothing to accept" in console.text
    assert [(i, d, c, n) for i, _, d, c, _, n in _decisions(db_path, "adj")] == [
        (101, "accept", "K04", None), (102, "override", "K12", "specimen matches"),
        (103, "skip", None, None),
    ]
    # decisions belong to the run they were made on
    assert _decisions(db_path, "rr") == []


def test_items_where_the_runs_disagree_are_reviewed_first(db_path):
    _load_adjudicated(db_path, "adj", ["K01", "ABSTAIN", "K22", "K31"])
    _load_adjudicated(db_path, "adj2", ["K01", "ABSTAIN", "K22", "K32"])
    # all three agree on item 101 only; an abstention agrees with nothing
    queue = _queue(db_path, "adj", agree_with=["adj2", "rr"])
    assert [(q.itemid, q.all_agree) for q in queue] == [
        (102, False), (103, False), (104, False), (101, True)]
    assert queue[0].proposed is None
    # an adjudication run has no confidence: a threshold leaves every item queued
    assert len(_queue(db_path, "adj", threshold=0.0)) == 4
    assert [q.itemid for q in _queue(db_path, "adj", agree_with=["adj2"])] == [102, 104, 101, 103]


def test_run_and_reviewer_are_checked(db_path):
    with pytest.raises(ValueError, match="reviewer name"):
        review.review_session(db_path, "  ", None, run_id="rr")
    with pytest.raises(ValueError, match="run 'nope' is not loaded; loaded runs: rr"):
        Console().run(db_path, run_id="nope")
    with pytest.raises(ValueError, match="run 'nope' is not loaded"):
        Console().run(db_path, agree_with=["nope"])
    # the only loaded run is the default; with two, one has to be named
    assert Console().run(db_path, run_id=None) == 0
    _load_adjudicated(db_path, "adj", ["K01", "K11", "K21", "K31"])
    with pytest.raises(ValueError, match="no run named; loaded runs: adj, rr"):
        Console().run(db_path, run_id=None)


def test_codes_missing_from_the_catalog_are_said_to_be_missing(db_path):
    console = Console("q")
    console.run(db_path, catalog=_catalog().iloc[1:], limit=1, threshold=0.95, top=1)
    assert "itemid 104" in console.text and review.NOT_IN_CATALOG not in console.text
    console = Console("q")
    console.run(db_path, catalog=_catalog()[~_catalog()["loinc"].eq("K31")], limit=1, top=1)
    assert f"K31        {review.NOT_IN_CATALOG}" in console.text


# --- the two commands, end to end on files -------------------------------------------------


@pytest.fixture
def project(tmp_path):
    """data/, results/ and a split file as the commands expect them, all made up."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    results = tmp_path / "results"
    results.mkdir()
    _items().to_csv(raw / "d_labitems.csv.gz", index=False)
    _candidates().to_parquet(results / "candidates_rerank_made_up.parquet", index=False)
    (results / "metrics_rerank_made_up.json").write_text(json.dumps({"stage": "rerank"}))
    pd.DataFrame({
        "query_idx": [0, 1, 2], "itemid": list(MARGINS), "top1": ["K01", "K11", "K21"],
        "margin": list(MARGINS.values()), "gold": ["K01", "K12", "K21"],
        "correct": [True, False, True],
    }).to_csv(results / "confidence_rerank_made_up.tsv", sep="\t", index=False)
    _adjudicated(["K03", "ABSTAIN", "K21", "K31"]).assign(outcome="chosen").to_parquet(
        results / "candidates_adjudicate_made_up.parquet", index=False)
    _catalog().to_parquet(tmp_path / "catalog.parquet", index=False)
    (tmp_path / "split.json").write_text(json.dumps({"dev": [101, 102, 104], "test": [103]}))
    return tmp_path


def _invoke(project, *args, **kwargs):
    return CliRunner().invoke(cli.main, [*args, "--db", str(project / "lablink.duckdb")], **kwargs)


def _load(project, table, *args):
    return _invoke(project, "load-predictions", str(project / "results" / table),
                   "--data-dir", str(project / "data"), *args)


def test_load_predictions_then_review_from_the_command_line(project):
    result = _load(project, "candidates_rerank_made_up.parquet", "--confidence",
                   str(project / "results" / "confidence_rerank_made_up.tsv"))
    assert result.exit_code == 0, result.output
    assert ("run rerank_made_up (stage rerank): 16 predictions for 4 items, "
            "3 with a confidence") in result.output
    result = _load(project, "candidates_adjudicate_made_up.parquet",
                   "--input-run", "rerank_made_up")
    assert result.exit_code == 0, result.output
    assert "run adjudicate_made_up (stage adjudicate): 4 predictions" in result.output

    review_args = ["review", "--catalog", str(project / "catalog.parquet")]
    result = _invoke(project, *review_args, "--run", "rerank_made_up", "--reviewer", "ada",
                     "--threshold", "0.2", input="a\n\n2\nsecond fits\n")
    assert result.exit_code == 0, result.output
    assert "2 items queued (threshold 0.2), showing 2" in result.output
    assert "label:    Deltose" in result.output and "Made-up long name K12" in result.output
    assert "2 decisions recorded" in result.output

    result = _invoke(project, "review", "--run", "rerank_made_up", "--threshold", "0.2",
                     "--summary")
    assert json.loads(result.output) == {
        "run": "rerank_made_up", "threshold": 0.2, "n_items": 4, "n_accept": 1,
        "n_override": 1, "n_skip": 0, "n_queued": 0,
    }
    con = db.init_db(project / "lablink.duckdb")
    rows = con.execute(
        "SELECT itemid, run_id, reviewer, decision, loinc, note FROM review_decisions "
        "ORDER BY reviewed_at"
    ).fetchall()
    stored = con.execute("SELECT label, query_text FROM lab_items WHERE itemid = 101").fetchone()
    con.close()
    assert rows == [(104, "rerank_made_up", "ada", "accept", "K31", None),
                    (102, "rerank_made_up", "ada", "override", "K12", "second fits")]
    assert stored == ("Alphazyme", "alphazyme | blood serum plasma | chemistry")
    # the reloaded run is refused once it has decisions
    result = _load(project, "candidates_rerank_made_up.parquet", "--replace")
    assert result.exit_code != 0 and "has 2 review decisions" in result.output


def test_load_predictions_can_keep_one_part_of_the_split(project):
    result = _load(project, "candidates_rerank_made_up.parquet", "--top", "2", "--run", "dev_only",
                   "--split", str(project / "split.json"), "--part", "dev")
    assert result.exit_code == 0, result.output
    assert "run dev_only (stage rerank): 6 predictions for 3 items" in result.output
    con = db.init_db(project / "lablink.duckdb")
    assert con.execute("SELECT itemid FROM lab_items ORDER BY itemid").fetchall() == [
        (101,), (102,), (104,)]  # the test item never enters the database
    con.close()
    result = _load(project, "candidates_rerank_made_up.parquet", "--split",
                   str(project / "split.json"))
    assert result.exit_code != 0 and "--split and --part go together" in result.output


def test_commands_explain_what_is_missing(project):
    result = _invoke(project, "review", "--reviewer", "ada")
    assert result.exit_code != 0 and "load a run first" in result.output
    result = _load(project, "candidates_adjudicate_made_up.parquet", "--input-run", "nowhere")
    assert result.exit_code != 0 and "input run 'nowhere' is not loaded" in result.output
    assert _load(project, "candidates_rerank_made_up.parquet").exit_code == 0
    result = _load(project, "candidates_rerank_made_up.parquet")
    assert result.exit_code != 0 and "already loaded" in result.output
    result = _invoke(project, "review")
    assert result.exit_code != 0 and "--reviewer is needed" in result.output
    result = _invoke(project, "review", "--reviewer", "ada", "--catalog", str(project / "none"))
    assert result.exit_code != 0 and "catalog not found" in result.output
    result = _invoke(project, "review", "--reviewer", "ada", "--run", "other",
                     "--catalog", str(project / "catalog.parquet"))
    assert result.exit_code != 0 and "run 'other' is not loaded" in result.output
