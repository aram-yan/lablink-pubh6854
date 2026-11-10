"""Offline tests for the LLM ranking rounds; the fake client never touches the network."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from click.testing import CliRunner
from test_adjudicate import FakeClient, _candidates, _catalog, _items, _write_inputs

from lablink import adjudicate as adj
from lablink import llm_rank
from lablink.cli import main
from lablink.retrieve import CANDIDATE_COLUMNS


def _invoke_cli(args):
    return CliRunner().invoke(main, args)


def test_build_prompt_is_short_and_asks_for_the_best_keep():
    prompt = llm_rank.build_prompt("Glucose", "Urine", "Chemistry", ["name a", "name b"], keep=2)
    assert prompt.splitlines() == [
        "Lab test: Glucose (Urine, Chemistry)",
        "Candidates:",
        "1. name a",
        "2. name b",
        "Rank the candidates by how well they match the lab test, best first. "
        "Answer with their numbers only, comma-separated, no explanation.",
    ]
    fewer = llm_rank.build_prompt("Glucose", None, float("nan"), ["a", "b", "c"], keep=2)
    assert fewer.startswith("Lab test: Glucose\n")
    assert "the numbers of the best 2 only" in fewer


def test_parse_ranking_keeps_order_drops_repeats_and_counts_out_of_range():
    assert llm_rank.parse_ranking("3, 1, 3, 9, 0, 2", 3) == ([3, 1, 2], 2)
    explained = "Candidate 2 is closest, then 1.\n\nFinal order: 2, 1, 3\n\n**2, 3, 1**\n"
    assert llm_rank.parse_ranking(explained, 3) == ([2, 3, 1], 0)  # the last line is the answer
    assert llm_rank.parse_ranking("no idea", 3) == ([], 0)
    assert llm_rank.parse_ranking(None, 3) == ([], 0)


def test_rank_round_reorders_only_what_was_shown_and_keeps_everything():
    # every item: the model says "2, 1" about the two candidates it is shown
    client = FakeClient(lambda prompt: "2, 1")
    ranked, log = llm_rank.rank_round(
        _candidates(), _items(), _catalog(), show=2, client=client, workers=1
    )
    assert list(ranked.columns) == llm_rank.LLM_RANK_COLUMNS
    first = ranked[ranked["query_idx"] == 0]
    assert first["loinc"].tolist() == ["3-3", "1-1", "4-4"]  # third was not shown: stays last
    assert first["input_rank"].tolist() == [2, 1, 3]
    assert first["llm_ranked"].tolist() == [True, True, False]
    assert len(ranked) == len(_candidates())
    assert log["outcome"].tolist() == ["ranked"] * 3 and log["shown"].tolist() == [2, 2, 2]
    assert "system" not in client.calls[0]  # the short prompt is the whole request
    assert "3." not in client.calls[0]["messages"][0]["content"]


def test_rank_round_can_never_introduce_a_code_and_survives_bad_answers():
    answers = iter(["7, 2", "nothing useful", ConnectionError("boom")])
    client = FakeClient(lambda prompt: next(answers))
    ranked, log = llm_rank.rank_round(
        _candidates(), _items(), _catalog(), show=3, client=client, workers=1
    )
    original = _candidates().sort_values(["query_idx", "rank"])
    for q in (0, 1, 2):
        before = original.loc[original["query_idx"] == q, "loinc"].tolist()
        after = ranked.loc[ranked["query_idx"] == q, "loinc"].tolist()
        assert sorted(after) == sorted(before)
    assert ranked.loc[ranked["query_idx"] == 0, "loinc"].tolist() == ["3-3", "1-1", "4-4"]
    assert ranked.loc[ranked["query_idx"] == 1, "loinc"].tolist() == ["3-3", "2-2", "1-1"]
    assert log["outcome"].tolist() == ["ranked", "unparsed", "error"]
    assert log["n_invalid"].tolist() == [1, 0, 0]


def test_cascade_feeds_each_round_the_previous_order():
    def answer(prompt):
        n_shown = sum(line[:1].isdigit() for line in prompt.splitlines())
        return "3, 2, 1" if n_shown == 3 else "2, 1"

    client = FakeClient(answer)
    ranked, log = llm_rank.cascade(
        _candidates(), _items(), _catalog(), shows=(3, 2), client=client, workers=1
    )
    # item 0 input: 1-1, 3-3, 4-4 -> round 1: 4-4, 3-3, 1-1 -> round 2 swaps the top two
    first = ranked[ranked["query_idx"] == 0]
    assert first["loinc"].tolist() == ["3-3", "4-4", "1-1"]
    assert first["input_rank"].tolist() == [2, 3, 1]  # ranks in the table given to cascade
    assert log["round"].tolist() == [1, 1, 1, 2, 2, 2]
    assert "the best 2 only" in client.calls[0]["messages"][0]["content"]
    assert len(client.calls) == 6


def test_a_stopped_run_resumes_from_saved_answers_without_asking_again(tmp_path):
    class Rejected(Exception):
        status_code = 400

    answers = iter(["2, 1", "2, 1", Rejected("credit balance is too low")])
    first = FakeClient(lambda prompt: next(answers))
    path = tmp_path / "cache.jsonl"
    with pytest.raises(adj.AdjudicationError, match="credit balance"):
        llm_rank.rank_round(
            _candidates(), _items(), _catalog(), show=2, client=first, workers=1,
            cache=adj.AnswerCache(path),
        )
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2  # the two paid answers

    second = FakeClient(lambda prompt: "1, 2")
    cache = adj.AnswerCache(path)
    ranked, _ = llm_rank.rank_round(
        _candidates(), _items(), _catalog(), show=2, client=second, workers=1, cache=cache
    )
    assert len(second.calls) == 1 and cache.hits == 2  # only the third item is asked
    assert ranked.loc[ranked["query_idx"] == 0, "loinc"].tolist()[:2] == ["3-3", "1-1"]
    assert ranked.loc[ranked["query_idx"] == 2, "loinc"].tolist()[:2] == ["4-4", "3-3"]

    # a different model is a different question: nothing is reused
    third = FakeClient(lambda prompt: "1, 2")
    llm_rank.rank_round(
        _candidates(), _items(), _catalog(), show=2, client=third, workers=1,
        cache=adj.AnswerCache(path), model_name="another-model",
    )
    assert len(third.calls) == 3


def test_cascade_rejects_bad_round_sizes():
    for shows in ((), (0,), (5, 10)):
        with pytest.raises(ValueError):
            llm_rank.cascade(_candidates(), _items(), _catalog(), shows=shows)


def test_llm_rank_command_writes_candidates_metrics_and_log(tmp_path, monkeypatch):
    data_dir, cat_path, results = _write_inputs(tmp_path)
    _candidates().to_parquet(results / "candidates_hybrid.parquet", index=False)
    client = FakeClient(lambda prompt: "2, 1")
    monkeypatch.setattr(adj, "make_client", lambda: client)
    result = _invoke_cli([
        "llm-rank", "--data-dir", str(data_dir), "--catalog", str(cat_path),
        "--out-dir", str(results), "--shows", "3,2", "--workers", "1",
    ])
    assert result.exit_code == 0, result.output
    ranked = pd.read_parquet(results / "candidates_llm_rank.parquet")
    assert set(CANDIDATE_COLUMNS) <= set(ranked.columns) and len(ranked) == 9
    metrics = json.loads((results / "metrics_llm_rank.json").read_text())
    assert metrics["stage"] == "llm_rank" and metrics["shows"] == [3, 2]
    # gold: item 0 -> 1-1, item 1 -> 2-2. Input has 1 of 2 at rank 1; "2, 1" twice restores it.
    assert metrics["input_recall_at_1"] == pytest.approx(0.5)
    assert metrics["recall_at_1"] == pytest.approx(0.5)
    assert metrics["outcomes"] == {"round1_ranked": 3, "round2_ranked": 3}
    assert metrics["usage"]["input_tokens"] == 600
    log = pd.read_csv(results / "llm_rank_log_llm_rank.tsv", sep="\t")
    assert len(log) == 6

    bad = _invoke_cli([
        "llm-rank", "--data-dir", str(data_dir), "--catalog", str(cat_path),
        "--out-dir", str(results), "--shows", "ten",
    ])
    assert bad.exit_code != 0 and "--shows" in bad.output
