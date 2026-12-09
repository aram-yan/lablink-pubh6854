"""Offline tests for the LLM adjudication stage.

`FakeClient` stands in for the Anthropic client: it answers each prompt from a
function of the prompt text, records the request, and never touches the
network. The one real-API test carries `@pytest.mark.network`.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from lablink import adjudicate as adj
from lablink.retrieve import CANDIDATE_COLUMNS


class FakeClient:
    """`.messages.create(**kwargs)` -> a Message-shaped object built by `answer(prompt)`."""

    def __init__(self, answer, stop_reason="end_turn"):
        self.answer = answer
        self.stop_reason = stop_reason
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        text = self.answer(kwargs["messages"][0]["content"])
        if isinstance(text, Exception):
            raise text
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text=text),
            ],
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=100, output_tokens=10, cache_read_input_tokens=0),
        )


def _reply(code, rationale="because"):
    return json.dumps({"loinc": code, "rationale": rationale})


def _catalog():
    return pd.DataFrame({
        "loinc": ["1-1", "2-2", "3-3", "4-4"],
        "LONG_COMMON_NAME": [
            "Hemoglobin [Mass/volume] in Blood",
            "Glucose [Mass/volume] in Urine",
            "Glucose [Mass/volume] in Blood",
            "Potassium [Moles/volume] in Serum or Plasma",
        ],
    })


def _items():
    return pd.DataFrame({
        "itemid": [11, 12, 13],
        "label": ["Hemoglobin", "Glucose", "Sodium"],
        "fluid": ["Blood", "Urine", "Blood"],
        "category": ["Hematology", "Chemistry", None],
    })


def _candidates():
    rows = [
        (0, 1, "1-1", 0.9), (0, 2, "3-3", 0.5), (0, 3, "4-4", 0.1),
        (1, 1, "3-3", 0.8), (1, 2, "2-2", 0.7), (1, 3, "1-1", 0.2),
        (2, 1, "4-4", 0.9), (2, 2, "3-3", 0.5), (2, 3, "1-1", 0.1),
    ]
    return pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)


def _by_label(mapping):
    """Answer function: pick the reply whose key appears in the prompt's Label line."""
    def answer(prompt):
        label = prompt.splitlines()[0]
        return next(v for k, v in mapping.items() if k in label)
    return answer


def test_enforce_candidate_set():
    assert adj.enforce_candidate_set(" 1-1 ", {"1-1"}) == "1-1"
    assert adj.enforce_candidate_set("9-9", {"1-1"}) == adj.ABSTAIN
    assert adj.enforce_candidate_set(None, {"1-1"}) == adj.ABSTAIN


def test_build_prompt_lists_item_fields_and_numbered_candidates():
    prompt = adj.build_prompt(
        "Glucose", "Urine", None, "glucose | urine", [("3-3", "Glucose in Blood"), ("2-2", "G U")]
    )
    assert prompt.splitlines()[:4] == [
        "Label: Glucose", "Fluid: Urine", "Category: (not given)", "Normalised: glucose | urine",
    ]
    assert "1. 3-3: Glucose in Blood" in prompt and "2. 2-2: G U" in prompt


def test_build_prompt_adds_item_notes_and_candidate_notes():
    prompt = adj.build_prompt(
        "Glucose", "Urine", None, None, [("3-3", "Glucose in Blood", "score 0.42"),
                                         ("2-2", "G U", "")],
        notes=["Searched as: glucose | urine", "Label cues: none"],
    )
    lines = prompt.splitlines()
    assert lines[3:5] == ["Searched as: glucose | urine", "Label cues: none"]
    assert "1. 3-3 (score 0.42): Glucose in Blood" in lines and "2. 2-2: G U" in lines
    # without notes the prompt is what it always was (earlier answers stay cached)
    plain = adj.build_prompt("Glucose", "Urine", None, None, [("3-3", "Glucose in Blood")])
    assert plain == adj.build_prompt("Glucose", "Urine", None, None,
                                     [("3-3", "Glucose in Blood")], notes=[])


def test_adjudicate_shows_note_columns_with_the_given_system_prompt():
    cands = _candidates().assign(note=lambda t: [f"score {s:.2f}" for s in t["score"]],
                                 item_note=lambda t: "Searched as: q" + t["query_idx"].astype(str)
                                 + "\nLabel cues: none")
    client = FakeClient(lambda prompt: _reply("ABSTAIN"))
    adj.adjudicate(cands, _items(), _catalog(), client=client, workers=1,
                   system=adj.PIPELINE_SYSTEM_PROMPT)
    call = client.calls[0]
    text = call["messages"][0]["content"]
    assert call["system"] == adj.PIPELINE_SYSTEM_PROMPT
    assert "Searched as: q0\nLabel cues: none\n" in text
    assert "1. 1-1 (score 0.90): Hemoglobin [Mass/volume] in Blood" in text


def test_pipeline_prompt_quotes_no_figures():
    # it has to carry over to another hospital's items: no measured shares or counts
    assert not __import__("re").search(r"\d+\s*%|\b0\.\d", adj.PIPELINE_SYSTEM_PROMPT)
    assert set(adj.PROMPTS) == {"plain", "pipeline"}
    assert adj.PROMPTS["plain"] == adj.SYSTEM_PROMPT


def test_parse_response_takes_first_object_with_a_loinc_string():
    assert adj.parse_response('{"loinc": "2-2", "rationale": "urine"}') == ("2-2", "urine")
    assert adj.parse_response('Sure.\n```json\n{"loinc": "ABSTAIN"}\n```') == ("ABSTAIN", "")
    assert adj.parse_response("I think 2-2") == (None, "")
    assert adj.parse_response('{"loinc": 22}') == (None, "")
    assert adj.parse_response("") == (None, "")


def test_adjudicate_picks_candidates_abstains_and_records_input_rank():
    client = FakeClient(_by_label({
        "Hemoglobin": _reply("1-1"), "Glucose": _reply("2-2", "urine"), "Sodium": _reply("ABSTAIN"),
    }))
    usage = adj.Usage()
    out = adj.adjudicate(
        _candidates(), _items(), _catalog(), client=client, workers=1, usage=usage
    )
    assert list(out.columns) == adj.ADJUDICATE_COLUMNS
    assert out["query_idx"].tolist() == [0, 1, 2] and out["rank"].tolist() == [1, 1, 1]
    assert out["loinc"].tolist() == ["1-1", "2-2", adj.ABSTAIN]
    assert out["outcome"].tolist() == ["chosen", "chosen", "abstain"]
    assert out["input_rank"].tolist()[:2] == [1.0, 2.0] and pd.isna(out["input_rank"].iloc[2])
    assert out.loc[1, "rationale"] == "urine"
    assert usage.as_dict() == {
        "input_tokens": 300, "output_tokens": 30, "cache_read_input_tokens": 0,
    }


def test_adjudicate_keeps_a_confident_first_code_without_asking():
    client = FakeClient(_by_label({"Glucose": _reply("2-2")}))
    out = adj.adjudicate(_candidates(), _items(), _catalog(), client=client, workers=1,
                         keep_first_from=0.85)
    assert len(client.calls) == 1 and "Glucose" in client.calls[0]["messages"][0]["content"]
    assert list(out.columns) == adj.ADJUDICATE_COLUMNS
    assert out["query_idx"].tolist() == [0, 1, 2] and out["rank"].tolist() == [1, 1, 1]
    assert out["loinc"].tolist() == ["1-1", "2-2", "4-4"]
    assert out["outcome"].tolist() == ["kept_first", "chosen", "kept_first"]
    assert out["input_rank"].tolist() == [1.0, 2.0, 1.0]


def test_adjudicate_needs_no_model_when_every_first_code_is_kept(monkeypatch):
    def no_client():
        raise AssertionError("no model should be needed")

    monkeypatch.setattr(adj, "make_client", no_client)
    out = adj.adjudicate(_candidates(), _items(), _catalog(), keep_first_from=0.0)
    assert out["loinc"].tolist() == ["1-1", "3-3", "4-4"]
    assert set(out["outcome"]) == {"kept_first"}


def test_adjudicate_never_returns_a_code_outside_the_candidates():
    # 9-9 does not exist; 2-2 exists in the catalog but is not a candidate of query 0 or 2
    client = FakeClient(_by_label({
        "Hemoglobin": _reply("2-2"), "Glucose": _reply("9-9"), "Sodium": "no json here",
    }))
    cands = _candidates()
    out = adj.adjudicate(cands, _items(), _catalog(), client=client, workers=2)
    assert out["loinc"].tolist() == [adj.ABSTAIN] * 3
    assert out["outcome"].tolist() == ["out_of_set", "out_of_set", "unparsed"]
    assert out.loc[2, "raw_response"] == "no json here"
    for row in out.itertuples():
        allowed = set(cands.loc[cands["query_idx"].eq(row.query_idx), "loinc"])
        assert row.loinc == adj.ABSTAIN or row.loinc in allowed


def test_adjudicate_shows_only_top_n_and_a_hidden_code_is_out_of_set():
    client = FakeClient(_by_label({
        "Hemoglobin": _reply("4-4"), "Glucose": _reply("2-2"), "Sodium": _reply("4-4"),
    }))
    out = adj.adjudicate(_candidates(), _items(), _catalog(), client=client, top_n=2, workers=1)
    first = client.calls[0]["messages"][0]["content"]
    assert "1. 1-1" in first and "2. 3-3" in first and "4-4" not in first
    # 4-4 is rank 3 for query 0 (hidden) and rank 1 for query 2 (shown)
    assert out["loinc"].tolist() == [adj.ABSTAIN, "2-2", "4-4"]
    assert out["outcome"].tolist() == ["out_of_set", "chosen", "chosen"]


def test_adjudicate_request_carries_model_effort_and_system_prompt():
    client = FakeClient(lambda prompt: _reply("ABSTAIN"))
    adj.adjudicate(
        _candidates(), _items(), _catalog(), queries=["hgb", "glu", "na"], client=client,
        model_name="claude-haiku-5-5", effort="low", workers=1,
    )
    call = client.calls[0]
    assert call["model"] == "claude-haiku-5-5" and call["output_config"] == {"effort": "low"}
    assert call["system"] == adj.SYSTEM_PROMPT and call["max_tokens"] == adj.MAX_TOKENS
    assert "Normalised: hgb" in call["messages"][0]["content"]
    assert "Category: (not given)" in client.calls[2]["messages"][0]["content"]


@pytest.mark.parametrize(
    ("stop_reason", "outcome"), [("refusal", "refusal"), ("max_tokens", "truncated")]
)
def test_adjudicate_abstains_on_refusal_and_truncation(stop_reason, outcome):
    client = FakeClient(lambda prompt: _reply("1-1"), stop_reason=stop_reason)
    out = adj.adjudicate(_candidates().head(3), _items(), _catalog(), client=client, workers=1)
    assert out["loinc"].tolist() == [adj.ABSTAIN] and out["outcome"].tolist() == [outcome]


def test_adjudicate_turns_an_api_failure_into_an_abstention():
    client = FakeClient(lambda prompt: ConnectionError("boom"))
    out = adj.adjudicate(_candidates().head(3), _items(), _catalog(), client=client, workers=1)
    assert out["loinc"].tolist() == [adj.ABSTAIN] and out["outcome"].tolist() == ["error"]
    assert out.loc[0, "raw_response"] == "ConnectionError: boom"


def test_adjudicate_stops_when_the_api_rejects_the_request_itself():
    class Rejected(Exception):
        status_code = 401

    client = FakeClient(lambda prompt: Rejected("invalid x-api-key"))
    with pytest.raises(adj.AdjudicationError, match="invalid x-api-key"):
        adj.adjudicate(_candidates(), _items(), _catalog(), client=client, workers=1)
    assert len(client.calls) == 1  # no further items are sent


def test_adjudicate_validates_inputs_and_handles_empty():
    client = FakeClient(lambda prompt: _reply("ABSTAIN"))
    with pytest.raises(ValueError, match="not in the catalog"):
        adj.adjudicate(_candidates(), _items(), _catalog().head(2), client=client)
    with pytest.raises(ValueError, match="beyond the items"):
        adj.adjudicate(_candidates(), _items().head(2), _catalog(), client=client)
    with pytest.raises(ValueError, match="lack columns"):
        adj.adjudicate(_candidates().drop(columns="rank"), _items(), _catalog(), client=client)
    empty = adj.adjudicate(_candidates().iloc[0:0], _items(), _catalog())  # no client needed
    assert list(empty.columns) == adj.ADJUDICATE_COLUMNS and empty.empty


def test_make_client_requires_a_key(monkeypatch):
    monkeypatch.setattr(adj, "find_env_file", lambda start=None: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(adj.AdjudicationError, match="ANTHROPIC_API_KEY"):
        adj.make_client()


def test_env_file_is_found_in_a_parent_and_parsed(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        '# secrets\nOTHER=1\nexport ANTHROPIC_API_KEY = "fake-from-file"\n', encoding="utf-8"
    )
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert adj.find_env_file(nested) == env
    assert adj.read_env_key(env) == "fake-from-file"
    assert adj.read_env_key(env, "ABSENT") == ""


def test_env_file_wins_over_the_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=fake-from-file\n", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-from-shell")
    monkeypatch.setattr(adj, "find_env_file", lambda start=None: env)
    assert adj.api_key() == ("fake-from-file", str(env))
    env.write_text("OTHER=1\n", encoding="utf-8")  # a .env without the key falls back
    assert adj.api_key()[0] == "fake-from-shell"


def test_summarise_recall_abstention_and_precision_when_answering():
    out = pd.DataFrame(
        [
            (0, 1, "1-1", 1.0, "chosen", "", ""),       # right
            (1, 1, "3-3", 1.0, "chosen", "", ""),       # wrong
            (2, 1, adj.ABSTAIN, None, "abstain", "", ""),
            (3, 1, "4-4", 1.0, "chosen", "", ""),       # no gold: not scored
        ],
        columns=adj.ADJUDICATE_COLUMNS,
    )
    gold = pd.Series({0: "1-1", 1: "2-2", 2: "4-4", 3: None})
    s = adj.summarise(out, gold)
    assert s["n_scorable_adjudicated"] == 3 and s["n_answered"] == 2
    assert s["recall_at_1"] == pytest.approx(1 / 3)
    assert s["abstention_rate"] == pytest.approx(1 / 3)
    assert s["precision_answered"] == pytest.approx(1 / 2)
    assert s["outcomes"] == {"abstain": 1, "chosen": 2}


def _write_inputs(tmp_path):
    from lablink import data

    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    _items().to_csv(raw / "d_labitems.csv.gz", index=False)
    pd.DataFrame({
        data.GOLD_ITEMID_COL: [11, 12, 13],
        "label": ["Hemoglobin", "Glucose", "Sodium"],
        "omop_concept_code": ["1-1", "2-2", None],
        "omop_concept_name": ["h", "g", None],
        "omop_vocabulary_id": ["LOINC"] * 3,
    }).to_csv(raw / "d_labitems_to_loinc.csv", index=False)
    cat_path = tmp_path / "catalog.parquet"
    _catalog().to_parquet(cat_path, index=False)
    results = tmp_path / "results"
    results.mkdir()
    return tmp_path / "data", cat_path, results


def _invoke(args):
    from click.testing import CliRunner

    from lablink import cli

    return CliRunner().invoke(cli.main, ["adjudicate", *args])


def test_adjudicate_command_end_to_end_offline(tmp_path, monkeypatch):
    data_dir, cat_path, results = _write_inputs(tmp_path)
    _candidates().to_parquet(results / "candidates_hybrid.parquet", index=False)
    # the reranked table is preferred over plain hybrid when both exist
    reranked = _candidates().assign(score=1.0)
    reranked.to_parquet(results / "candidates_rerank_hybrid.parquet", index=False)
    client = FakeClient(_by_label({
        "Hemoglobin": _reply("1-1"), "Glucose": _reply("2-2"), "Sodium": _reply("4-4"),
    }))
    monkeypatch.setattr(adj, "make_client", lambda: client)

    result = _invoke([
        "--data-dir", str(data_dir), "--catalog", str(cat_path), "--out-dir", str(results),
        "--workers", "1",
    ])
    assert result.exit_code == 0, result.output
    assert "candidates_rerank_hybrid.parquet" in result.output
    out = pd.read_parquet(results / "candidates_adjudicate.parquet")
    assert list(out.columns) == adj.ADJUDICATE_COLUMNS and len(out) == 3
    m = json.loads((results / "metrics_adjudicate.json").read_text())
    assert m["stage"] == "adjudicate" and m["model"] == adj.DEFAULT_MODEL
    assert m["n_queries"] == 3 and m["n_scorable"] == 2 and m["top_n"] == adj.DEFAULT_TOP_N
    assert m["recall_at_1"] == pytest.approx(1.0) and m["abstention_rate"] == 0.0
    assert m["precision_answered"] == pytest.approx(1.0)
    assert m["input_recall_at_1"] == pytest.approx(0.5)
    assert m["usage"]["input_tokens"] == 300 and m["sample"] is None
    assert m["input"].endswith("candidates_rerank_hybrid.parquet")

    # `lablink ablation` picks the run up as the adjudicate stage
    from click.testing import CliRunner

    from lablink import cli

    ablation = CliRunner().invoke(cli.main, ["ablation", "--results-dir", str(results)])
    assert ablation.exit_code == 0, ablation.output
    table = pd.read_csv(results / "ablation.tsv", sep="\t")
    assert table["stage"].tolist() == ["adjudicate"] and table["recall@1"].tolist() == [1.0]


def test_adjudicate_command_sample_and_run_name(tmp_path, monkeypatch):
    data_dir, cat_path, results = _write_inputs(tmp_path)
    cands = results / "candidates_hybrid.parquet"
    _candidates().to_parquet(cands, index=False)
    client = FakeClient(lambda prompt: _reply("ABSTAIN"))
    monkeypatch.setattr(adj, "make_client", lambda: client)

    result = _invoke([
        "--candidates", str(cands), "--data-dir", str(data_dir), "--catalog", str(cat_path),
        "--out-dir", str(results), "--run", "adjudicate_sample1", "--sample", "1",
        "--model", "claude-haiku-5-5", "--effort", "low", "--top-n", "2",
    ])
    assert result.exit_code == 0, result.output
    assert len(client.calls) == 1  # only scorable items are sampled; Sodium has no gold
    m = json.loads((results / "metrics_adjudicate_sample1.json").read_text())
    assert m["n_queries"] == 1 and m["n_scorable"] == 1 and m["sample"] == 1
    assert m["sampled_itemids"][0] in (11, 12) and m["seed"] == 6854
    assert m["abstention_rate"] == 1.0 and m["recall_at_1"] == 0.0
    assert m["model"] == "claude-haiku-5-5" and m["effort"] == "low" and m["top_n"] == 2
    assert (results / "candidates_adjudicate_sample1.parquet").exists()


def test_adjudicate_command_pipeline_prompt_needs_note_columns(tmp_path, monkeypatch):
    data_dir, cat_path, results = _write_inputs(tmp_path)
    cands = results / "candidates_final.parquet"
    _candidates().to_parquet(cands, index=False)
    client = FakeClient(lambda prompt: _reply("ABSTAIN"))
    monkeypatch.setattr(adj, "make_client", lambda: client)
    args = ["--candidates", str(cands), "--data-dir", str(data_dir), "--catalog",
            str(cat_path), "--out-dir", str(results), "--workers", "1", "--prompt", "pipeline"]

    result = _invoke(args)
    assert result.exit_code != 0 and "item_note" in result.output and not client.calls

    _candidates().assign(note="score 0.50", item_note="Searched as: x") \
        .to_parquet(cands, index=False)
    result = _invoke(args)
    assert result.exit_code == 0, result.output
    assert client.calls[0]["system"] == adj.PIPELINE_SYSTEM_PROMPT
    text = client.calls[0]["messages"][0]["content"]
    assert "Searched as: x" in text and "Normalised:" not in text
    m = json.loads((results / "metrics_adjudicate.json").read_text())
    assert m["prompt"] == "pipeline" and m["notes"] is True

    # the plain prompt leaves the notes out unless asked: the usual prompt, unchanged
    for flag, shown in (([], False), (["--notes"], True)):
        client.calls.clear()
        result = _invoke([*args[:-1], "plain", *flag])
        assert result.exit_code == 0, result.output
        text = client.calls[0]["messages"][0]["content"]
        assert client.calls[0]["system"] == adj.SYSTEM_PROMPT
        assert ("Searched as: x" in text) is shown and ("(score 0.50)" in text) is shown


def test_adjudicate_command_keeps_confident_first_codes(tmp_path, monkeypatch):
    data_dir, cat_path, results = _write_inputs(tmp_path)
    cands = results / "candidates_final.parquet"
    _candidates().to_parquet(cands, index=False)
    client = FakeClient(_by_label({"Glucose": _reply("2-2")}))
    monkeypatch.setattr(adj, "make_client", lambda: client)
    args = ["--candidates", str(cands), "--data-dir", str(data_dir), "--catalog",
            str(cat_path), "--out-dir", str(results), "--workers", "1"]

    result = _invoke([*args, "--keep-first-from", "0.85"])
    assert result.exit_code == 0, result.output
    assert len(client.calls) == 1  # Hemoglobin (0.9) and Sodium (0.9) keep their first code
    m = json.loads((results / "metrics_adjudicate.json").read_text())
    assert m["keep_first_from"] == 0.85
    assert m["outcomes"] == {"chosen": 1, "kept_first": 1}  # Sodium has no gold code
    assert m["recall_at_1"] == pytest.approx(1.0)

    # a cross-encoder's raw scores are not probabilities
    _candidates().assign(score=3.2).to_parquet(cands, index=False)
    result = _invoke([*args, "--keep-first-from", "0.85"])
    assert result.exit_code != 0 and "between 0 and 1" in result.output
    assert _invoke([*args, "--keep-first-from", "1.5"]).exit_code != 0


def test_adjudicate_command_restricts_to_a_split_part(tmp_path, monkeypatch):
    data_dir, cat_path, results = _write_inputs(tmp_path)
    _candidates().to_parquet(results / "candidates_hybrid.parquet", index=False)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"dev": [12], "test": [11]}))
    client = FakeClient(lambda prompt: _reply("2-2"))
    monkeypatch.setattr(adj, "make_client", lambda: client)
    base = ["--data-dir", str(data_dir), "--catalog", str(cat_path), "--out-dir", str(results)]

    result = _invoke([*base, "--split", str(split), "--part", "dev", "--sample", "5"])
    assert result.exit_code == 0, result.output
    assert len(client.calls) == 1
    assert client.calls[0]["messages"][0]["content"].startswith("Label: Glucose")
    m = json.loads((results / "metrics_adjudicate.json").read_text())
    assert m["part"] == "dev" and m["sampled_itemids"] == [12] and m["n_scorable"] == 1
    assert m["recall_at_1"] == 1.0 and m["input_recall_at_1"] == 0.0

    result = _invoke([*base, "--split", str(split)])
    assert result.exit_code != 0 and "go together" in result.output
    result = _invoke([*base, "--split", str(split), "--part", "nope"])
    assert result.exit_code != 0 and "no itemid list" in result.output


def test_adjudicate_command_errors_without_inputs_or_key(tmp_path, monkeypatch):
    data_dir, cat_path, results = _write_inputs(tmp_path)
    base = ["--data-dir", str(data_dir), "--catalog", str(cat_path), "--out-dir", str(results)]
    result = _invoke(base)
    assert result.exit_code != 0 and "no candidate table" in result.output
    _candidates().to_parquet(results / "candidates_hybrid.parquet", index=False)
    monkeypatch.setattr(adj, "find_env_file", lambda start=None: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = _invoke(base)
    assert result.exit_code != 0 and "ANTHROPIC_API_KEY is not set" in result.output


@pytest.mark.network
def test_real_model_picks_the_urine_glucose_code():
    """Costs a fraction of a cent; needs ANTHROPIC_API_KEY. Run with `pytest -m network`."""
    if not adj.api_key()[0]:
        pytest.skip("ANTHROPIC_API_KEY is not set")
    out = adj.adjudicate(_candidates(), _items().head(2), _catalog(), workers=1)
    assert out.loc[1, "loinc"] == "2-2" and out.loc[1, "outcome"] == "chosen"
