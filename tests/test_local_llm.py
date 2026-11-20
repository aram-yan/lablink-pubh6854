"""Offline tests for the local (Ollama) backend of the adjudication stage.

`FakeOllama` stands in for the server: it records each request and answers
from a function of the user prompt. Nothing here opens a socket.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest
from click.testing import CliRunner
from test_adjudicate import _by_label, _candidates, _catalog, _items, _reply, _write_inputs

from lablink import adjudicate as adj
from lablink import local_llm
from lablink.cli import main


class FakeOllama:
    """A transport: (method, url, payload) -> the JSON an Ollama server would send."""

    def __init__(self, answer=lambda prompt: _reply("ABSTAIN"), models=("tiny:1b",),
                 done_reason="stop"):
        self.answer = answer
        self.models = models
        self.done_reason = done_reason
        self.requests: list[tuple[str, str, dict | None]] = []

    def __call__(self, method, url, payload=None):
        self.requests.append((method, url, payload))
        if url.endswith("/api/version"):
            return {"version": "9.9.9"}
        if url.endswith("/api/tags"):
            return {"models": [{"name": name} for name in self.models]}
        text = self.answer(payload["messages"][-1]["content"])
        if isinstance(text, Exception):
            raise text
        return {
            "message": {"role": "assistant", "content": text, "thinking": "hidden"},
            "done": True, "done_reason": self.done_reason,
            "prompt_eval_count": 200, "eval_count": 20,
            "prompt_eval_duration": 2_000_000_000, "eval_duration": 1_000_000_000,
            "load_duration": 500_000_000, "total_duration": 4_000_000_000,
        }

    @property
    def chats(self) -> list[dict]:
        return [p for _, url, p in self.requests if url.endswith("/api/chat")]


def test_request_carries_system_schema_and_fixed_sampling():
    fake = FakeOllama()
    client = local_llm.OllamaClient("http://vm:1/", schema=adj.ANSWER_SCHEMA, transport=fake)
    client.messages.create(
        model="tiny:1b", max_tokens=4096, system="SYS",
        messages=[{"role": "user", "content": "Label: x"}],
        output_config={"effort": "medium"},  # the Anthropic setting is dropped, not sent
    )
    method, url, sent = fake.requests[0]
    assert (method, url) == ("POST", "http://vm:1/api/chat")
    assert sent["model"] == "tiny:1b" and sent["stream"] is False and sent["think"] is False
    assert sent["messages"] == [
        {"role": "system", "content": "SYS"}, {"role": "user", "content": "Label: x"},
    ]
    assert sent["format"] == adj.ANSWER_SCHEMA and "output_config" not in sent
    assert sent["options"] == {
        "temperature": 0, "seed": 0, "num_ctx": local_llm.DEFAULT_NUM_CTX,
        "num_predict": local_llm.DEFAULT_MAX_OUTPUT_TOKENS,
    }


def test_free_text_and_model_default_thinking_leave_the_fields_out():
    fake = FakeOllama()
    client = local_llm.OllamaClient(think=None, transport=fake)
    client.messages.create(model="m", max_tokens=100, messages=[{"role": "user", "content": "x"}])
    sent = fake.chats[0]
    assert "format" not in sent and "think" not in sent
    assert sent["options"]["num_predict"] == 100 and sent["messages"][0]["role"] == "user"


def test_reply_is_message_shaped_and_thinking_stays_out_of_the_text():
    client = local_llm.OllamaClient(transport=FakeOllama(lambda p: _reply("1-1")))
    message = client.messages.create(
        model="m", max_tokens=64, messages=[{"role": "user", "content": "x"}]
    )
    assert [b.type for b in message.content] == ["text"]
    assert json.loads(message.content[0].text)["loinc"] == "1-1"
    assert message.stop_reason == "end_turn"
    assert (message.usage.input_tokens, message.usage.output_tokens) == (200, 20)


def test_a_cut_off_reply_is_reported_as_max_tokens():
    client = local_llm.OllamaClient(transport=FakeOllama(done_reason="length"))
    message = client.messages.create(
        model="m", max_tokens=64, messages=[{"role": "user", "content": "x"}]
    )
    assert message.stop_reason == "max_tokens"


def test_timings_sum_tokens_and_give_rates():
    client = local_llm.OllamaClient(transport=FakeOllama())
    for _ in range(2):
        client.messages.create(
            model="m", max_tokens=64, messages=[{"role": "user", "content": "x"}]
        )
    assert client.timings.as_dict() == {
        "calls": 2, "prompt_tokens": 400, "output_tokens": 40, "max_prompt_tokens": 200,
        "prompt_tokens_per_second": 100.0, "output_tokens_per_second": 20.0,
        "model_load_seconds": 1.0, "seconds_per_call": 4.0,
    }
    assert local_llm.Timings().as_dict()["seconds_per_call"] is None


def test_check_wants_a_running_server_with_the_model_pulled():
    client = local_llm.OllamaClient(transport=FakeOllama(models=("tiny:1b", "other:latest")))
    client.check("tiny:1b")
    client.check("other")  # a bare name means its :latest tag
    assert client.version() == "9.9.9"
    with pytest.raises(local_llm.LocalModelError, match="not pulled") as missing:
        client.check("absent:7b")
    assert missing.value.status_code == 404

    def refused(method, url, payload=None):
        raise ConnectionRefusedError("refused")

    with pytest.raises(local_llm.LocalModelError, match="no Ollama server"):
        local_llm.OllamaClient(transport=refused).check("tiny:1b")


def test_adjudicate_keeps_the_candidate_set_invariant_with_a_local_model():
    fake = FakeOllama(_by_label({
        "Hemoglobin": _reply("1-1"),      # a candidate: chosen
        "Glucose": _reply("9999-9"),      # not a candidate: must become ABSTAIN
        "Sodium": _reply("ABSTAIN"),
    }))
    client = local_llm.OllamaClient(schema=adj.ANSWER_SCHEMA, transport=fake)
    out = adj.adjudicate(
        _candidates(), _items(), _catalog(), model_name="tiny:1b", effort="no-think",
        client=client, workers=1,
    )
    assert out["loinc"].tolist() == ["1-1", adj.ABSTAIN, adj.ABSTAIN]
    assert out["outcome"].tolist() == ["chosen", "out_of_set", "abstain"]
    assert all(sent["messages"][0]["content"] == adj.SYSTEM_PROMPT for sent in fake.chats)


def test_server_rejection_stops_the_run_and_a_dropped_call_is_one_abstention():
    rejected = local_llm.LocalModelError("HTTP 404: model not found", 404)
    client = local_llm.OllamaClient(transport=FakeOllama(lambda p: rejected))
    with pytest.raises(adj.AdjudicationError, match="model not found"):
        adj.adjudicate(_candidates(), _items(), _catalog(), client=client, workers=1)

    dropped = local_llm.OllamaClient(transport=FakeOllama(lambda p: TimeoutError("timed out")))
    out = adj.adjudicate(_candidates(), _items(), _catalog(), client=dropped, workers=1)
    assert out["outcome"].tolist() == ["error"] * 3 and out["loinc"].eq(adj.ABSTAIN).all()


def _invoke(args):
    return CliRunner().invoke(main, ["adjudicate", *args])


def _local_cli(tmp_path, monkeypatch, fake):
    data_dir, cat_path, results = _write_inputs(tmp_path)
    _candidates().to_parquet(results / "candidates_hybrid.parquet", index=False)
    real = local_llm.OllamaClient
    monkeypatch.setattr(
        local_llm, "OllamaClient", lambda *a, **kw: real(*a, **kw, transport=fake)
    )
    # a local run must never build the Anthropic client or read the key
    monkeypatch.setattr(adj, "make_client", lambda: pytest.fail("built the API client"))
    base = ["--data-dir", str(data_dir), "--catalog", str(cat_path), "--out-dir", str(results)]
    return base, results


def test_adjudicate_command_with_the_local_backend(tmp_path, monkeypatch):
    fake = FakeOllama(_by_label({
        "Hemoglobin": _reply("1-1"), "Glucose": _reply("2-2"), "Sodium": _reply("4-4"),
    }))
    base, results = _local_cli(tmp_path, monkeypatch, fake)

    result = _invoke([*base, "--backend", "local", "--model", "tiny:1b", "--run", "local_tiny"])
    assert result.exit_code == 0, result.output
    assert len(fake.chats) == 3 and fake.chats[0]["format"] == adj.ANSWER_SCHEMA
    m = json.loads((results / "metrics_local_tiny.json").read_text())
    assert m["stage"] == "adjudicate" and m["model"] == "tiny:1b" and m["backend"] == "local"
    assert m["effort"] == "no-think" and m["recall_at_1"] == pytest.approx(1.0)
    assert m["usage"]["input_tokens"] == 600
    assert m["local"]["ollama_version"] == "9.9.9" and m["local"]["calls"] == 3
    assert m["local"]["think"] is False and m["local"]["json_schema"] is True
    out = pd.read_parquet(results / "candidates_local_tiny.parquet")
    assert out["outcome"].eq("chosen").all()

    # the same run again is answered from the cache: no new call to the model
    again = _invoke([*base, "--backend", "local", "--model", "tiny:1b", "--run", "local_tiny"])
    assert again.exit_code == 0, again.output
    assert len(fake.chats) == 3

    # thinking and free text are a different run as far as the cache goes
    other = _invoke([
        *base, "--backend", "local", "--model", "tiny:1b", "--run", "local_tiny",
        "--think", "--no-json-schema",
    ])
    assert other.exit_code == 0, other.output
    assert len(fake.chats) == 6 and fake.chats[-1]["think"] is True
    assert "format" not in fake.chats[-1]
    m = json.loads((results / "metrics_local_tiny.json").read_text())
    assert m["effort"] == "think+free-text"


def test_local_backend_usage_errors(tmp_path, monkeypatch):
    base, _ = _local_cli(tmp_path, monkeypatch, FakeOllama())
    no_model = _invoke([*base, "--backend", "local"])
    assert no_model.exit_code != 0 and "--model" in no_model.output
    effort = _invoke([*base, "--backend", "local", "--model", "tiny:1b", "--effort", "low"])
    assert effort.exit_code != 0 and "--think" in effort.output
    absent = _invoke([*base, "--backend", "local", "--model", "absent:7b"])
    assert absent.exit_code != 0 and "not pulled" in absent.output
