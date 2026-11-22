"""A local open-weights model behind an Ollama server, shaped like the Anthropic client.

Owner: Aram. Experimental: an extra ablation row, not a replacement for the
API stage. `adjudicate` calls `client.messages.create(...)` and reads
`.content[*].text`, `.stop_reason` and `.usage`; `OllamaClient` answers that
call from an Ollama server on this machine, so the same prompt, the same
parsing and the same candidate-set invariant run against a local model.
Standard library only, so `environment.yml` gains nothing.

What differs from the API stage, on purpose:
- temperature is 0 and thinking is off unless asked for (`think=True`);
- with `schema`, Ollama constrains the reply to that JSON schema, so the
  reply always parses. `adjudicate.enforce_candidate_set` still decides
  whether the code counts: a code outside the candidates stays ABSTAIN;
- the Anthropic `output_config` (effort) has no local meaning and is dropped;
- the context window is set explicitly (`num_ctx`). Ollama cuts a prompt
  that does not fit without saying so, so `Timings` keeps the largest prompt
  seen and the caller can check it stayed below the window.
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from types import SimpleNamespace

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
# Ollama's own default. The adjudication prompt with 20 candidates is about 1,000
# tokens, and a larger window only costs memory for the model's attention cache.
DEFAULT_NUM_CTX = 4096
# a local answer is one short JSON object; the API stage's 4,096 is thinking room
DEFAULT_MAX_OUTPUT_TOKENS = 512


class LocalModelError(RuntimeError):
    """The server answered with an HTTP error, or the model is not there.

    `status_code` is what `adjudicate._ask` looks at: 400 and 404 stop the
    run, because every other item would fail the same way.
    """

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def http_transport(timeout: float):
    """(method, url, payload or None) -> decoded JSON, using urllib only."""

    def send(method: str, url: str, payload: dict | None = None) -> dict:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url, data=body, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise LocalModelError(f"HTTP {exc.code} from {url}: {detail}", exc.code) from exc

    return send


@dataclass
class Timings:
    """Token counts and durations summed over every call, as Ollama reports them."""

    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    max_prompt_tokens: int = 0
    prompt_ns: int = 0
    output_ns: int = 0
    load_ns: int = 0
    total_ns: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, reply: dict) -> None:
        with self._lock:
            self.calls += 1
            prompt = int(reply.get("prompt_eval_count") or 0)
            self.prompt_tokens += prompt
            self.max_prompt_tokens = max(self.max_prompt_tokens, prompt)
            self.output_tokens += int(reply.get("eval_count") or 0)
            self.prompt_ns += int(reply.get("prompt_eval_duration") or 0)
            self.output_ns += int(reply.get("eval_duration") or 0)
            self.load_ns += int(reply.get("load_duration") or 0)
            self.total_ns += int(reply.get("total_duration") or 0)

    def as_dict(self) -> dict:
        def rate(tokens: int, ns: int) -> float | None:
            return round(tokens / (ns / 1e9), 1) if ns else None

        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "max_prompt_tokens": self.max_prompt_tokens,
            "prompt_tokens_per_second": rate(self.prompt_tokens, self.prompt_ns),
            "output_tokens_per_second": rate(self.output_tokens, self.output_ns),
            "model_load_seconds": round(self.load_ns / 1e9, 1),
            "seconds_per_call": round(self.total_ns / 1e9 / self.calls, 1) if self.calls else None,
        }


class OllamaClient:
    """`.messages.create(**kwargs)` -> a Message-shaped object from Ollama's /api/chat.

    schema: JSON schema the reply must follow (Ollama's `format`), or None for
    free text. think: True / False, or None to leave the model's default.
    transport: (method, url, payload) -> dict, replaced by a fake in tests.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        schema: dict | None = None,
        think: bool | None = False,
        num_ctx: int = DEFAULT_NUM_CTX,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        timeout: float = 1800.0,
        transport=None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.schema = schema
        self.think = think
        self.num_ctx = num_ctx
        self.max_output_tokens = max_output_tokens
        self.timings = Timings()
        self._send = transport or http_transport(timeout)
        self.messages = SimpleNamespace(create=self._create)

    def version(self) -> str:
        return str(self._send("GET", f"{self.base_url}/api/version").get("version", ""))

    def check(self, model: str) -> None:
        """Raise LocalModelError unless the server is up and has `model` pulled."""
        try:
            tags = self._send("GET", f"{self.base_url}/api/tags")
        except OSError as exc:  # connection refused, timeout, DNS
            raise LocalModelError(
                f"no Ollama server at {self.base_url} ({exc}); start it, then try again"
            ) from exc
        names = {m.get("name") for m in tags.get("models", [])}
        if model not in names and f"{model}:latest" not in names:
            raise LocalModelError(
                f"model {model!r} is not pulled on {self.base_url}; it has {sorted(names)}", 404
            )

    def _create(
        self, *, model: str, messages: list[dict], max_tokens: int,
        system: str | None = None, **_ignored,
    ):
        payload: dict = {
            "model": model,
            "messages": ([{"role": "system", "content": system}] if system else []) + messages,
            "stream": False,
            "options": {
                "temperature": 0,
                "seed": 0,
                "num_ctx": self.num_ctx,
                "num_predict": min(max_tokens, self.max_output_tokens),
            },
        }
        if self.think is not None:
            payload["think"] = self.think
        if self.schema is not None:
            payload["format"] = self.schema
        reply = self._send("POST", f"{self.base_url}/api/chat", payload)
        self.timings.add(reply)
        text = (reply.get("message") or {}).get("content") or ""
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason="max_tokens" if reply.get("done_reason") == "length" else "end_turn",
            usage=SimpleNamespace(
                input_tokens=int(reply.get("prompt_eval_count") or 0),
                output_tokens=int(reply.get("eval_count") or 0),
                cache_read_input_tokens=0,
            ),
        )
