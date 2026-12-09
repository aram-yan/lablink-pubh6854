"""Stage 5: optional LLM adjudication among retrieved candidates.

Owner: Aram. INVARIANT: the model is shown the candidate list and must return
either one of those LOINC codes or ABSTAIN. Any other output is treated as
ABSTAIN and logged. The model can therefore never hallucinate a code.
API key: ANTHROPIC_API_KEY, from a git-ignored `.env` file at the repo root
or, without one, from the environment. Never from anything committed.

The output is a candidate table with one row per query at rank 1, so
`evaluate.precision_at_k(..., k=1)` scores it like any other stage; an
abstention is a rank-1 row whose loinc is the string ABSTAIN and therefore
counts as a miss. `outcome` says what happened to each query: `chosen`,
`abstain`, `out_of_set` (a code that was not a candidate), `unparsed` (no
JSON with a loinc field), `refusal`, `truncated` or `error`; with a
`keep_first_from` threshold, also `kept_first` (the list's first code, kept
without asking the model because its score reached the threshold).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from lablink.retrieve import CANDIDATE_COLUMNS

ABSTAIN = "ABSTAIN"
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_TOP_N = 20
DEFAULT_EFFORT = "medium"
MAX_TOKENS = 4096  # the answer is a two-field JSON object; the rest is thinking room
KEY_NAME = "ANTHROPIC_API_KEY"
ENV_FILE = ".env"

ADJUDICATE_COLUMNS = [
    "query_idx", "rank", "loinc", "input_rank", "outcome", "rationale", "raw_response",
]

SYSTEM_PROMPT = """\
You map laboratory test items from a hospital's lab system to LOINC codes.

For each item you get its label as the hospital wrote it, its specimen (fluid),
its category, a normalised form of the label, and a numbered list of candidate
LOINC codes with their long common names. The list comes from a retrieval
system and is ordered by its score, best first. That order is a weak hint only:
the correct code is often further down the list, and sometimes not in it.

Pick the single candidate that is the correct LOINC code for the item. Read the
long common name as its LOINC axes: component (analyte), property (mass vs
molar concentration, count, presence, ratio...), timing, specimen (system),
scale (quantitative, ordinal, nominal) and method. The item's fluid names the
specimen and the candidate's specimen must agree with it; "Blood" covers
serum, plasma and whole blood unless the label says otherwise. Prefer the
plain, method-less code and the common units for that analyte when the label
does not say more. Hospital labels are terse and abbreviated; expand them the
way a clinical laboratory would.

Answer ABSTAIN when no candidate is the right code, or when two or more
candidates fit equally and nothing in the item lets you choose between them.
Never answer with a code that is not in the list.

Reply with one JSON object and nothing else, in this form:
{"loinc": "<a code copied exactly from the list, or ABSTAIN>", "rationale": "<one sentence>"}
"""

# For lists that carry the retrieval steps' notes (tools/dictionary/llm_prompt_inputs.py):
# what each step did, so the model can weigh the order and the scores. Kept free of
# figures and error patterns from any one hospital's items: the tool should carry over.
PIPELINE_SYSTEM_PROMPT = """\
You map laboratory test items from a hospital's lab system to LOINC codes.

For each item you get its label as the hospital wrote it, its specimen (fluid)
and its category, notes on what the retrieval steps made of it, and a numbered
list of candidate LOINC codes with their long common names.

HOW THE CANDIDATE LIST WAS MADE
1. Query. The label was rewritten into a search query: lab abbreviations were
   expanded with a dictionary, and the fluid and category were added. Shown as
   "Searched as".
2. Search. The query was matched against the active LOINC laboratory codes in
   two ways, by meaning (sentence embeddings) and by shared words (BM25), and
   the two results were merged into one list of candidates.
3. Cross-encoder. A model that reads the query and a code's name together
   scored each candidate again.
4. Learned reranker. A model trained on lab items that had already been mapped
   by hand estimated, for each candidate, how likely it is to be the right
   code, shown as "score". Besides the scores above, it looks at whether the
   code's specimen fits the item, whether its kind of result fits words in the
   label, how commonly the code is used, whether it is the plain code of its
   test, and how many of the label's words the code's analyte shares.
5. Label cues. Words in the label that name a kind of result ("%", "#",
   "count", "ratio", "titer", "screen", "absolute"...) are shown as "Label
   cues". Among candidates that differ only in the kind of result, the one
   these words ask for was moved up, so the order does not always follow the
   score. The specimen the label or the fluid names is shown as "Specimen
   named".
You see the top of the resulting list, in its order.

These steps compare text. They find codes whose names resemble the label, but
a code that differs from the right one in a single axis can rank above it, and
the right code may not be in the list at all. The order and the scores are
evidence to weigh, not the answer.

HOW TO CHOOSE
Read each long common name as its LOINC axes: component (analyte), property
(mass vs molar concentration, count, presence, ratio...), timing, specimen
(system), scale (quantitative, ordinal, nominal) and method, and compare each
axis with the item. The item's fluid names the specimen and the candidate's
specimen must agree with it; "Blood" covers serum, plasma and whole blood
unless the label says otherwise. When neither the label nor the fluid names a
specimen, assume serum, plasma or blood, except for tests usually measured in
another specimen. Prefer the plain, method-less code and the common units for
that analyte when the label does not say more. Hospital labels are terse and
abbreviated; expand them the way a clinical laboratory would.

Answer ABSTAIN when no candidate is the right code, or when two or more
candidates fit equally and nothing in the item lets you choose between them.
Never answer with a code that is not in the list.

Reply with one JSON object and nothing else, in this form:
{"loinc": "<a code copied exactly from the list, or ABSTAIN>", "rationale": "<one sentence>"}
"""

# --prompt of `lablink adjudicate`: name -> system prompt
PROMPTS = {"plain": SYSTEM_PROMPT, "pipeline": PIPELINE_SYSTEM_PROMPT}

# the reply format SYSTEM_PROMPT asks for, as a JSON schema, for a backend that
# can hold the model to one (see local_llm.OllamaClient)
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"loinc": {"type": "string"}, "rationale": {"type": "string"}},
    "required": ["loinc", "rationale"],
}

_MISSING = ("", "nan", "none")
# HTTP statuses that will fail the same way for every item: stop instead of abstaining
_FATAL_STATUS = (400, 401, 403, 404)


class AdjudicationError(RuntimeError):
    """The API rejected the request itself (bad key, unknown model, bad parameters)."""


def enforce_candidate_set(choice: str | None, allowed: set[str]) -> str:
    """Pure helper used by adjudicate and tested offline: out-of-set -> ABSTAIN."""
    choice = (choice or "").strip()
    return choice if choice in allowed else ABSTAIN


def _field(value) -> str:
    text = "" if value is None else str(value).strip()
    return "" if text.lower() in _MISSING else text


def build_prompt(
    label: str, fluid: str | None, category: str | None, query: str | None,
    candidates: list[tuple[str, str]] | list[tuple[str, str, str]],
    notes: list[str] | None = None,
) -> str:
    """The user turn: the item's fields and the numbered candidate list.

    notes: extra lines about the item (what the retrieval steps made of it), shown
    after its fields. A candidate given as (code, name, note) shows the note after
    its code, e.g. the reranker's score. Without notes the prompt is unchanged.
    """
    lines = [
        f"Label: {_field(label)}",
        f"Fluid: {_field(fluid) or '(not given)'}",
        f"Category: {_field(category) or '(not given)'}",
    ]
    if _field(query):
        lines.append(f"Normalised: {_field(query)}")
    lines.extend(n for n in (notes or []) if n)
    lines.append("")
    lines.append("Candidates:")
    for i, (code, name, *note) in enumerate(candidates, start=1):
        tag = f" ({note[0]})" if note and note[0] else ""
        lines.append(f"{i}. {code}{tag}: {name}")
    return "\n".join(lines)


_JSON_OBJECT = re.compile(r"\{.*?\}", re.DOTALL)


def parse_response(text: str) -> tuple[str | None, str]:
    """(loinc field, rationale) from the model's text, or (None, '') when unparsable.

    Takes the first JSON object in the text that has a string `loinc` field;
    anything else is left to the caller, which treats it as ABSTAIN.
    """
    for match in _JSON_OBJECT.finditer(text or ""):
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("loinc"), str):
            rationale = obj.get("rationale")
            return obj["loinc"], rationale if isinstance(rationale, str) else ""
    return None, ""


@dataclass
class Usage:
    """Token counts summed over every call; `add` is safe to call from worker threads."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    def add(self, usage) -> None:
        with self._lock:
            self.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
            self.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
            self.cache_read_input_tokens += int(
                getattr(usage, "cache_read_input_tokens", 0) or 0
            )

    def as_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
        }


def find_env_file(start: Path | None = None) -> Path | None:
    """The nearest `.env` in `start` (default: the working directory) or a parent."""
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / ENV_FILE).is_file():
            return folder / ENV_FILE
    return None


def read_env_key(path: Path, name: str = KEY_NAME) -> str:
    """The value of `name` in a .env file ('' when absent). Lines are NAME=value;
    blank lines, # comments, an `export ` prefix and quotes around the value are allowed.
    """
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip().removeprefix("export ").strip()
        if line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip() == name:
            return value.strip().strip("'\"")
    return ""


def api_key() -> tuple[str, str]:
    """(key, where it came from). A git-ignored .env file wins over the process
    environment, so a stale key left in the shell cannot shadow the project's one.
    """
    env_file = find_env_file()
    if env_file is not None:
        key = read_env_key(env_file)
        if key:
            return key, str(env_file)
    return os.environ.get(KEY_NAME, ""), f"the {KEY_NAME} environment variable"


def make_client():
    """The real Anthropic client, keyed from .env or the environment (see api_key)."""
    import anthropic

    key, _ = api_key()
    if not key:
        raise AdjudicationError(
            f"{KEY_NAME} is not set; put {KEY_NAME}=... in a git-ignored {ENV_FILE} file "
            "at the repo root, or set it in the environment"
        )
    return anthropic.Anthropic(api_key=key)


def _ask(
    client, model_name: str, effort: str, prompt: str, system: str = SYSTEM_PROMPT
) -> tuple[str, str, str, object]:
    """One API call -> (raw text, stop_reason, error, usage).

    A failure that is specific to the call (rate limit after the SDK's
    retries, server error, dropped connection) becomes `error`, so one bad
    item does not sink a long run. A rejection of the request itself raises
    AdjudicationError, because every other item would fail the same way.
    """
    try:
        response = client.messages.create(
            model=model_name,
            max_tokens=MAX_TOKENS,
            **({"system": system} if system else {}),
            output_config={"effort": effort},
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as exc:  # noqa: BLE001 - one failed item must not sink the run
        if getattr(exc, "status_code", None) in _FATAL_STATUS:
            hint = f" (key read from {api_key()[1]})" if exc.status_code == 401 else ""
            raise AdjudicationError(f"{type(exc).__name__}: {exc}{hint}") from exc
        return "", "error", f"{type(exc).__name__}: {exc}", None
    text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
    return text, response.stop_reason or "", "", response.usage


class AnswerCache:
    """Answers already paid for, one JSON line each, so an interrupted run can resume.

    The key is a hash of model, effort, system prompt and prompt: change any
    of them and the answer is asked for again. Only completed answers are
    stored, never failures. `hits` counts the answers served from the file.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.hits = 0
        self._lock = threading.Lock()
        self._answers: dict[str, tuple[str, str]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self._answers[row["key"]] = (row["text"], row["stop_reason"])
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue  # a line cut short by an interrupted write

    @staticmethod
    def key(model_name: str, effort: str, system: str, prompt: str) -> str:
        blob = "\x1f".join((model_name, effort, system, prompt)).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._answers

    def get(self, key: str) -> tuple[str, str] | None:
        with self._lock:
            found = self._answers.get(key)
            if found is not None:
                self.hits += 1
            return found

    def put(self, key: str, text: str, stop_reason: str) -> None:
        with self._lock:
            self._answers[key] = (text, stop_reason)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                row = {"key": key, "text": text, "stop_reason": stop_reason}
                handle.write(json.dumps(row) + "\n")


def ask_all(
    prompts: list[str],
    model_name: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    system: str = SYSTEM_PROMPT,
    client=None,
    workers: int = 4,
    progress: bool = False,
    usage: Usage | None = None,
    desc: str = "adjudicate",
    cache: AnswerCache | None = None,
) -> list[tuple[str, str, str]]:
    """Send every prompt, `workers` at a time -> (raw text, stop_reason, error) in order.

    The first rejection of the request itself stops the run: queued prompts
    are not sent and AdjudicationError is raised. With `cache`, answers are
    saved as they arrive and a prompt answered before is not sent again.
    """
    keys = [AnswerCache.key(model_name, effort, system, p) if cache else "" for p in prompts]
    if client is None and any(cache is None or k not in cache for k in keys):
        client = make_client()
    stopped = threading.Event()

    def run(job):
        prompt, key = job
        if cache is not None:
            saved = cache.get(key)
            if saved is not None:
                return saved[0], saved[1], ""
        if stopped.is_set():
            raise AdjudicationError("stopped after an earlier rejection")
        try:
            text, stop_reason, error, used = _ask(client, model_name, effort, prompt, system)
        except AdjudicationError:
            stopped.set()
            raise
        if usage is not None and used is not None:
            usage.add(used)
        if cache is not None and not error:
            cache.put(key, text, stop_reason)
        return text, stop_reason, error

    prompts = list(zip(prompts, keys, strict=True))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = pool.map(run, prompts)
        if progress:
            from tqdm import tqdm

            results = tqdm(results, total=len(prompts), desc=desc, unit="item")
        return list(results)


def _decide(
    text: str, stop_reason: str, allowed: dict[str, int]
) -> tuple[str, float, str, str]:
    """Apply the invariant: (loinc or ABSTAIN, input rank or NaN, outcome, rationale)."""
    if stop_reason == "error":
        return ABSTAIN, float("nan"), "error", ""
    if stop_reason == "refusal":
        return ABSTAIN, float("nan"), "refusal", ""
    if stop_reason == "max_tokens":
        return ABSTAIN, float("nan"), "truncated", ""
    choice, rationale = parse_response(text)
    if choice is None:
        return ABSTAIN, float("nan"), "unparsed", ""
    code = enforce_candidate_set(choice, set(allowed))
    if choice.strip() == ABSTAIN:
        return ABSTAIN, float("nan"), "abstain", rationale
    if code == ABSTAIN:
        return ABSTAIN, float("nan"), "out_of_set", rationale
    return code, float(allowed[code]), "chosen", rationale


def adjudicate(
    candidates: pd.DataFrame,
    items: pd.DataFrame,
    catalog: pd.DataFrame,
    queries: list[str] | None = None,
    model_name: str = DEFAULT_MODEL,
    top_n: int = DEFAULT_TOP_N,
    effort: str = DEFAULT_EFFORT,
    client=None,
    workers: int = 4,
    progress: bool = False,
    usage: Usage | None = None,
    cache: AnswerCache | None = None,
    system: str = SYSTEM_PROMPT,
    keep_first_from: float | None = None,
) -> pd.DataFrame:
    """One row per query at rank 1: the chosen candidate code or ABSTAIN.

    candidates: long table with CANDIDATE_COLUMNS (any stage's output); only
    the top_n per query are shown to the model. items: label, fluid, category
    per query_idx (row position). catalog: loinc + LONG_COMMON_NAME. queries:
    optional normalised query text per query_idx, shown alongside the raw
    label. A `display` column in candidates, when present, replaces the long
    common name as each candidate's text (family_retrieval.group_for_display).
    A `note` column adds a short text after each code (e.g. the reranker's
    score), and an `item_note` column ("\n"-separated lines, the same on every
    row of an item) adds lines about the item after its fields.
    client: anything with `.messages.create(...)` returning a Message;
    defaults to the real client built from ANTHROPIC_API_KEY. `usage`, when
    given, accumulates the token counts of every call. system: the system
    prompt, SYSTEM_PROMPT or PIPELINE_SYSTEM_PROMPT (see PROMPTS).
    keep_first_from: when given, an item whose first candidate's `score` is at
    least this keeps that code (outcome `kept_first`) and is not sent to the
    model. Meant for scores that read as probabilities, such as the learned
    reranker's; off by default.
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
    if queries is not None and len(queries) != len(items):
        raise ValueError("queries must have one entry per item")

    shown = candidates[candidates["rank"] <= top_n].sort_values(["query_idx", "rank"])
    jobs: list[tuple[int, str, dict[str, int]]] = []
    kept = []
    for q, group in shown.groupby("query_idx", sort=True):
        if keep_first_from is not None and group["score"].iloc[0] >= keep_first_from:
            kept.append((int(q), 1, group["loinc"].iloc[0], float(group["rank"].iloc[0]),
                         "kept_first", "", ""))
            continue
        row = items.iloc[int(q)]
        codes = group["loinc"].tolist()
        # a table prepared by `lablink family-prep` may carry its own candidate text
        texts = group["display"].tolist() if "display" in group else names.loc[codes].tolist()
        shown_text = list(zip(codes, texts, strict=True))
        if "note" in group:
            shown_text = [(c, t, _field(n)) for (c, t), n in
                          zip(shown_text, group["note"], strict=True)]
        notes = _field(group["item_note"].iloc[0]).split("\n") if "item_note" in group else None
        prompt = build_prompt(
            row["label"], row.get("fluid"), row.get("category"),
            queries[int(q)] if queries is not None else None, shown_text, notes,
        )
        jobs.append((int(q), prompt, {c: r for c, r in zip(codes, group["rank"], strict=True)}))

    answers = ask_all(
        [prompt for _, prompt, _ in jobs], model_name, effort, system=system, client=client,
        workers=workers, progress=progress, usage=usage, cache=cache,
    )
    rows = []
    for (q, _, allowed), (text, stop_reason, error) in zip(jobs, answers, strict=True):
        code, input_rank, outcome, rationale = _decide(text, stop_reason, allowed)
        raw = error if outcome == "error" else text
        rows.append((q, 1, code, input_rank, outcome, rationale, raw))
    out = pd.DataFrame(rows + kept, columns=ADJUDICATE_COLUMNS)
    out = out.sort_values("query_idx", kind="stable").reset_index(drop=True)
    out["input_rank"] = out["input_rank"].astype("float")
    return out


def summarise(adjudicated: pd.DataFrame, gold: pd.Series) -> dict:
    """recall@1, abstention rate and precision when answering, over scorable queries.

    Queries without a gold code are excluded, as everywhere else. An
    abstention is any rank-1 row whose loinc is ABSTAIN, whatever its outcome.
    """
    top1 = adjudicated[adjudicated["rank"].eq(1)].set_index("query_idx")
    scorable = gold.dropna()
    scored = top1.loc[top1.index.intersection(scorable.index)]
    n = int(len(scored))
    answered = scored[scored["loinc"].ne(ABSTAIN)]
    correct = int((answered["loinc"] == scorable.loc[answered.index]).sum())
    return {
        "n_scorable_adjudicated": n,
        "recall_at_1": correct / n if n else float("nan"),
        "abstention_rate": (n - len(answered)) / n if n else float("nan"),
        "n_answered": int(len(answered)),
        "precision_answered": correct / len(answered) if len(answered) else float("nan"),
        "outcomes": {k: int(v) for k, v in scored["outcome"].value_counts().sort_index().items()},
    }
