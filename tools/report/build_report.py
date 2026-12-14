"""Build the report draft: fill every number and table from the files in results/.

    python tools/report/build_report.py [--results-dir results] [--results-dir OTHER/results]
                                        [--out docs/report/build/report.md]

The source is docs/report/report.md. In it, {{name}} is a number or a setting
and {{table:name}} a table. Each is defined below together with the file it is
read from, so no result in the report is typed by hand (CLAUDE.md: numbers in
the report come from files in results/ produced by code in this repo).

A value whose file or row does not exist yet is written as a visible
[PENDING: ...] marker, so the draft builds before every result is in and fills
itself in once the file appears (the LLM stage on the test items, the review
threshold of issue 3). A name that is not defined here stops the build.

The source also carries hand-written markers, counted by the build:
[PENDING: ...] a result that is not in yet, [DECIDE: ...] a team decision,
[ISABEL: ...] a part Isabel writes, [CHECK: ...] a statement to verify,
[CITE: ...] a reference to add or verify, [DRAFT: ...] a point still to
be written out.

Files are looked up in each --results-dir in turn, so results built on another
branch's worktree (the final lists and LLM runs of the near-codes branch, under
results/dictionary_apply/) are found where they were made.

The build warns about digits typed into the prose outside {{...}}, code spans,
markers, the reference list and the names in ALLOWED_TEXT.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path

PLACEHOLDER = re.compile(r"\{\{\s*(table:)?([A-Za-z0-9_]+)\s*\}\}")
MARKER = re.compile(r"\[(PENDING|DECIDE|ISABEL|CHECK|CITE|DRAFT):[^\]]*\]")
_MARKER_BOLD = re.compile(
    r"(?:\*\*)?(\[(?:PENDING|DECIDE|ISABEL|CHECK|CITE|DRAFT):[^\]]*\])(?:\*\*)?"
)


class Pending(Exception):
    """The file or row a value is read from does not exist yet."""


class Results:
    """Read-only access to results/ and the split file, with one error type for 'not yet'.

    `results_dir` may be one folder or several; a file is read from the first that has it.
    """

    def __init__(self, results_dir: Path | list[Path], split_path: Path):
        dirs = results_dir if isinstance(results_dir, (list, tuple)) else [results_dir]
        self.dirs = [Path(d) for d in dirs]
        self.split_path = Path(split_path)
        self.read: set[str] = set()

    def _path(self, name: str) -> Path:
        if name == "split.json":
            if not self.split_path.exists():
                raise Pending(f"needs {self.split_path}")
            self.read.add(str(self.split_path))
            return self.split_path
        for folder in self.dirs:
            path = folder / name
            if path.exists():
                self.read.add(str(path))
                return path
        raise Pending(f"needs results/{name}")

    def json(self, name: str) -> dict:
        return json.loads(self._path(name).read_text())

    def tsv(self, name: str) -> list[dict[str, str]]:
        with self._path(name).open(newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    def row(self, name: str, **match: str) -> dict[str, str]:
        return self.row_where(name, match)

    def row_where(self, name: str, match: dict[str, str]) -> dict[str, str]:
        for row in self.tsv(name):
            if all(row.get(k) == v for k, v in match.items()):
                return row
        where = ", ".join(f"{k} {v}" for k, v in match.items())
        raise Pending(f"needs a row with {where} in results/{name}")


# ---- formatting

def count(v) -> str:
    return f"{int(float(v)):,}"


def prop(v) -> str:
    v = float(v)
    return "n/a" if math.isnan(v) else f"{v:.3f}"


def share(v) -> str:
    return f"{100 * float(v):.0f}%"


def pvalue(v) -> str:
    v = float(v)  # compare_sample.py writes p rounded to 4 decimals
    return "< 0.0001" if v < 0.0001 else f"{v:.4f}"


def _num(v: str) -> float:
    return float(v) if v not in ("", None) else float("nan")


# ---- what the report reports

DEV, TEST = "dev", "test"
SPLIT_TABLE = "ablation_by_split.tsv"

# rows of the ablation tables, in pipeline order: (run, stage shown, configuration shown)
ABLATION_RUNS = [
    ("retrieval_v1", "Dense retrieval, first version",
     "before LOINC synonyms and specimen words were added"),
    ("retrieval", "Dense retrieval", "MiniLM embeddings, FAISS"),
    ("hybrid", "Hybrid retrieval", "BM25 fused with dense (RRF)"),
    ("rerank", "Rerank of dense", "cross-encoder"),
    ("rerank_hybrid", "Rerank of hybrid", "cross-encoder; input of the LLM stages"),
    ("llm_cascade_haiku_dev", "LLM ranking (experimental)", "Claude Haiku 5.5, two rounds"),
    ("adjudicate_dev", "LLM adjudication", "Claude Sonnet 5.5"),
    ("adjudicate_haiku_dev", "LLM adjudication", "Claude Haiku 5.5"),
    # [DECIDE] the local open-weights runs are in the same table:
    # ("adjudicate_local_gemma4-12b_dev", "LLM adjudication", "gemma4:12b, local"),
    # ("adjudicate_local_qwen3-5-9b_dev", "LLM adjudication", "qwen3.5:9b, local"),
]
LLM_STAGES = ("llm_rank", "adjudicate")

# paired comparisons on the dev items: (model_a, model_b) as written by compare_sample.py
PAIRS = [
    ("claude-sonnet-5-5", "reranker top 1"),
    ("claude-haiku-5-5", "reranker top 1"),
    ("claude-sonnet-5-5", "claude-haiku-5-5"),
]
SHOWN = {"claude-sonnet-5-5": "Claude Sonnet 5.5", "claude-haiku-5-5": "Claude Haiku 5.5",
         "reranker top 1": "reranker top 1"}


def split_value(run: str, part: str, column: str) -> Callable[[Results], str]:
    def get(r: Results) -> str:
        v = _num(r.row(SPLIT_TABLE, run=run, part=part)[column])
        return prop(v)
    return get


def stage_on_test(model: str, column: str) -> Callable[[Results], str]:
    """An LLM run on the test items, whatever its run name: found by stage, model and part."""
    def get(r: Results) -> str:
        return prop(_num(r.row(SPLIT_TABLE, stage="adjudicate", model=model, part=TEST)[column]))
    return get


def pair_value(a: str, b: str, column: str, fmt=count) -> Callable[[Results], str]:
    def get(r: Results) -> str:
        n = str(r.json("split.json")["n_dev"])
        return fmt(r.row("local_sample_pairs.tsv", n=n, model_a=a, model_b=b)[column])
    return get


def _loinc_version(r: Results) -> str:
    # the LOINC zip the run read, else the release named in the catalog file
    # (reproduce.sh without LOINC uses reproduction/catalog_codes_Loinc_<version>.parquet)
    ceiling = r.json("recall_ceiling.json")
    paths = " ".join(str(ceiling.get(k) or "") for k in ("loinc_table", "catalog"))
    found = re.search(r"Loinc_([0-9]+(?:\.[0-9]+)*)(?:\.zip|\.parquet|/|\b)", paths)
    if not found:
        raise Pending("needs the LOINC release in results/recall_ceiling.json")
    return found.group(1)


def _metrics(run: str, key: str, fmt=str) -> Callable[[Results], str]:
    return lambda r: fmt(r.json(f"metrics_{run}.json")[key])


def _calibration(key: str, fmt=count) -> Callable[[Results], str]:
    """A value of the one reviewer pair in the summary of `lablink annotations check`."""
    def get(r: Results) -> str:
        pairs = r.json("annotation_check.json").get("agreement") or []
        if len(pairs) != 1:
            raise Pending("needs one reviewer pair in results/annotation_check.json")
        return fmt(pairs[0][key])
    return get


NUMBERS: dict[str, Callable[[Results], str]] = {
    # data and coverage
    "n_items": lambda r: count(r.json("coverage.json")["n_items"]),
    "n_scorable": lambda r: count(r.json("coverage.json")["n_with_loinc"]),
    "n_in_gold_without_loinc": lambda r: count(r.json("coverage.json")["n_in_gold_without_loinc"]),
    "n_absent_from_gold": lambda r: count(r.json("coverage.json")["n_absent_from_gold"]),
    "n_catalog": _metrics("retrieval", "n_catalog", count),
    "loinc_version": _loinc_version,
    "n_gold_absent": lambda r: count(r.json("recall_ceiling.json")["n_gold_absent"]),
    "ceiling": lambda r: prop(r.json("recall_ceiling.json")["ceiling"]),
    # split and leakage audit
    "split_seed": lambda r: str(r.json("split.json")["seed"]),
    "test_share": lambda r: share(r.json("split.json")["test_fraction"]),
    "n_dev": lambda r: count(r.json("split.json")["n_dev"]),
    "n_test": lambda r: count(r.json("split.json")["n_test"]),
    "leak_runs_checked": lambda r: count(r.json("leak_audit.json")["runs"]["checked"]),
    "twins_same_fields": lambda r: count(
        r.json("leak_audit.json")["twins"]["same_label_fluid_category"]["test_items_with_a_dev_twin"]),
    "twins_same_gold": lambda r: count(
        r.json("leak_audit.json")["twins"]["same_label_fluid_category"]["of_those_same_gold"]),
    # pipeline settings, as recorded by the runs
    "retrieval_model": _metrics("retrieval", "model"),
    "retrieval_k": _metrics("retrieval", "k"),
    "hybrid_model": _metrics("hybrid", "model"),
    "rerank_model": _metrics("rerank_hybrid", "model"),
    "adjudicate_model": _metrics("adjudicate_dev", "model"),
    "adjudicate_top_n": _metrics("adjudicate_dev", "top_n"),
    "adjudicate_effort": _metrics("adjudicate_dev", "effort"),
    "cascade_model": _metrics("llm_cascade_haiku_dev", "model"),
    "cascade_k": _metrics("llm_cascade_haiku_dev", "k"),
    # dev results
    "dev_retrieval_r1": split_value("retrieval", DEV, "recall@1"),
    "dev_rerank_hybrid_r1": split_value("rerank_hybrid", DEV, "recall@1"),
    "dev_rerank_hybrid_r5": split_value("rerank_hybrid", DEV, "recall@5"),
    "dev_rerank_hybrid_r20": split_value("rerank_hybrid", DEV, "recall@20"),
    "dev_rerank_hybrid_r50": split_value("rerank_hybrid", DEV, "recall@50"),
    "dev_sonnet_r1": split_value("adjudicate_dev", DEV, "recall@1"),
    "dev_sonnet_abstain": split_value("adjudicate_dev", DEV, "abstention_rate"),
    "dev_sonnet_precision": split_value("adjudicate_dev", DEV, "precision_answered"),
    "dev_sonnet_out_of_set": lambda r: count(
        r.json("metrics_adjudicate_dev.json")["outcomes"].get("out_of_set", 0)),
    "dev_haiku_r1": split_value("adjudicate_haiku_dev", DEV, "recall@1"),
    "dev_haiku_precision": split_value("adjudicate_haiku_dev", DEV, "precision_answered"),
    "dev_cascade_r1": split_value("llm_cascade_haiku_dev", DEV, "recall@1"),
    "dev_cascade_r5": split_value("llm_cascade_haiku_dev", DEV, "recall@5"),
    # paired comparisons on dev
    "sonnet_vs_rerank_only_sonnet": pair_value("claude-sonnet-5-5", "reranker top 1", "a_only"),
    "sonnet_vs_rerank_only_rerank": pair_value("claude-sonnet-5-5", "reranker top 1", "b_only"),
    "sonnet_vs_rerank_p": pair_value("claude-sonnet-5-5", "reranker top 1", "p_exact", pvalue),
    "sonnet_vs_haiku_only_sonnet": pair_value("claude-sonnet-5-5", "claude-haiku-5-5", "a_only"),
    "sonnet_vs_haiku_only_haiku": pair_value("claude-sonnet-5-5", "claude-haiku-5-5", "b_only"),
    "sonnet_vs_haiku_p": pair_value("claude-sonnet-5-5", "claude-haiku-5-5", "p_exact", pvalue),
    # what the reranker moved (all scorable items, measured before the split)
    "moved_6_50": lambda r: count(r.json("rerank_movement.json")["retrieval_gold_rank_6_50"]),
    "moved_6_50_to_top1": lambda r: count(r.json("rerank_movement.json")["moved_6_50_to_top1"]),
    "moved_6_50_to_top5": lambda r: count(r.json("rerank_movement.json")["moved_6_50_to_top5"]),
    "lost_top1_after_rerank": lambda r: count(
        r.json("rerank_movement.json")["retrieval_top1_lost_after_rerank"]),
    "gold_beyond_50": lambda r: count(r.json("rerank_movement.json")["gold_beyond_50_unchanged"]),
    "movement_n": lambda r: count(r.json("rerank_movement.json")["n_scorable"]),
    # human review: agreement routing
    "routing_best_precision": lambda r: prop(max(
        _num(row["precision_auto_accepted"]) for row in r.tsv("checkpoint_routing_dev.tsv"))),
    # hand-made error categories: the two reviewers on the calibration items
    "calibration_n": _calibration("n"),
    "calibration_n_agree": _calibration("n_agree"),
    "calibration_kappa": _calibration("kappa", prop),
    # pending until the LLM stage is run once on the test items
    "test_sonnet_r1": stage_on_test("claude-sonnet-5-5", "recall@1"),
    "test_sonnet_abstain": stage_on_test("claude-sonnet-5-5", "abstention_rate"),
    "test_sonnet_precision": stage_on_test("claude-sonnet-5-5", "precision_answered"),
    "test_rerank_hybrid_r1": split_value("rerank_hybrid", TEST, "recall@1"),
    # pending until issue 3 is done (file named in the issue)
    "threshold_best_precision": lambda r: prop(
        r.json("threshold_rerank_hybrid.json")["best"]["precision"]),
    "threshold_best_n_auto": lambda r: count(
        r.json("threshold_rerank_hybrid.json")["best"]["n_auto"]),
}


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cells) + " |" for cells in rows]
    return "\n".join(lines)


def _ablation_rows(r: Results, part: str) -> list[list[str]]:
    by_run = {row["run"]: row for row in r.tsv(SPLIT_TABLE) if row["part"] == part}
    rows = []
    for run, stage, config in ABLATION_RUNS:
        row = by_run.get(run)
        if row is None:
            continue
        cells = [prop(_num(row[c])) for c in ("recall@1", "recall@5", "recall@20", "recall@50")]
        cells = ["–" if c == "n/a" else c for c in cells]
        rows.append([stage, config, count(row["n_scorable"]), *cells,
                     prop(_num(row["abstention_rate"])), prop(_num(row["precision_answered"]))])
    return rows


ABLATION_HEADER = ["Stage", "Configuration", "Items", "recall@1", "recall@5", "recall@20",
                   "recall@50", "No answer", "Precision when answering"]


def table_ablation_dev(r: Results) -> str:
    rows = _ablation_rows(r, DEV)
    if not rows:
        raise Pending(f"needs dev rows in results/{SPLIT_TABLE}")
    return _md_table(ABLATION_HEADER, rows)


def table_ablation_test(r: Results) -> str:
    rows = _ablation_rows(r, TEST)
    if not rows:
        raise Pending(f"needs test rows in results/{SPLIT_TABLE}")
    if not any(row["stage"] in LLM_STAGES for row in r.tsv(SPLIT_TABLE) if row["part"] == TEST):
        rows.append(["LLM stage", "[PENDING: run once on the test items]", "", "", "", "", "",
                     "", ""])
    return _md_table(ABLATION_HEADER, rows)


def table_paired_dev(r: Results) -> str:
    n = str(r.json("split.json")["n_dev"])
    rows = []
    for a, b in PAIRS:
        row = r.row("local_sample_pairs.tsv", n=n, model_a=a, model_b=b)
        rows.append([SHOWN[a], SHOWN[b], count(row["a_correct"]), count(row["b_correct"]),
                     count(row["a_only"]), count(row["b_only"]), pvalue(row["p_exact"])])
    return _md_table(["A", "B", "A right", "B right", "Only A right", "Only B right",
                      "Exact p, two-sided"], rows)


def table_routing_dev(r: Results) -> str:
    rows = [[row["design"], count(row["auto_accepted"]), count(row["wrong_auto_accepted"]),
             prop(row["precision_auto_accepted"]), count(row["routed_to_person"])]
            for row in r.tsv("checkpoint_routing_dev.tsv")]
    return _md_table(["Accept the LLM code unread when", "Accepted unread", "Wrong among them",
                      "Precision", "Sent to a person"], rows)


def table_ceiling_absent(r: Results) -> str:
    ceiling = r.json("recall_ceiling.json")
    if "absent_by_status_classtype" not in ceiling:  # `lablink errors` had no LOINC table
        raise Pending("needs the LOINC release (reproduce.sh --full): status of the absent codes")
    rows = [[row["status"], str(row["classtype"]), count(row["n"])]
            for row in ceiling["absent_by_status_classtype"]]
    missing = r.json("recall_ceiling.json").get("n_absent_not_in_loinc_release", 0)
    rows.append(["not in the release", "", count(missing)])
    return _md_table(["LOINC status", "Class type", "Gold codes"], rows)


TABLES: dict[str, Callable[[Results], str]] = {
    "ablation_dev": table_ablation_dev,
    "ablation_test": table_ablation_test,
    "paired_dev": table_paired_dev,
    "routing_dev": table_routing_dev,
    "ceiling_absent": table_ceiling_absent,
}


# ---- the final pipeline (dictionary, learned reranker, local LLM with keep-first)
# Built on the near-codes branch (pull request 14): results/dictionary_apply/.
# The test protocol, including which run is the main result, was committed in
# tools/dictionary/score_prompt_runs.py before any test item was scored.

FINAL_TABLE = "dictionary_apply/ablation/ablation_by_split.tsv"
LEARNED_RUN = "learned_rerank_final"
FINAL_RUN = "adjudicate_local_gemma4-31b_final_plain_nonotes_keepfirst"
FINAL_METRICS = f"dictionary_apply/ablation/metrics_{FINAL_RUN}.json"
PROMPT_DIR = "dictionary_apply/llm_prompt/"
DICTIONARY = "dictionary/approved.tsv"

# run names in the prompt tables of score_prompt_runs.py
BASE = "learned reranker + cues, no LLM"
PLAIN = "gemma4:31b, plain prompt, no notes"
NOTES = "gemma4:31b, plain prompt, with notes"
PIPE = "gemma4:31b, pipeline prompt, with notes"
KEEP = {DEV: ", reranker's first code when confident (by fold)",
        TEST: ", reranker's first code from 0.4"}
SHOWN_RUN = {BASE: "Learned reranker alone", PLAIN: "LLM, usual prompt without notes"}


def _prompt_file(kind: str, part: str) -> str:
    """prompt_runs.tsv, prompt_runs_pairs.tsv, prompt_runs_by_score.tsv; _test for the test part."""
    return f"{PROMPT_DIR}prompt_runs{kind}{'_test' if part == TEST else ''}.tsv"


def _run(label: str, part: str, keep: bool = False) -> str:
    return label + (KEEP[part] if keep else "")


def final_value(run: str, part: str, column: str) -> Callable[[Results], str]:
    def get(r: Results) -> str:
        return prop(_num(r.row_where(FINAL_TABLE, {"run": run, "part": part})[column]))
    return get


def _pair(r: Results, part: str, a: str, b: str) -> dict[str, str]:
    """A row of the pair table with run A = a and run B = b, whichever order it was written in."""
    name = _prompt_file("_pairs", part)
    for row in r.tsv(name):
        if (row["run A"], row["run B"]) == (a, b):
            return {"a": row["right A"], "b": row["right B"], "a_only": row["only A right"],
                    "b_only": row["only B right"], "p": row["p (exact sign test)"]}
        if (row["run A"], row["run B"]) == (b, a):
            return {"a": row["right B"], "b": row["right A"], "a_only": row["only B right"],
                    "b_only": row["only A right"], "p": row["p (exact sign test)"]}
    raise Pending(f"needs the pair {a} / {b} in results/{name}")


# (key, run A, keep A, run B, keep B, shown)
FINAL_PAIRS = [
    ("main_vs_base", PLAIN, True, BASE, False,
     "LLM with keep-first (main) vs learned reranker alone"),
    ("main_vs_plain", PLAIN, True, PLAIN, False,
     "LLM with keep-first (main) vs the same LLM run without it"),
    ("plain_vs_base", PLAIN, False, BASE, False,
     "LLM, usual prompt without notes vs learned reranker alone"),
    ("notes_vs_plain", NOTES, False, PLAIN, False,
     "usual prompt with notes vs without notes"),
    ("pipe_vs_notes", PIPE, False, NOTES, False,
     "pipeline prompt vs usual prompt, both with notes"),
]


def final_pair(key: str, part: str, column: str, fmt=count) -> Callable[[Results], str]:
    _, a, keep_a, b, keep_b, _ = next(p for p in FINAL_PAIRS if p[0] == key)

    def get(r: Results) -> str:
        return fmt(_pair(r, part, _run(a, part, keep_a), _run(b, part, keep_b))[column])
    return get


def _shown_row(r: Results, part: str, run: str, items: str) -> dict[str, str]:
    return r.row_where(_prompt_file("", part), {"run": run, "items": items})


def shown_value(part: str, column: str, fmt=count) -> Callable[[Results], str]:
    """Items whose gold code was among the candidates shown to the LLM (the final lists)."""
    def get(r: Results) -> str:
        shown = _shown_row(r, part, BASE, "right code in the 20 shown")
        if column in ("share", "prop"):
            total = _shown_row(r, part, BASE, "all items")
            return (share if column == "share" else prop)(int(shown["n"]) / int(total["n"]))
        return fmt(shown[column])
    return get


def _bins(r: Results, part: str, run: str) -> list[dict[str, str]]:
    rows = [row for row in r.tsv(_prompt_file("_by_score", part))
            if row["run"] == run and " to " in row["first code's score"]]
    if not rows:
        raise Pending(f"needs score bands for {run} in results/{_prompt_file('_by_score', part)}")
    return rows


def band_value(part: str, run: str, which: str, column: str) -> Callable[[Results], str]:
    """`which` = top: the highest score band; low: the two lowest bands pooled (weighted by n)."""
    def get(r: Results) -> str:
        rows = _bins(r, part, run)
        rows = rows[-1:] if which == "top" else rows[:2]
        n = sum(int(row["n"]) for row in rows)
        if column == "n":
            return count(n)
        return prop(sum(float(row[column]) * int(row["n"]) for row in rows) / n)
    return get


def _metric_final(key: str) -> Callable[[Results], str]:
    def get(r: Results) -> str:
        value = r.json(FINAL_METRICS)
        for part in key.split("."):
            value = value[part]
        return str(value)
    return get


def _lost(part: str, upper: str | None, lower: str) -> Callable[[Results], str]:
    """Items between two recall cut-offs of the learned reranker (upper None: all items)."""
    def get(r: Results) -> str:
        row = r.row_where(FINAL_TABLE, {"run": LEARNED_RUN, "part": part})
        n = int(row["n_scorable"])
        hi = round(n * float(row[upper])) if upper else n
        return count(hi - round(n * float(row[lower])))
    return get


def _keep_first_dev(r: Results) -> str:
    """'chosen on the other folds: 0.4, 0.4, ...' -> '0.4 in every fold' or the list."""
    chosen = [x.strip() for x in _metric_final("keep_first_from.dev")(r).split(":")[-1].split(",")]
    return f"{chosen[0]} in every fold" if len(set(chosen)) == 1 else ", ".join(chosen)


def _dictionary_kind(*kinds: str) -> Callable[[Results], str]:
    return lambda r: count(sum(1 for row in r.tsv(DICTIONARY) if not kinds or row["kind"] in kinds))


def _threshold_targets(r: Results) -> str:
    targets = r.json("threshold_rerank_hybrid.json")["targets"]
    shown = [f"{float(t['precision']):.2f}" for t in targets if t["threshold"] is None]
    if len(shown) != len(targets):
        raise Pending("a precision target was reached; rewrite the sentence around it")
    return ", ".join(shown[:-1]) + " or " + shown[-1] if len(shown) > 1 else shown[0]


# hand-made error categories (Isabel's labels): the names shown on the labelling page
CATEGORY_NAMES = {
    "synonym": "Same test, different name",
    "specimen": "Right test, different sample",
    "axis": "Right test and sample, wrong kind of result",
    "cryptic": "Hospital name is too cryptic",
    "not_in_catalog": "Gold code not in the catalog",
    "gold_doubtful": "Gold mapping doubtful",
    "unclear": "Unclear",
}


def _categories(r: Results) -> list[dict]:
    return sorted(r.json("annotation_check.json")["categories"], key=lambda c: -int(c["n"]))


def _by_stage(r: Results) -> list[dict[str, str]]:
    return r.tsv("error_categories_by_stage.tsv")


def _by_stage_total(column: str) -> Callable[[Results], str]:
    return lambda r: count(sum(int(row[column]) for row in _by_stage(r)))


def _by_stage_cell(category: str, column: str, fmt=count) -> Callable[[Results], str]:
    def get(r: Results) -> str:
        for row in _by_stage(r):
            if row["error_category"] == category:
                return fmt(row[column])
        raise Pending(f"needs {category} in results/error_categories_by_stage.tsv")
    return get


def _fix_rate_total(r: Results) -> str:
    rows = _by_stage(r)
    return share(sum(int(x["n_fixed"]) for x in rows) / sum(int(x["n_retrieval_missed"])
                                                             for x in rows))


def _top_categories(k: int, what: str) -> Callable[[Results], str]:
    def get(r: Results) -> str:
        top = _categories(r)[:k]
        if what == "share":
            return share(sum(float(c["share"]) for c in top))
        names = [f"\u201c{CATEGORY_NAMES.get(c['category'], c['category']).lower()}\u201d"
                 for c in top]
        return ", ".join(names[:-1]) + " and " + names[-1]
    return get


NUMBERS.update({
    "built_date": lambda r: date.today().isoformat(),
    # final pipeline settings, as recorded by the runs
    "final_llm_model": _metric_final("model"),
    "final_top_n": _metric_final("top_n"),
    "final_effort": lambda r: {"no-think": "without thinking"}.get(
        _metric_final("effort")(r), _metric_final("effort")(r)),
    "keep_first": _metric_final("keep_first_from.test"),
    "keep_first_dev": _keep_first_dev,
    # label dictionary (approved rows, rebuilt from the committed decisions)
    "dict_rows": _dictionary_kind(),
    "dict_terms": _dictionary_kind("abbreviation", "spelling", "synonym"),
    "dict_specimen_defaults": _dictionary_kind("specimen default"),
    "dict_relations": _dictionary_kind("narrower analyte", "broader analyte", "not a synonym"),
    # the climb, dev and test
    "dev_hybrid_r1": split_value("hybrid", DEV, "recall@1"),
    "test_retrieval_r1": split_value("retrieval", TEST, "recall@1"),
    "test_hybrid_r1": split_value("hybrid", TEST, "recall@1"),
    "test_rerank_hybrid_r5": split_value("rerank_hybrid", TEST, "recall@5"),
    "dev_learned_r1": final_value(LEARNED_RUN, DEV, "recall@1"),
    "dev_learned_r5": final_value(LEARNED_RUN, DEV, "recall@5"),
    "dev_learned_r20": final_value(LEARNED_RUN, DEV, "recall@20"),
    "dev_learned_r50": final_value(LEARNED_RUN, DEV, "recall@50"),
    "test_learned_r1": final_value(LEARNED_RUN, TEST, "recall@1"),
    "test_learned_r5": final_value(LEARNED_RUN, TEST, "recall@5"),
    "test_learned_r50": final_value(LEARNED_RUN, TEST, "recall@50"),
    "dev_final_r1": final_value(FINAL_RUN, DEV, "recall@1"),
    "dev_final_abstain": final_value(FINAL_RUN, DEV, "abstention_rate"),
    "dev_final_precision": final_value(FINAL_RUN, DEV, "precision_answered"),
    "test_final_r1": final_value(FINAL_RUN, TEST, "recall@1"),
    "test_final_abstain": final_value(FINAL_RUN, TEST, "abstention_rate"),
    "test_final_precision": final_value(FINAL_RUN, TEST, "precision_answered"),
    "dev_plain_r1": final_value("adjudicate_local_gemma4-31b_final_plain_nonotes", DEV, "recall@1"),
    "test_plain_r1": final_value("adjudicate_local_gemma4-31b_final_plain_nonotes", TEST,
                                 "recall@1"),
    "dev_plain_precision": final_value("adjudicate_local_gemma4-31b_final_plain_nonotes", DEV,
                                       "precision_answered"),
    "test_plain_precision": final_value("adjudicate_local_gemma4-31b_final_plain_nonotes", TEST,
                                        "precision_answered"),
    # gold code among the candidates shown to the LLM (final lists)
    "dev_shown_n": shown_value(DEV, "n"),
    "dev_shown_share": shown_value(DEV, "share"),
    "test_shown_n": shown_value(TEST, "n"),
    "test_shown_share": shown_value(TEST, "share"),
    "test_shown_prop": shown_value(TEST, "prop"),
    # reranker confidence bands, test
    "test_top_band_n": band_value(TEST, BASE, "top", "n"),
    "test_top_band_base": band_value(TEST, BASE, "top", "right share"),
    "test_top_band_llm": band_value(TEST, PLAIN, "top", "right share"),
    "test_low_band_n": band_value(TEST, BASE, "low", "n"),
    "test_low_band_base": band_value(TEST, BASE, "low", "right share"),
    "test_low_band_llm": band_value(TEST, PLAIN, "low", "right share"),
    # human review: margin threshold (issue 3, Isabel)
    "threshold_targets": _threshold_targets,
    "threshold_min_auto": lambda r: count(r.json("threshold_rerank_hybrid.json")["min_auto"]),
    "threshold_best_threshold": lambda r: (
        f"{float(r.json('threshold_rerank_hybrid.json')['best']['threshold']):.2f}"),
    # error categories (Isabel's labels) and what the cross-encoder fixed (issue 4)
    "n_misses": lambda r: count(r.json("annotation_check.json")["n_labelled"]),
    "n_categories": lambda r: count(len(_categories(r))),
    "top3_names": _top_categories(3, "names"),
    "top3_share": _top_categories(3, "share"),
    "fixed_total": _by_stage_total("n_fixed"),
    "still_missing_total": _by_stage_total("n_still_missing"),
    "fix_rate_total": _fix_rate_total,
    "new_misses_after_rerank": lambda r: count(
        r.json("rerank_movement.json")["retrieval_top5_lost_after_rerank"]),
    "misses_after_rerank": lambda r: count(len(r.tsv("errors_rerank.tsv"))),
    "axis_fix_rate": _by_stage_cell("axis", "fix_rate", share),
    "synonym_fix_rate": _by_stage_cell("synonym", "fix_rate", share),
    "not_in_catalog_fixed": _by_stage_cell("not_in_catalog", "n_fixed"),
    "cryptic_misses": _by_stage_cell("cryptic", "n_retrieval_missed"),
    "cryptic_still_missing": _by_stage_cell("cryptic", "n_still_missing"),
    "n_gold_doubtful": lambda r: count(next(
        (c["n"] for c in _categories(r) if c["category"] == "gold_doubtful"), 0)),
    "n_label_not_in_catalog": lambda r: count(next(
        (c["n"] for c in _categories(r) if c["category"] == "not_in_catalog"), 0)),
    "misses_gold_absent": lambda r: count(sum(
        1 for row in r.tsv("errors_retrieval.tsv") if row["gold_in_catalog"] == "False")),
    # where the final lists lose the gold code, from the learned reranker's recall
    "dev_21_50": _lost(DEV, "recall@50", "recall@20"),
    "dev_not_in_50": _lost(DEV, None, "recall@50"),
    "test_21_50": _lost(TEST, "recall@50", "recall@20"),
    "test_not_in_50": _lost(TEST, None, "recall@50"),
    # the learned reranker's most confident band, dev
    "top_band_label": lambda r: _bins(r, DEV, BASE)[-1]["first code's score"],
    "dev_top_band_n": band_value(DEV, BASE, "top", "n"),
    "dev_top_band_base": band_value(DEV, BASE, "top", "right share"),
    "dev_top_band_share": lambda r: share(
        int(_bins(r, DEV, BASE)[-1]["n"]) / int(r.json("split.json")["n_dev"])),
})
for _key, *_ in FINAL_PAIRS:
    for _part in (DEV, TEST):
        NUMBERS[f"{_part}_{_key}_a_only"] = final_pair(_key, _part, "a_only")
        NUMBERS[f"{_part}_{_key}_b_only"] = final_pair(_key, _part, "b_only")
        NUMBERS[f"{_part}_{_key}_p"] = final_pair(_key, _part, "p", pvalue)


def _rows_for(r: Results, part: str, spec: list[tuple[str, str, str, str]]) -> list[list[str]]:
    rows = []
    for table, run, stage, config in spec:
        try:
            row = r.row_where(table, {"run": run, "part": part})
        except Pending:
            continue
        cells = [prop(_num(row.get(c, ""))) for c in ("recall@1", "recall@5", "recall@20",
                                                       "recall@50")]
        cells = ["–" if c == "n/a" else c for c in cells]
        rows.append([stage, config, count(row["n_scorable"]), *cells,
                     prop(_num(row["abstention_rate"])), prop(_num(row["precision_answered"]))])
    return rows


CLIMB = [
    (SPLIT_TABLE, "retrieval_v1", "Dense retrieval, first version",
     "before LOINC synonyms and specimen words"),
    (SPLIT_TABLE, "retrieval", "Dense retrieval", "MiniLM embeddings, FAISS"),
    (SPLIT_TABLE, "hybrid", "Hybrid retrieval", "BM25 fused with dense (RRF)"),
    (SPLIT_TABLE, "rerank", "Rerank of dense", "cross-encoder"),
    (SPLIT_TABLE, "rerank_hybrid", "Rerank of hybrid", "cross-encoder"),
    (FINAL_TABLE, LEARNED_RUN, "Learned reranker",
     "dictionary queries, hybrid, cross-encoder, learned reranker, result-type cues"),
    (FINAL_TABLE, FINAL_RUN, "LLM adjudication (main)",
     "local LLM, usual prompt without notes, keep-first"),
]


def table_climb(part: str) -> Callable[[Results], str]:
    def get(r: Results) -> str:
        rows = _rows_for(r, part, CLIMB)
        if not rows:
            raise Pending(f"needs {part} rows in results/{SPLIT_TABLE}")
        return _md_table(ABLATION_HEADER, rows)
    return get


PROMPT_RUNS = [
    (LEARNED_RUN, "Learned reranker alone (no LLM)"),
    ("adjudicate_local_gemma4-31b_final_plain_nonotes", "Usual prompt, no notes"),
    ("adjudicate_local_gemma4-31b_final_plain_notes", "Usual prompt, with notes"),
    ("adjudicate_local_gemma4-31b_final_pipeline", "Pipeline prompt, with notes"),
    (FINAL_RUN, "Usual prompt, no notes, keep-first (main)"),
    ("adjudicate_local_gemma4-31b_final_plain_notes_keepfirst",
     "Usual prompt, with notes, keep-first"),
    ("adjudicate_local_gemma4-31b_final_pipeline_keepfirst",
     "Pipeline prompt, with notes, keep-first"),
]


def table_prompt_runs(r: Results) -> str:
    rows = []
    for run, shown in PROMPT_RUNS:
        cells = [shown]
        for part in (DEV, TEST):
            row = r.row_where(FINAL_TABLE, {"run": run, "part": part})
            cells += [prop(_num(row["recall@1"])), prop(_num(row["abstention_rate"])),
                      prop(_num(row["precision_answered"]))]
        rows.append(cells)
    return _md_table(["Run", "Dev recall@1", "Dev no answer", "Dev precision when answering",
                      "Test recall@1", "Test no answer", "Test precision when answering"], rows)


def table_pairs_final(r: Results) -> str:
    rows = []
    for _key, a, keep_a, b, keep_b, shown in FINAL_PAIRS:
        for part in (DEV, TEST):
            p = _pair(r, part, _run(a, part, keep_a), _run(b, part, keep_b))
            rows.append([shown, part, count(p["a"]), count(p["b"]), count(p["a_only"]),
                         count(p["b_only"]), pvalue(p["p"])])
    return _md_table(["A vs B", "Part", "A right", "B right", "Only A right", "Only B right",
                      "Exact p, two-sided"], rows)


def table_shown(r: Results) -> str:
    rows = []
    for part in (DEV, TEST):
        for items, label in (("right code in the 20 shown", "yes"),
                             ("right code not in the 20 shown", "no")):
            for run, shown in SHOWN_RUN.items():
                row = _shown_row(r, part, run, items)
                rows.append([part, label, count(row["n"]), shown, count(row["right"]),
                             count(row["near code"]), count(row["abstained"]),
                             count(row["another code"])])
    return _md_table(["Part", "Gold code among those shown", "Items", "Run", "Right",
                      "Near code", "Declined", "Another code"], rows)


def table_bands(r: Results) -> str:
    rows = []
    for part in (DEV, TEST):
        base, llm = _bins(r, part, BASE), _bins(r, part, PLAIN)
        for band, answer in zip(base, llm, strict=True):
            rows.append([part, band["first code's score"], count(band["n"]),
                         prop(band["right share"]), prop(answer["right share"]),
                         prop(answer["abstained share"])])
    return _md_table(["Part", "Reranker's score for its first code", "Items",
                      "Reranker alone right", "LLM right", "LLM declined"], rows)


EARLIER_LLM = [
    (SPLIT_TABLE, "adjudicate_dev", "LLM adjudication", "Claude Sonnet 5.5"),
    (SPLIT_TABLE, "adjudicate_haiku_dev", "LLM adjudication", "Claude Haiku 5.5"),
    (SPLIT_TABLE, "adjudicate_local_gemma4-12b_dev", "LLM adjudication", "gemma4:12b, local"),
    (SPLIT_TABLE, "adjudicate_local_qwen3-5-9b_dev", "LLM adjudication", "qwen3.5:9b, local"),
    (SPLIT_TABLE, "llm_cascade_haiku_dev", "LLM ranking (experimental)",
     "Claude Haiku 5.5, two rounds"),
]


def table_earlier_llm(r: Results) -> str:
    rows = _rows_for(r, DEV, EARLIER_LLM)
    if not rows:
        raise Pending(f"needs the dev LLM rows in results/{SPLIT_TABLE}")
    return _md_table(ABLATION_HEADER, rows)


def table_dictionary(r: Results) -> str:
    counts: dict[str, int] = {}
    for row in r.tsv(DICTIONARY):
        counts[row["kind"]] = counts.get(row["kind"], 0) + 1
    rows = [[kind, count(n)] for kind, n in sorted(counts.items(), key=lambda kv: -kv[1])]
    return _md_table(["Kind of entry", "Approved rows"], rows)


def table_error_categories(r: Results) -> str:
    rows = [[CATEGORY_NAMES.get(c["category"], c["category"]), f"`{c['category']}`",
             count(c["n"]), share(c["share"])] for c in _categories(r)]
    return _md_table(["Category", "Label", "Misses", "Share"], rows)


def table_error_by_stage(r: Results) -> str:
    rows = [[CATEGORY_NAMES.get(x["error_category"], x["error_category"]),
             count(x["n_retrieval_missed"]), count(x["n_rerank_missed"]), count(x["n_fixed"]),
             share(x["fix_rate"])] for x in _by_stage(r)]
    tot = {k: sum(int(x[k]) for x in _by_stage(r))
           for k in ("n_retrieval_missed", "n_rerank_missed", "n_fixed")}
    rows.append(["All categories", count(tot["n_retrieval_missed"]), count(tot["n_rerank_missed"]),
                 count(tot["n_fixed"]), share(tot["n_fixed"] / tot["n_retrieval_missed"])])
    return _md_table(["Category", "Misses after dense retrieval",
                      "Still missed after the cross-encoder", "Fixed", "Fixed share"], rows)


TABLES.update({
    "climb_dev": table_climb(DEV),
    "climb_test": table_climb(TEST),
    "prompt_runs": table_prompt_runs,
    "pairs_final": table_pairs_final,
    "shown_final": table_shown,
    "bands_final": table_bands,
    "earlier_llm_dev": table_earlier_llm,
    "dictionary": table_dictionary,
    "error_categories": table_error_categories,
    "error_by_stage": table_error_by_stage,
})


def short_name(path: str) -> str:
    """results/... for a result file wherever it lives, else the path as given."""
    s = str(path)
    i = s.rfind("results/")
    return s[i:] if i >= 0 else s


# ---- rendering and checks

COMMENT = re.compile(r"<!--.*?-->\n?", re.DOTALL)


CITATION = re.compile(r"\[(@[\w-]+(?:\s*;\s*@[\w-]+)*)\]")
REFERENCE_ENTRY = re.compile(r"^\[@([\w-]+)\]:[ \t]*(.+)$", re.M)


def number_citations(text: str) -> tuple[str, list[str]]:
    """Vancouver numbering: `[@key]` or `[@a; @b]` in the text becomes [1] or [1, 2]
    in order of first citation, and the `[@key]: entry` lines under "## References"
    become a numbered list in that order. Returns the text and the entries that are
    never cited (left out of the list). A cited key without an entry stops the build.
    """
    head, sep, refs = text.partition("\n## References")
    if not sep:
        return text, []
    entries = dict(REFERENCE_ENTRY.findall(refs))
    order: dict[str, int] = {}

    def cite(m: re.Match) -> str:
        keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
        missing = [k for k in keys if k not in entries]
        if missing:
            raise KeyError(f"cited but not in the reference list: {', '.join(missing)}")
        for k in keys:
            order.setdefault(k, len(order) + 1)
        return "[" + ", ".join(str(order[k]) for k in keys) + "]"

    head = CITATION.sub(cite, head)
    rest = re.sub(r"\n{3,}", "\n\n", REFERENCE_ENTRY.sub("", refs)).rstrip()
    listed = "\n".join(f"{n}. {entries[k]}" for k, n in sorted(order.items(), key=lambda x: x[1]))
    return f"{head}{sep}{rest}\n\n{listed}\n", [k for k in entries if k not in order]


def render(template: str, results: Results) -> tuple[str, list[str]]:
    """Fill every placeholder; return the text and the names left pending.

    HTML comments are notes for the authors: they are left out of the output
    and their placeholders are not filled.
    """
    template = COMMENT.sub("", template)
    unknown = [("table:" if t else "") + n for t, n in PLACEHOLDER.findall(template)
               if n not in (TABLES if t else NUMBERS)]
    if unknown:
        raise KeyError(f"not defined in build_report.py: {', '.join(sorted(set(unknown)))}")
    template, _ = number_citations(template)
    pending: list[str] = []

    def fill(m: re.Match) -> str:
        is_table, name = bool(m.group(1)), m.group(2)
        try:
            return (TABLES if is_table else NUMBERS)[name](results)
        except Pending as why:
            pending.append(f"{name}: {why}")
            return f"[PENDING: {name}, {why}]"

    text = PLACEHOLDER.sub(fill, template)
    text = _MARKER_BOLD.sub(r"**\1**", text)  # every marker in bold, once
    return text, pending


def markers(template: str) -> dict[str, int]:
    found: dict[str, int] = {}
    for kind in MARKER.findall(COMMENT.sub("", template)):
        found[kind] = found.get(kind, 0) + 1
    return found


# names and labels whose digits are not results
ALLOWED_TEXT = [
    "Sonnet 5.5", "Haiku 5.5", "Opus 5.5", "Fable 5.1", "Fable 5.2", "MIMIC-IV", "v2.2",
    "PUBH 6854", "MiniLM-L6-v2", "MiniLM-L-6-v2", "Fall 2026", "gemma4:12b", "qwen3.5:9b",
    "V100", "Gemini 4 Hydrogen",
    # figures quoted from Lin et al. 2010 (cited), not results of this project
    "884 mapped tests", "found 36 with", "and 4 mapped",
    # versions and dates of cited sources and of the model
    "version 2.0", "June 2022", "Gemma 4", "30.7B",
]
_ALLOWED_PATTERNS = re.compile(
    r"^\s*\d+\.\s|recall@\d+|precision@\d+|top \d+|ranked \d+ to"
    r"|rank[- ]\d+(?:\s*(?:to|-|–)\s*\d+)?"
    r"|#\d+"
)  # list numbers and the rank cut-offs that define the measures


def typed_numbers(template: str) -> list[tuple[int, str]]:
    """(line, text) for digits written into the prose instead of a placeholder."""
    found = []
    in_code = in_comment = False
    for i, line in enumerate(template.splitlines(), start=1):
        if line.startswith("## References"):
            break
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if in_comment or "<!--" in line:
            in_comment = "-->" not in line
            line = re.sub(r"<!--.*?(-->|$)", "", line)
            if in_comment:
                continue
        clean = PLACEHOLDER.sub("", line)
        clean = MARKER.sub("", clean)
        clean = CITATION.sub("", clean)
        clean = re.sub(r"`[^`]*`", "", clean)
        clean = re.sub(r"\]\([^)]*\)", "]", clean)
        for allowed in ALLOWED_TEXT:
            clean = clean.replace(allowed, "")
        clean = _ALLOWED_PATTERNS.sub("", clean)
        for m in re.finditer(r"(?<![\w.])\d[\d,.]*", clean):
            found.append((i, m.group(0)))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, default=Path("docs/report/report.md"))
    parser.add_argument("--results-dir", type=Path, action="append",
                        help="results folder, repeatable; first match wins (default: results)")
    parser.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/report/build/report.md"))
    args = parser.parse_args()

    template = args.source.read_text()
    results = Results(args.results_dir or [Path("results")], args.split)
    text, pending = render(template, results)
    read = sorted(short_name(p) for p in results.read)
    stamp = (f"<!-- Built by tools/report/build_report.py from {args.source} on "
             f"{date.today().isoformat()}. Edit the source, not this file.\n"
             f"Read: {', '.join(read)} -->\n\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(stamp + text)

    print(f"wrote {args.out}")
    extra = args.source.with_name("open_items.md")
    if extra.exists():  # suggested answers to the open items, for the review page
        built, extra_pending = render(extra.read_text(), results)
        (args.out.parent / extra.name).write_text(built)
        print(f"wrote {args.out.parent / extra.name}"
              + (f"; pending: {', '.join(extra_pending)}" if extra_pending else ""))
    print("read:", ", ".join(read))
    counts = markers(template)
    print("markers in the source:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
          or "none")
    if pending:
        pending = list(dict.fromkeys(pending))
        print(f"pending values ({len(pending)}):")
        for line in pending:
            print("  ", line)
    _, uncited = number_citations(COMMENT.sub("", template))
    if uncited:
        print(f"reference entries never cited, left out ({len(uncited)}): {', '.join(uncited)}")
    typed = typed_numbers(template)
    if typed:
        print(f"digits typed into the prose ({len(typed)}); use a placeholder or ALLOWED_TEXT:")
        for line_no, token in typed:
            print(f"   line {line_no}: {token}")


if __name__ == "__main__":
    main()
