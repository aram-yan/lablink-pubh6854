"""Build the report draft: fill every number and table from the files in results/.

    python tools/report/build_report.py [--results-dir results] [--out docs/report/build/report.md]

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
    """Read-only access to results/ and the split file, with one error type for 'not yet'."""

    def __init__(self, results_dir: Path, split_path: Path):
        self.dir, self.split_path = Path(results_dir), Path(split_path)
        self.read: set[str] = set()

    def _path(self, name: str) -> Path:
        path = self.split_path if name == "split.json" else self.dir / name
        if not path.exists():
            raise Pending(f"needs results/{name}" if name != "split.json" else f"needs {path}")
        self.read.add(str(path))
        return path

    def json(self, name: str) -> dict:
        return json.loads(self._path(name).read_text())

    def tsv(self, name: str) -> list[dict[str, str]]:
        with self._path(name).open(newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    def row(self, name: str, **match: str) -> dict[str, str]:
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
    if "absent_by_status_classtype" not in ceiling:  # `lablink errors` ran without the LOINC table
        raise Pending("needs the LOINC release (reproduce.sh --full) for the status of absent codes")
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


# ---- rendering and checks

COMMENT = re.compile(r"<!--.*?-->\n?", re.DOTALL)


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
]
_ALLOWED_PATTERNS = re.compile(
    r"^\s*\d+\.\s|recall@\d+|precision@\d+|top \d+|ranked \d+ to"
    r"|rank[- ]\d+(?:\s*(?:to|-|–)\s*\d+)?"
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
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/report/build/report.md"))
    args = parser.parse_args()

    template = args.source.read_text()
    results = Results(args.results_dir, args.split)
    text, pending = render(template, results)
    stamp = (f"<!-- Built by tools/report/build_report.py from {args.source} on "
             f"{date.today().isoformat()}. Edit the source, not this file. -->\n\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(stamp + text)

    print(f"wrote {args.out}")
    print("read:", ", ".join(sorted(Path(p).name for p in results.read)))
    counts = markers(template)
    print("markers in the source:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
          or "none")
    if pending:
        pending = list(dict.fromkeys(pending))
        print(f"pending values ({len(pending)}):")
        for line in pending:
            print("  ", line)
    typed = typed_numbers(template)
    if typed:
        print(f"digits typed into the prose ({len(typed)}); use a placeholder or ALLOWED_TEXT:")
        for line_no, token in typed:
            print(f"   line {line_no}: {token}")


if __name__ == "__main__":
    main()
