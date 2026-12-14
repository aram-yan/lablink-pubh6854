"""Offline tests for tools/report/build_report.py, the report draft's number filler."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "build_report", ROOT / "tools" / "report" / "build_report.py"
)
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)


def _results(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "coverage.json").write_text(json.dumps({"n_items": 1622, "n_with_loinc": 1373}))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"seed": 7, "test_fraction": 0.3, "n_dev": 9, "n_test": 4}))
    return build.Results(results, split)


def test_render_fills_numbers_and_marks_what_is_not_in_yet(tmp_path):
    results = _results(tmp_path)
    template = (
        "<!-- {{not_a_name}} is ignored in a comment -->\n"
        "{{n_items}} items, {{n_scorable}} scored, {{test_share}} test.\n"
        "Catalog {{n_catalog}}. [DECIDE: something] and **[CHECK: once]**.\n"
    )
    text, pending = build.render(template, results)
    assert "1,622 items, 1,373 scored, 30% test." in text
    assert "not_a_name" not in text  # comments are notes for the authors
    # the metrics file is missing: a visible marker, listed as pending
    assert "**[PENDING: n_catalog, needs results/metrics_retrieval.json]**" in text
    assert pending == ["n_catalog: needs results/metrics_retrieval.json"]
    # hand-written markers come out bold exactly once
    assert "**[DECIDE: something]**" in text and "**[CHECK: once]**" in text
    assert "****" not in text
    assert build.markers(template) == {"DECIDE": 1, "CHECK": 1}


def test_render_refuses_a_name_that_is_not_defined(tmp_path):
    with pytest.raises(KeyError, match="nope, table:missing"):
        build.render("{{nope}} and {{table:missing}}", _results(tmp_path))


def test_typed_numbers_flags_results_written_by_hand_only():
    template = (
        "The LLM was right on 0.510 of items.\n"
        "1. Normalization with `top_n = 20` and {{n_items}} items.\n"
        "Claude Sonnet 5.5 at recall@1 among the top 20, rank 6 to 50. [PENDING: 3 runs]\n"
        "```\nlablink retrieve --k 50\n```\n"
        "## References\n"
        "1. McDonald CJ. Clin Chem. 2003;49(4):624-633.\n"
    )
    assert build.typed_numbers(template) == [(1, "0.510")]


def test_calibration_values_come_from_the_annotation_check(tmp_path):
    results = _results(tmp_path)
    template = "{{calibration_n_agree}} of {{calibration_n}}, kappa {{calibration_kappa}}."
    text, pending = build.render(template, results)
    assert "[PENDING: calibration_n, needs results/annotation_check.json]" in text
    assert len(pending) == 3
    (tmp_path / "results" / "annotation_check.json").write_text(json.dumps(
        {"agreement": [{"n": 50, "n_agree": 20, "agreement": 0.4, "kappa": 0.25}]}
    ))
    assert build.render(template, results) == ("20 of 50, kappa 0.250.", [])


def test_every_placeholder_in_the_report_is_defined():
    template = build.COMMENT.sub("", (ROOT / "docs" / "report" / "report.md").read_text())
    names = build.PLACEHOLDER.findall(template)
    assert names, "the report has no placeholders"
    defined = {True: build.TABLES, False: build.NUMBERS}
    assert [n for is_table, n in names if n not in defined[bool(is_table)]] == []
    assert build.typed_numbers(template) == []


def test_citations_are_numbered_by_first_use_and_the_list_follows():
    text = ("Intro [@b] and [@a; @b].\n\nMore [@c].\n\n## References\n\n[CHECK: x]\n\n"
            "[@a]: Alpha 2001.\n[@b]: Beta 2002.\n[@c]: Gamma 2003.\n[@d]: Delta, never cited.\n")
    out, uncited = build.number_citations(text)
    assert "Intro [1] and [2, 1]." in out and "More [3]." in out
    assert out.rstrip().endswith("1. Beta 2002.\n2. Alpha 2001.\n3. Gamma 2003.")
    assert "[CHECK: x]" in out and "Delta" not in out
    assert uncited == ["d"]


def test_a_citation_without_an_entry_stops_the_build():
    with pytest.raises(KeyError, match="zz"):
        build.number_citations("See [@zz].\n\n## References\n\n[@a]: Alpha.\n")


def test_citation_keys_are_not_typed_numbers():
    assert build.typed_numbers("Shown in [@lin2010; @mcdonald2003].\n") == []


@pytest.mark.parametrize("ceiling, version", [
    ({"loinc_table": "data/raw/Loinc_2.83.zip", "catalog": "data/processed/x.parquet"}, "2.83"),
    ({"loinc_table": None, "catalog": "reproduction/catalog_codes_Loinc_2.83.parquet"}, "2.83"),
])
def test_loinc_version_from_the_zip_or_the_codes_file(tmp_path, ceiling, version):
    results = _results(tmp_path)
    (results.dirs[0] / "recall_ceiling.json").write_text(json.dumps(ceiling))
    assert build._loinc_version(results) == version


def test_loinc_version_unknown_is_pending_not_a_crash(tmp_path):
    results = _results(tmp_path)
    (results.dirs[0] / "recall_ceiling.json").write_text(json.dumps({"loinc_table": None}))
    with pytest.raises(build.Pending):
        build._loinc_version(results)


def test_absent_code_table_without_the_loinc_table_is_pending(tmp_path):
    results = _results(tmp_path)
    (results.dirs[0] / "recall_ceiling.json").write_text(json.dumps({"n_gold_absent": 3}))
    with pytest.raises(build.Pending, match="LOINC release"):
        build.table_ceiling_absent(results)
