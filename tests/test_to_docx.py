"""Offline tests for tools/report/to_docx.py, the Word export of the built report."""
from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path
from xml.dom import minidom

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("to_docx", ROOT / "tools" / "report" / "to_docx.py")
to_docx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(to_docx)

BUILT = """<!-- Built by build_report.py on 2026-12-03. Edit the source, not this file.
Read: results/a.json, results/b.tsv -->

# Title

Authors

## Abstract

Text with `code`, *italics* and **[DECIDE: a choice]** in it.

| Stage | recall@1 |
|---|---|
| Dense | 0.226 |
| LLM | **[PENDING: run once]** |

1. First **[CHECK: verify]**
2. Second
"""


def test_markers_are_highlighted_by_kind_and_listed_in_order():
    body, lists, items, sources = to_docx.convert(BUILT)
    assert [(kind, text) for _, kind, text in items] == [
        ("DECIDE", "a choice"), ("PENDING", "run once"), ("CHECK", "verify")]
    assert all(section == "Abstract" for section, _, _ in items)
    assert sources == ["results/a.json", "results/b.tsv"]
    assert lists == [2]                                  # one numbered list, restarted at 1
    assert '<w:highlight w:val="yellow"/>' in body       # DECIDE, PENDING: not decided yet
    assert '<w:highlight w:val="cyan"/>' in body         # CHECK: to verify
    assert "How to read this draft" in body             # legend before the abstract


def test_runs_split_code_italics_and_bare_labels():
    pieces = to_docx.runs("a `x` *y* **[CITE]**")
    assert ("x", {"code": True}) in pieces
    assert ("y", {"i": True}) in pieces
    assert ("[CITE]", {"highlight": "cyan", "b": True}) in pieces


def test_written_file_is_well_formed(tmp_path):
    body, lists, items, sources = to_docx.convert(BUILT)
    out = tmp_path / "r.docx"
    to_docx.write_docx(out, body + to_docx.appendix(items, sources), lists, "Title")
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        assert "word/document.xml" in names and not any(n.endswith("/") for n in names)
        for name in names:
            minidom.parseString(z.read(name))
