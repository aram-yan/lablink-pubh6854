"""Offline tests for tools/report/to_review_html.py, the review page of the open items."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "report"))
_spec = importlib.util.spec_from_file_location(
    "to_review_html", ROOT / "tools" / "report" / "to_review_html.py")
review = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(review)

REPORT = """# Title

## Methods

Text **[DECIDE: report the twins as a limitation only, or not.]** and `code`.

- A point **[CHECK: verify this one]**

| Stage | recall@1 |
|---|---|
| Dense | 0.226 |
"""
SUGGESTIONS = """<!-- notes -->
## DECIDE: report the twins

Limitation only.

Why: the protocol was fixed.

## CHECK: verify this

Checked in the code.
"""


def test_items_are_numbered_highlighted_and_given_their_suggestion():
    rep = review.Report()
    body = rep.render(REPORT)
    review.attach(rep.items, review.suggestions(SUGGESTIONS))
    assert [(it["n"], it["kind"], it["section"]) for it in rep.items] == [
        (1, "DECIDE", "Methods"), (2, "CHECK", "Methods")]
    assert 'id="item-1"' in body and 'data-items="1"' in body and 'data-items="2"' in body
    assert "<code>code</code>" in body and '<td class=num>0.226</td>' in body
    first = rep.items[0]
    assert first["suggestion"] == "<p>Limitation only.</p>"
    assert first["why"] == "the protocol was fixed."
    assert first["key"].startswith("decide-report-the-twins")


def test_an_item_without_a_suggestion_stops_the_build():
    rep = review.Report()
    rep.render(REPORT)
    with pytest.raises(SystemExit, match="no suggestion for item 2"):
        review.attach(rep.items, review.suggestions(SUGGESTIONS.split("## CHECK")[0]))
