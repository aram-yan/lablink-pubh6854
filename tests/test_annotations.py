"""Offline tests for the annotation checks and `lablink annotations check`."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from click.testing import CliRunner

from lablink import cli
from lablink.annotations import (
    CALIBRATION_COLUMNS,
    LABEL_COLUMNS,
    agreement,
    category_counts,
    check_calibration,
    check_labels,
    cohen_kappa,
)


def _labels(itemids=(10, 20, 30), cats=("synonym", "", "cryptic")):
    rows = [{c: "" for c in LABEL_COLUMNS} | {"itemid": str(i), "error_category": cat}
            for i, cat in zip(itemids, cats, strict=True)]
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)


def _calib(rows):
    return pd.DataFrame(
        [{"itemid": str(i), "reviewer": r, "error_category": c, "note": "", "labelled_at": ""}
         for i, r, c in rows],
        columns=CALIBRATION_COLUMNS,
    )


def test_check_labels_accepts_one_row_per_queue_item_with_blanks():
    assert check_labels(_labels(), [10, 20, 30]) == []


def test_check_labels_reports_each_problem():
    bad = _labels(itemids=(10, 10, 40), cats=("synonym", "axis", "typo"))
    problems = "\n".join(check_labels(bad, [10, 20, 30]))
    assert "1 itemids appear more than once: 10" in problems
    assert "2 queue itemids have no row: 20, 30" in problems
    assert "1 rows are not in the queue: 40" in problems
    assert "outside the allowed set: typo" in problems
    assert check_labels(_labels().drop(columns="note"), [10, 20, 30]) == ["missing columns: note"]
    # an empty file still has to cover the queue
    assert check_labels(_labels(itemids=(), cats=()), [10]) == ["1 queue itemids have no row: 10"]


def test_category_counts_cover_every_category_over_labelled_rows():
    counts = category_counts(_labels()).set_index("category")
    assert len(counts) == 7 and counts["n"].sum() == 2
    assert counts.loc["synonym", "n"] == 1 and counts.loc["synonym", "share"] == 0.5
    assert counts.loc["axis", "n"] == 0


def test_cohen_kappa_hand_computed():
    # observed 0.75; expected 0.5 * 0.25 + 0.5 * 0.75 = 0.5; kappa = 0.25 / 0.5
    a, b = pd.Series(list("xxyy")), pd.Series(list("xyyy"))
    assert cohen_kappa(a, b) == pytest.approx(0.5)


def test_agreement_per_reviewer_pair_on_shared_calibration_items():
    calib = _calib([
        (1, "Aram", "synonym"), (2, "Aram", "axis"), (3, "Aram", "cryptic"), (4, "Aram", "axis"),
        (1, "Isabel", "synonym"), (2, "Isabel", "axis"), (3, "Isabel", "axis"),
        (4, "Isabel", ""),  # not labelled yet: ignored
        (9, "Isabel", "axis"),  # not a calibration item: ignored
    ])
    [pair] = agreement(calib, [1, 2, 3, 4])
    assert (pair["reviewer_a"], pair["reviewer_b"]) == ("Aram", "Isabel")
    assert pair["n"] == 3 and pair["n_agree"] == 2
    assert pair["agreement"] == pytest.approx(2 / 3)
    assert agreement(calib[calib["reviewer"].eq("Aram")], [1, 2, 3, 4]) == []


def test_check_calibration_flags_repeats_and_foreign_items():
    calib = _calib([(1, "Aram", "axis"), (1, "Aram", "synonym"), (9, "Aram", "axis")])
    problems = "\n".join(check_calibration(calib, [1, 2]))
    assert "1 (itemid, reviewer) pairs appear more than once: 1/Aram" in problems
    assert "1 itemids are not calibration items: 9" in problems


def _write_inputs(tmp_path, labels, calib=None):
    labels_path = tmp_path / "error_labels_retrieval.tsv"
    labels.to_csv(labels_path, sep="\t", index=False)
    queue = tmp_path / "labeling_queue.json"
    queue.write_text(json.dumps({"items": [{"itemid": i} for i in (10, 20, 30)]}))
    ids = tmp_path / "calibration_ids.json"
    ids.write_text(json.dumps({"itemids": [10, 30]}))
    calib_path = tmp_path / "error_labels_calibration.tsv"
    if calib is not None:
        calib.to_csv(calib_path, sep="\t", index=False)
    out = tmp_path / "results" / "annotation_check.json"
    args = ["annotations", "check", "--labels", str(labels_path), "--queue", str(queue),
            "--calibration-ids", str(ids), "--calibration-labels", str(calib_path),
            "--out", str(out)]
    return args, out


def test_annotations_check_command_prints_counts_and_agreement(tmp_path):
    calib = _calib([(10, "Aram", "synonym"), (30, "Aram", "axis"),
                    (10, "Isabel", "synonym"), (30, "Isabel", "cryptic")])
    args, out = _write_inputs(tmp_path, _labels(), calib)
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code == 0, result.output
    assert "3 rows, 2 labelled" in result.output
    assert "Aram vs Isabel: 2 of 2 items labelled by both, agreement 0.500" in result.output
    summary = json.loads(out.read_text())
    assert summary["problems"] == [] and summary["n_labelled"] == 2
    assert summary["agreement"][0]["n_agree"] == 1


def test_annotations_check_command_fails_on_duplicates(tmp_path):
    args, out = _write_inputs(tmp_path, _labels(itemids=(10, 20, 20)))
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code != 0
    assert "itemids appear more than once: 20" in result.output
    assert "no " in result.output and "error_labels_calibration.tsv yet" in result.output
    assert json.loads(out.read_text())["problems"]
