"""Tests for the dictionary review page: decisions, the approved file, the HTTP layer."""
from __future__ import annotations

import http.client
import json
import threading

import pandas as pd
import pytest

from lablink import dictionary_review as dr


def _write(folder):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "token": ["hgb", "polys", "hemogloblin", "3t", "#"],
        "kind": ["abbreviation", "abbreviation", "spelling", "unresolved", "result-type cue"],
        "proposal": ["hemoglobin", "polymorphonuclear cells", "hemoglobin", "", ""],
        "source": ["LOINC RELATEDNAMES2/SHORTNAME"] * 2 + ["LOINC long-name words", "", ""],
        "confidence": ["high", "high", "check", "", ""],
        "clinical_reading": ["", "neutrophils", "", "", ""],
        "dev_labels": ["2", "9", "2", "1", "12"], "examples": ["Hgb", "Polys", "x", "3t", "Polys#"],
    }).to_csv(folder / "abbreviations.tsv", sep="\t", index=False)
    pd.DataFrame({"phrase": ["growth hormone"], "proposal": ["somatotropin"],
                  "confidence": ["high"], "source": ["LOINC RELATEDNAMES2"],
                  "dev_labels": ["1"], "examples": ["Growth Hormone"]}) \
        .to_csv(folder / "synonyms.tsv", sep="\t", index=False)
    pd.DataFrame({"base": ["hemoglobin", "creatinine", "influenza virus a", "lithium"],
                  "not": ["hemoglobin a1c", "creatinine.plr fld", "influenza virus a & b",
                          "lithium.plasma"],
                  "extra": ["a1c", "plr fld", "b", "plasma"], "items_shown": ["3", "5", "4", "2"],
                  "examples": ["Hemoglobin", "Creatinine", "Influenza A", "Lithium"],
                  "picked_by_retrieval": ["2", "0", "2", "1"], "picked_by_sonnet": ["0"] * 4,
                  "priority": ["picked", "shown often", "picked", "picked"]}) \
        .to_csv(folder / "not_synonyms.tsv", sep="\t", index=False)
    return folder


def test_decisions_are_saved_and_approved_file_rewritten(tmp_path):
    folder = _write(tmp_path / "dictionary")
    rv = dr.DictionaryReview(folder)
    rv.decide("abbreviations", ["hgb"], "accept")
    rv.decide("abbreviations", ["polys"], "edit", "neutrophils", note="blood differential")
    rv.decide("abbreviations", ["hemogloblin"], "reject")
    rv.decide("synonyms", ["growth hormone"], "accept")
    rv.decide("guards", ["hemoglobin ≠ hemoglobin a1c"], "different")
    rv.decide("guards", ["creatinine ≠ creatinine.plr fld"], "narrower")
    rv.decide("guards", ["influenza virus a ≠ influenza virus a & b"], "broader")
    approved = pd.read_csv(folder / "approved.tsv", sep="\t", keep_default_na=False)
    assert approved[["kind", "term", "meaning", "other"]].values.tolist() == [
        ["abbreviation", "hgb", "hemoglobin", ""],
        ["abbreviation", "polys", "neutrophils", ""],
        ["synonym", "growth hormone", "somatotropin", ""],
        ["not a synonym", "hemoglobin", "", "hemoglobin a1c"],
        ["narrower analyte", "creatinine", "", "creatinine.plr fld"],
        ["broader analyte", "influenza virus a", "", "influenza virus a & b"],
    ]
    assert approved.loc[1, "note"] == "blood differential"
    again = dr.DictionaryReview(folder)  # decisions survive a restart
    assert again.decisions["abbreviations"]["hemogloblin"]["decision"] == "reject"
    again.decide("abbreviations", ["hgb"], "undecided")
    assert "hgb" not in dr.DictionaryReview(folder).decisions["abbreviations"]


def test_earlier_two_way_guard_answers_are_kept(tmp_path):
    folder = _write(tmp_path / "d")
    (folder / "decisions.json").write_text(json.dumps({"decisions": {"guards": {
        "hemoglobin ≠ hemoglobin a1c": {"decision": "accept", "value": "", "note": "",
                                        "decided_at": "t"},
        "lithium ≠ lithium.plasma": {"decision": "reject", "value": "", "note": "",
                                     "decided_at": "t"}}}}))
    rv = dr.DictionaryReview(folder)
    assert rv.decisions["guards"]["lithium ≠ lithium.plasma"]["decision"] == "reject"
    kinds = rv.approved().set_index("other")["kind"].to_dict()
    assert kinds == {"hemoglobin a1c": "not a synonym"}  # an earlier ✗ waits for a relation
    rv.decide("guards", ["lithium ≠ lithium.plasma"], "narrower")
    assert rv.approved().set_index("other")["kind"]["lithium.plasma"] == "narrower analyte"


def _write_specimens(folder):
    pd.DataFrame({"analyte": ["creatinine", "ketones", "sodium"],
                  "default": ["split", "not blood", "blood"],
                  "usual_non_blood": ["Urine, Body fld", "Urine", "Urine"],
                  "priority": ["most used", "most used", "near the line"]}) \
        .to_csv(folder / "specimen_defaults.tsv", sep="\t", index=False)
    return folder


def test_specimen_defaults_are_optional_and_approved(tmp_path):
    folder = _write(tmp_path / "d")
    assert dr.DictionaryReview(folder).tables["specimens"] == []  # older folders still open
    rv = dr.DictionaryReview(_write_specimens(folder))
    rv.decide("specimens", ["creatinine"], "split")
    rv.decide("specimens", ["ketones"], "not blood", "Urine, Stool", note="stool ketones too")
    rv.decide("specimens", ["sodium"], "blood", "Urine")  # blood ignores a specimen list
    approved = pd.read_csv(folder / "approved.tsv", sep="\t", keep_default_na=False)
    spec = approved[approved["kind"].eq("specimen default")]
    assert spec[["term", "meaning", "other", "source"]].values.tolist() == [
        ["creatinine", "split", "Urine, Body fld", "LOINC usage: split"],
        ["ketones", "not blood", "Urine, Stool", "LOINC usage: not blood"],
        ["sodium", "blood", "", "LOINC usage: blood"],
    ]
    with pytest.raises(ValueError):
        rv.decide("specimens", ["creatinine"], "accept")


def test_bad_decisions_are_refused(tmp_path):
    rv = dr.DictionaryReview(_write(tmp_path / "d"))
    with pytest.raises(ValueError):
        rv.decide("abbreviations", ["hgb"], "maybe")
    with pytest.raises(ValueError):
        rv.decide("abbreviations", ["hgb"], "edit", "  ")
    with pytest.raises(ValueError):
        rv.decide("guards", ["hemoglobin ≠ hemoglobin a1c"], "accept")  # needs a relation
    with pytest.raises(ValueError):
        rv.decide("abbreviations", ["hgb"], "narrower")
    with pytest.raises(KeyError):
        rv.decide("abbreviations", ["nope"], "accept")
    with pytest.raises(FileNotFoundError):
        dr.DictionaryReview(tmp_path / "empty")


def test_committed_decisions_rebuild_the_approved_file(tmp_path):
    reviewed = _write(tmp_path / "reviewed")
    decisions = tmp_path / "tools" / "decisions.json"
    decisions.parent.mkdir()
    rv = dr.DictionaryReview(reviewed, decisions)
    rv.decide("abbreviations", ["polys"], "edit", "neutrophils")
    rv.decide("guards", ["creatinine ≠ creatinine.plr fld"], "narrower")
    assert not (reviewed / "decisions.json").exists()  # saved to the file named
    saved = decisions.read_text()

    rebuilt = _write(tmp_path / "rebuilt")  # proposals made again, no approved.tsv yet
    again = dr.DictionaryReview(rebuilt, decisions)
    assert again.unmatched() == {}
    again.write_approved()
    assert (rebuilt / "approved.tsv").read_text() == (reviewed / "approved.tsv").read_text()
    assert decisions.read_text() == saved  # the decisions file is left as it is

    pd.DataFrame({"phrase": ["growth hormone"], "proposal": ["somatotropin"]}) \
        .to_csv(rebuilt / "synonyms.tsv", sep="\t", index=False)
    pd.read_csv(rebuilt / "abbreviations.tsv", sep="\t").query("token != 'polys'") \
        .to_csv(rebuilt / "abbreviations.tsv", sep="\t", index=False)
    assert dr.DictionaryReview(rebuilt, decisions).unmatched() == {"abbreviations": 1}


def test_write_approved_command(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from lablink.cli import main

    folder = _write(tmp_path / "d")
    decisions = tmp_path / "decisions.json"
    dr.DictionaryReview(folder, decisions).decide("synonyms", ["growth hormone"], "accept")
    (folder / "approved.tsv").unlink()
    args = ["dictionary-review", "--dir", str(folder), "--decisions", str(decisions),
            "--write-approved"]
    res = CliRunner().invoke(main, args)
    assert res.exit_code == 0, res.output
    assert "1 approved entries" in res.output and (folder / "approved.tsv").exists()
    res = CliRunner().invoke(main, args[:-2] + [str(tmp_path / "none.json"), "--write-approved"])
    assert res.exit_code != 0 and "missing" in res.output


def _request(port, method, path, body=None, host=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Host": host or f"127.0.0.1:{port}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=data, headers=headers)
    res = conn.getresponse()
    out = res.status, res.read()
    conn.close()
    return out


def test_http_routes(tmp_path):
    folder = _write(tmp_path / "d")
    srv = dr.make_server(dr.DictionaryReview(folder), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        status, page = _request(port, "GET", "/")
        assert status == 200 and b"Dictionary review" in page and b'src="http' not in page
        status, body = _request(port, "GET", "/api/data")
        assert status == 200 and len(json.loads(body)["tables"]["abbreviations"]) == 5
        status, body = _request(port, "POST", "/api/decide",
                                {"table": "synonyms", "keys": ["growth hormone"],
                                 "decision": "accept"})
        assert status == 200 and json.loads(body)["saved"] == 1
        assert (folder / "decisions.json").exists()
        assert _request(port, "POST", "/api/decide", {"table": "x", "keys": [],
                                                      "decision": "accept"})[0] == 400
        assert _request(port, "GET", "/api/data", host="evil.example:80")[0] == 403
    finally:
        srv.shutdown()
        srv.server_close()
