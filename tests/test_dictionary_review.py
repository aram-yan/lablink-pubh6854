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
    pd.DataFrame({"base": ["hemoglobin"], "not": ["hemoglobin a1c"], "extra": ["a1c"],
                  "items_shown": ["3"], "examples": ["Hemoglobin"], "picked_by_retrieval": ["2"],
                  "picked_by_sonnet": ["0"], "priority": ["picked"]}) \
        .to_csv(folder / "not_synonyms.tsv", sep="\t", index=False)
    return folder


def test_decisions_are_saved_and_approved_file_rewritten(tmp_path):
    folder = _write(tmp_path / "dictionary")
    rv = dr.DictionaryReview(folder)
    rv.decide("abbreviations", ["hgb"], "accept")
    rv.decide("abbreviations", ["polys"], "edit", "neutrophils", note="blood differential")
    rv.decide("abbreviations", ["hemogloblin"], "reject")
    rv.decide("synonyms", ["growth hormone"], "accept")
    rv.decide("guards", ["hemoglobin ≠ hemoglobin a1c"], "accept")
    approved = pd.read_csv(folder / "approved.tsv", sep="\t", keep_default_na=False)
    assert approved[["kind", "term", "meaning", "not"]].values.tolist() == [
        ["abbreviation", "hgb", "hemoglobin", ""],
        ["abbreviation", "polys", "neutrophils", ""],
        ["synonym", "growth hormone", "somatotropin", ""],
        ["not a synonym", "hemoglobin", "", "hemoglobin a1c"],
    ]
    assert approved.loc[1, "note"] == "blood differential"
    again = dr.DictionaryReview(folder)  # decisions survive a restart
    assert again.decisions["abbreviations"]["hemogloblin"]["decision"] == "reject"
    again.decide("abbreviations", ["hgb"], "undecided")
    assert "hgb" not in dr.DictionaryReview(folder).decisions["abbreviations"]


def test_bad_decisions_are_refused(tmp_path):
    rv = dr.DictionaryReview(_write(tmp_path / "d"))
    with pytest.raises(ValueError):
        rv.decide("abbreviations", ["hgb"], "maybe")
    with pytest.raises(ValueError):
        rv.decide("abbreviations", ["hgb"], "edit", "  ")
    with pytest.raises(ValueError):
        rv.decide("guards", ["hemoglobin ≠ hemoglobin a1c"], "edit", "x")
    with pytest.raises(KeyError):
        rv.decide("abbreviations", ["nope"], "accept")
    with pytest.raises(FileNotFoundError):
        dr.DictionaryReview(tmp_path / "empty")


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
