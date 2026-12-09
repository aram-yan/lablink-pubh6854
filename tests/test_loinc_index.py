"""Tests for the LOINC family index and the browser page (offline, a synthetic release)."""
from __future__ import annotations

import http.client
import json
import threading

import pandas as pd
import pytest

from lablink import loinc_browser
from lablink import loinc_families as lf
from lablink.loinc_index import LoincIndex

# code: component, property, time, system, scale, method, status, common test rank
CODES = {
    "10-1": ("Glucose", "MCnc", "Pt", "Ser/Plas", "Qn", "", "ACTIVE", 6),
    "10-2": ("Glucose", "MCnc", "Pt", "Bld", "Qn", "", "ACTIVE", 52),
    "10-3": ("Glucose", "MCnc", "Pt", "Ser/Plas/Bld", "Qn", "", "ACTIVE", 58),
    "10-4": ("Glucose", "MCnc", "Pt", "BldA", "Qn", "", "ACTIVE", 0),
    "10-5": ("Glucose", "MCnc", "Pt", "Urine", "Qn", "", "ACTIVE", 0),
    "10-6": ("Glucose", "MSCnc", "Pt", "Ser/Plas", "Qn", "", "ACTIVE", 0),
    "10-7": ("Glucose", "{Measurement}", "-", "Ser/Plas", "-", "", "TRIAL", 0),
    "10-8": ("Glucose", "SCnc", "Pt", "Ser/Plas", "Qn", "", "ACTIVE", 0),
    "10-9": ("Glucose", "MCnc", "Pt", "Ser/Plas", "Qn", "Test strip", "DEPRECATED", 0),
    "11-1": ("Glucose^post CFst", "MCnc", "Pt", "Ser/Plas", "Qn", "", "ACTIVE", 0),
    "12-1": ("Sodium", "SCnc", "Pt", "Ser/Plas", "Qn", "", "ACTIVE", 3),
}


def write_release(root):
    """A LOINC-shaped folder: Loinc.csv, MapTo.csv, the Part links, the component tree."""
    rows = []
    for code, (comp, prop, time, system, scale, method, status, rank) in CODES.items():
        name = f"{comp} [{prop}] in {system}" + (f" by {method}" if method else "")
        rows.append({"LOINC_NUM": code, "COMPONENT": comp, "PROPERTY": prop, "TIME_ASPCT": time,
                     "SYSTEM": system, "SCALE_TYP": scale, "METHOD_TYP": method,
                     "STATUS": status, "CLASS": "CHEM", "CLASSTYPE": "1",
                     "LONG_COMMON_NAME": name, "ORDER_OBS": "Both",
                     "COMMON_TEST_RANK": str(rank)})
    (root / "LoincTable").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(root / lf.LOINC_MEMBER, index=False)
    pd.DataFrame({"LOINC": ["10-9"], "MAP_TO": ["10-1"], "COMMENT": [""]}).to_csv(
        root / lf.MAPTO_MEMBER, index=False)
    links = []
    for code, (comp, *_rest) in CODES.items():
        core, _, challenge = comp.partition("^")
        prop = "http://loinc.org/property/"
        links.append((code, core, "SyntaxEnhancement", prop + "analyte-core"))
        if challenge:
            links.append((code, challenge, "DetailedModel", prop + "challenge"))
    (root / "AccessoryFiles" / "PartFile").mkdir(parents=True)
    pd.DataFrame(links, columns=["LoincNumber", "PartName", "LinkTypeName", "Property"]) \
        .to_csv(root / lf.SUPPLEMENTARY_MEMBER, index=False)
    (root / "AccessoryFiles" / "ComponentHierarchyBySystem").mkdir(parents=True)
    pd.DataFrame({
        "CODE": ["LPg", "LPgs", "10-1"],
        "PATH_TO_ROOT": ["LProot", "LProot.LPg", "LProot.LPg.LPgs"],
        "IMMEDIATE_PARENT": ["LProot", "LPg", "LPgs"],
        "CODE_TEXT": ["Glucose", "Glucose | SerPl", "g"],
    }).to_csv(root / lf.HIERARCHY_MEMBER, index=False)
    return root


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    return LoincIndex.from_release(write_release(tmp_path_factory.mktemp("release")))


def test_neighbourhood_sorts_every_relation(index):
    n = index.neighbourhood("10-1")
    assert [b["code"] for b in n["above_direct"]] == ["10-3", "10-6"]  # by common rank
    assert [b["code"] for b in n["above_further"]] == ["10-7"]  # the collating term
    rel = {k: [b["code"] for b in v] for k, v in n["relations"].items()}
    assert rel["replaced_by"] == ["10-9"] and rel["convertible"] == ["10-8"]
    assert rel["specimen_or_method"] == ["10-2", "10-4", "10-5"]
    assert rel["analyte_variant"] == ["11-1"] and n["relations"]["analyte_variant"][0]["kind"] \
        == "challenge"
    assert n["component_path"] == ["Glucose"]
    diff = n["relations"]["convertible"][0]["diff"]
    assert diff == [{"axis": "property", "from": "MCnc", "to": "SCnc"}]
    with pytest.raises(KeyError):
        index.neighbourhood("99-9")


def test_concept_tree_and_representative(index):
    c = index.neighbourhood("10-2")["concept"]
    assert c["key"] == "Glucose | MCnc | Pt | Qn" and c["size"] == 5
    assert c["children"]["10-3"] == ["10-1", "10-2"] and c["children"]["10-2"] == ["10-4"]
    assert set(c["outside"]) == {"10-6", "10-7"}  # cover 10-1 from outside the concept
    # nothing covers serum, blood and urine together: the most used top code stands for it
    assert (c["representative"], c["representative_rule"]) == ("10-3", "most used top code")
    no_curated = index.neighbourhood("10-4", curated=False)
    assert no_curated["above_direct"] == [] and no_curated["curated"] is False
    rel = index.recs
    edges = index.edges("Glucose")
    assert index.representative(["10-1", "10-2", "10-3"], edges) == ("10-3", "covers the concept")
    # mass and moles: the mass-or-moles code covers both, and is closer than the collating term
    assert index.representative(["10-1", "10-8"], edges) == ("10-6", "broader code covers it")
    assert index.representative(["10-2", "10-5"], edges) == ("10-2", "most used top code")
    assert index.representative(["10-1"], edges) == ("10-1", "only code")
    assert rel["10-9"]["STATUS"] == "DEPRECATED" and index.neighbourhood("10-9")["concept"] is None


def test_table_one_row_per_code(index):
    t = index.table().set_index("LOINC_NUM")
    assert len(t) == len(CODES) and t.at["10-9", "concept_key"] == ""
    assert t.at["10-9", "mapto"] == "10-1" and t.at["10-1", "mapto"] == "10-9"
    assert t.at["10-1", "umbrellas_direct"] == "10-3;10-6" and t.at["10-1", "top_codes"] == \
        "10-3;10-7"
    assert t.at["10-3", "n_covers"] == 3 and t.at["10-4", "levels_above"] == 2
    assert t.at["10-1", "convertible_with"] == "10-8" and t.at["10-1", "n_analyte_variants"] == 1
    assert bool(t.at["10-3", "is_representative"]) and t.at["10-1", "representative"] == "10-3"
    assert bool(t.at["10-7", "is_collating"]) and t.at["10-1", "common_test_rank"] == 6
    assert index.table(curated=False).set_index("LOINC_NUM").at["10-3", "n_covers"] == 2


def test_search_ranks_by_use_and_finds_a_typed_code(index):
    hits = index.search("glucose ser/plas")
    assert hits["results"][0]["code"] == "10-1" and hits["total"] == 6
    assert index.search("10-9")["results"][0]["code"] == "10-9"  # deprecated, typed in full
    assert "10-9" not in [r["code"] for r in index.search("test strip")["results"]]
    assert index.search("test strip", include_deprecated=True)["total"] == 1
    assert index.search("") == {"total": 0, "results": []}


@pytest.fixture
def port(index):
    srv = loinc_browser.make_server(index, "synthetic", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def _get(port, path, host=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", path, headers={"Host": host or f"127.0.0.1:{port}"})
    res = conn.getresponse()
    body = res.read()
    conn.close()
    return res.status, body


def test_browser_routes_and_localhost_guard(port):
    status, page = _get(port, "/")
    assert status == 200 and b"LOINC families" in page
    assert b'src="http' not in page and b'href="http' not in page
    status, body = _get(port, "/api/meta")
    assert status == 200 and json.loads(body)["live"] == 10
    status, body = _get(port, "/api/code?code=10-1&curated=0")
    assert status == 200 and json.loads(body)["curated"] is False
    assert _get(port, "/api/code?code=99-9")[0] == 404
    status, body = _get(port, "/api/search?q=sodium")
    assert json.loads(body)["results"][0]["code"] == "12-1"
    assert _get(port, "/api/meta", host="evil.example:80")[0] == 403
    assert _get(port, "/nothing")[0] == 404
