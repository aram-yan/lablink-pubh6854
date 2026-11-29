"""Tests for family-aware assessment (offline, the synthetic release of test_loinc_index)."""
from __future__ import annotations

import pandas as pd
import pytest
from test_loinc_index import CODES, write_release

from lablink import family_eval as fe
from lablink.loinc_index import LoincIndex


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    return LoincIndex.from_release(write_release(tmp_path_factory.mktemp("release")))


@pytest.mark.parametrize("answer, expected", [
    ("10-1", "exact"),
    ("10-9", "equivalent"),                # MapTo: deprecated code -> 10-1
    ("10-3", "broader"),                   # serum, plasma or blood covers serum or plasma
    ("10-6", "broader"),                   # mass-or-moles covers mass
    ("10-7", "broader"),                   # the collating term
    ("10-8", "convertible"),               # moles vs mass
    ("10-2", "other_specimen_or_method"),  # blood vs serum or plasma
    ("10-5", "other_specimen_or_method"),  # urine
    ("11-1", "related"),                   # a challenge variant of glucose
    ("12-1", "unrelated"),
    ("ABSTAIN", "abstain"),
    (None, "abstain"),
])
def test_tier_against_serum_glucose(index, answer, expected):
    assert fe.tier(answer, "10-1", index) == expected


def test_tier_narrower_and_curated_switch(index):
    assert fe.tier("10-1", "10-3", index) == "narrower"
    assert fe.tier("10-4", "10-2", index) == "narrower"  # arterial blood under blood (curated)
    assert fe.tier("10-4", "10-2", index, curated=False) == "other_specimen_or_method"


def test_ladder_is_cumulative():
    tiers = ["exact", "broader", "other_specimen_or_method", "unrelated", "abstain"]
    lad = fe.ladder(tiers)
    assert lad["strict"] == 0.2 and lad["+ equivalent (MapTo)"] == 0.2
    assert lad["+ broader or narrower (umbrella)"] == 0.4
    assert lad["+ other specimen or method"] == 0.6 and lad["+ related analyte"] == 0.6
    assert lad["abstain"] == 0.2


def test_gold_profile_kinds_and_near_codes(index):
    catalog = {c for c, v in CODES.items() if v[6] == "ACTIVE"}
    gold = pd.Series({0: "10-1", 1: "10-3", 2: "10-4", 3: "12-1", 4: "10-9", 5: "99-9", 6: None})
    p = fe.gold_profile(gold, index, catalog).set_index("query_idx")
    assert p.loc[[0, 1, 2, 3, 4, 5], "gold_kind"].tolist() == [
        "under an umbrella", "top code (nothing above it)", "under an umbrella",
        "only code of its kind", "outside the catalog", "not a LOINC code"]
    assert p.at[4, "replacement_in_catalog"] == "10-1" and 6 not in p.index
    assert p.at[0, "n_broader"] == 2 and p.at[0, "n_convertible"] == 1  # 10-3, 10-6; 10-8
    assert p.at[0, "n_other_specimen_or_method"] == 3  # blood, arterial blood, urine
    assert p.at[0, "n_near_equivalent_in_catalog"] == 6
    assert bool(p.at[1, "is_concept_representative"]) and p.at[0, "common_test_rank"] == 6
