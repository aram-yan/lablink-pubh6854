import io
import zipfile

import pandas as pd
import pytest

from lablink import catalog


def _row(num, component, prop, system, cls, classtype, lcn, status, related=""):
    return {
        "LOINC_NUM": num, "COMPONENT": component, "PROPERTY": prop, "TIME_ASPCT": "Pt",
        "SYSTEM": system, "SCALE_TYP": "Qn", "METHOD_TYP": "", "CLASS": cls,
        "CLASSTYPE": classtype, "LONG_COMMON_NAME": lcn, "SHORTNAME": "", "STATUS": status,
        "RELATEDNAMES2": related,
    }


def _loinc_rows():
    rows = [
        _row("1-1", "Hemoglobin", "MCnc", "Bld", "HEM/BC", "1",
             "Hemoglobin [Mass/volume] in Blood", "ACTIVE", "Hgb; HEMOGLOBIN; WB"),
        _row("2-2", "Glucose", "MCnc", "Urine", "CHEM", "1",
             "Glucose [Mass/volume] in Urine", "DEPRECATED"),
        _row("3-3", "Body weight", "Mass", "^Patient", "BDYWGT.ATOM", "2",
             "Body weight", "ACTIVE"),
    ]
    return pd.DataFrame(rows)[catalog.KEEP]


def test_find_loinc_member_prefers_loinctable_folder():
    names = [
        "AccessoryFiles/PanelsAndForms/Loinc.csv",
        "LoincTable/Loinc.csv",
        "LoincTable/MapTo.csv",
    ]
    assert catalog.find_loinc_member(names) == "LoincTable/Loinc.csv"


def test_find_loinc_member_errors_when_ambiguous():
    with pytest.raises(ValueError, match="cannot identify"):
        catalog.find_loinc_member(["a/Loinc.csv", "b/Loinc.csv"])


def test_build_catalog_keeps_active_lab_codes_only():
    cat = catalog.build_catalog(_loinc_rows())
    assert cat["loinc"].tolist() == ["1-1"]
    assert cat.loc[0, "catalog_text"] == (
        "Hemoglobin [Mass/volume] in Blood | Hemoglobin | Bld | Hgb; HEMOGLOBIN; WB"
    )


def test_catalog_text_without_synonyms_has_no_trailing_separator():
    assert catalog.make_catalog_text("Glucose in Urine", "Glucose", "Urine", "") == (
        "Glucose in Urine | Glucose | Urine"
    )


def test_catalog_text_trims_synonyms_at_separator_within_limit():
    related = "; ".join(f"synonym{i}" for i in range(100))  # far longer than the cap
    text = catalog.make_catalog_text("Name", "Comp", "Sys", related, max_chars=60)
    assert len(text) <= 60
    assert text.startswith("Name | Comp | Sys | synonym0; synonym1")
    assert not text.endswith(";") and not text.endswith("synony")  # cut on a boundary
    # a head that already fills the budget gets no synonym tail at all
    assert catalog.make_catalog_text("N" * 60, "C", "S", related, max_chars=60) == (
        "N" * 60 + " | C | S"
    )
    both = catalog.build_catalog(_loinc_rows(), active_only=False)
    assert both["loinc"].tolist() == ["1-1", "2-2"]


def test_read_loinc_table_from_zip_uses_main_table(tmp_path):
    main = _loinc_rows()
    decoy = main.copy()
    decoy["LOINC_NUM"] = ["9-9", "8-8", "7-7"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("AccessoryFiles/PanelsAndForms/Loinc.csv", decoy.to_csv(index=False))
        zf.writestr("LoincTable/Loinc.csv", main.to_csv(index=False))
    p = tmp_path / "Loinc_test.zip"
    p.write_bytes(buf.getvalue())
    df = catalog.read_loinc_table(p)
    assert df["LOINC_NUM"].tolist() == ["1-1", "2-2", "3-3"]
    assert list(df.columns) == catalog.KEEP
