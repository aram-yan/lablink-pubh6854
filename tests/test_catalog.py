import io
import zipfile

import pandas as pd
import pytest

from lablink import catalog


def _row(num, component, prop, system, cls, classtype, lcn, status):
    return {
        "LOINC_NUM": num, "COMPONENT": component, "PROPERTY": prop, "TIME_ASPCT": "Pt",
        "SYSTEM": system, "SCALE_TYP": "Qn", "METHOD_TYP": "", "CLASS": cls,
        "CLASSTYPE": classtype, "LONG_COMMON_NAME": lcn, "SHORTNAME": "", "STATUS": status,
    }


def _loinc_rows():
    rows = [
        _row("1-1", "Hemoglobin", "MCnc", "Bld", "HEM/BC", "1",
             "Hemoglobin [Mass/volume] in Blood", "ACTIVE"),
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
        "Hemoglobin [Mass/volume] in Blood | Hemoglobin | Bld | MCnc"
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
