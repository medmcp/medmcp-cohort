"""Reading clinical tables the way they are exported."""

from __future__ import annotations

from pathlib import Path

from medmcp_cohort.engine.anndata_io import read_table


def test_read_table_semicolon_and_decimal_comma(tmp_path: Path) -> None:
    """A European export: ';' separator, BOM, decimal commas become numbers."""
    path = tmp_path / "clinical.csv"
    path.write_text(
        "﻿Patient;Age;EDSS;Volume\nP1;28,09;3,5;20674.0\nP2;31;0;2261.0\n", encoding="utf-8"
    )
    frame = read_table(path)
    assert list(frame.columns) == ["Patient", "Age", "EDSS", "Volume"]
    assert frame["Age"].tolist() == [28.09, 31.0]
    assert str(frame["EDSS"].dtype) == "float64"


def test_read_table_plain_csv_unchanged(tmp_path: Path) -> None:
    """A comma-separated file with dot decimals reads as before."""
    path = tmp_path / "t.csv"
    path.write_text("id,age,group\n1,31.5,A\n2,40,B\n", encoding="utf-8")
    frame = read_table(path)
    assert frame["age"].tolist() == [31.5, 40.0]
    assert frame["group"].tolist() == ["A", "B"]
