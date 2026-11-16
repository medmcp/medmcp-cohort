"""Legacy Excel .xls tables and Excel-named files that are not what their name says.

An old ``.xls`` demographics sheet used to stop ingest_table (no xlrd) and was
skipped by the table inventory. Exports from web and hospital systems also save
HTML pages and CSVs under an ``.xls`` name. Fixtures are written here with xlwt.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import pandas as pd
import pytest
import xlwt

from medmcp_cohort.engine.anndata_io import read_table
from medmcp_cohort.engine.table_inventory import describe_table, is_inventory_candidate
from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.merge import merge_biomarkers

DEMOGRAPHICS = pd.DataFrame(
    {
        "subject_id": ["S1", "S2", "S3", "S4"],
        "age": [61.5, 47.0, 55.25, 70.0],
        "sex": ["F", "M", "F", "M"],
        "visit_date": ["2020-01-02", "2020-02-03", "2020-03-04", "2020-04-05"],
    }
)


def _write_xls(path: Path, sheets: dict[str, pd.DataFrame], title: str | None = None) -> None:
    """A legacy Excel 97-2003 workbook (pandas no longer writes .xls)."""
    book = xlwt.Workbook()
    for name, frame in sheets.items():
        sheet = book.add_sheet(name)
        offset = 0
        if title is not None:
            sheet.write(0, 0, title)
            offset = 1
        for j, column in enumerate(frame.columns):
            sheet.write(offset, j, str(column))
        for i, row in enumerate(frame.itertuples(index=False), start=offset + 1):
            for j, value in enumerate(row):
                sheet.write(i, j, value.item() if hasattr(value, "item") else value)
    book.save(str(path))


def test_read_table_xls(tmp_path: Path) -> None:
    """An .xls reads like an .xlsx, header_row included."""
    path = tmp_path / "demographics.xls"
    _write_xls(path, {"Sheet1": DEMOGRAPHICS})
    frame = read_table(path)
    assert list(frame.columns) == list(DEMOGRAPHICS.columns)
    assert frame["age"].tolist() == DEMOGRAPHICS["age"].tolist()
    titled = tmp_path / "titled.xls"
    _write_xls(titled, {"Sheet1": DEMOGRAPHICS}, title="Study XY demographics")
    assert list(read_table(titled, header_row=1).columns) == list(DEMOGRAPHICS.columns)


def test_read_table_xls_sheets(tmp_path: Path) -> None:
    """Several sheets: the first is read and named, sheet= picks another, a cover sheet refuses."""
    path = tmp_path / "centres.xls"
    _write_xls(path, {"HGJ": DEMOGRAPHICS, "CHUS": DEMOGRAPHICS.head(2)})
    first = read_table(path)
    assert len(first) == 4
    assert "sheet 'HGJ' of 2 (HGJ, CHUS)" in " ".join(first.attrs["read_notes"])
    assert len(read_table(path, sheet="chus")) == 2
    with pytest.raises(ValueError, match="not found"):
        read_table(path, sheet="Data")
    cover = tmp_path / "cover.xls"
    _write_xls(cover, {"Info": pd.DataFrame({"note": ["see Daten"]}), "Daten": DEMOGRAPHICS})
    with pytest.raises(ValueError, match="Daten"):
        read_table(cover)
    assert len(read_table(cover, sheet="Daten")) == 4


def test_read_table_html_and_csv_named_xls(tmp_path: Path) -> None:
    """An HTML page or a CSV saved as .xls is read as its table."""
    html = tmp_path / "export.xls"
    html.write_text(
        "<html><body><table><tr><th>subject_id</th><th>age</th></tr>"
        "<tr><td>S1</td><td>61.5</td></tr><tr><td>S2</td><td>47</td></tr></table></body></html>",
        encoding="utf-8",
    )
    frame = read_table(html)
    assert list(frame.columns) == ["subject_id", "age"]
    assert frame["age"].tolist() == [61.5, 47.0]
    assert "HTML page" in " ".join(frame.attrs["read_notes"])
    csv = tmp_path / "export2.xls"
    DEMOGRAPHICS.to_csv(csv, index=False, sep=";", decimal=",")
    frame = read_table(csv)
    assert frame["age"].tolist() == DEMOGRAPHICS["age"].tolist()
    xlsx = tmp_path / "renamed.xls"
    DEMOGRAPHICS.to_excel(xlsx, index=False, engine="openpyxl")
    assert read_table(xlsx).shape == DEMOGRAPHICS.shape


@pytest.mark.parametrize(
    ("content", "match"),
    [
        (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 504, "damaged or truncated"),
        (
            b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
            + b"\x00" * 504
            + "EncryptedPackage".encode("utf-16-le"),
            "password-protected",
        ),
        (b"PK\x03\x04" + b"\x00" * 100, "damaged or truncated"),
        (b"\x00\x01\x02binary", "not an Excel workbook"),
        (
            b'<?xml version="1.0"?><Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet">',
            "SpreadsheetML",
        ),
        (b"", "is empty"),
    ],
    ids=["corrupt-ole2", "encrypted", "corrupt-zip", "binary", "spreadsheetml", "empty"],
)
def test_unreadable_xls_says_why(tmp_path: Path, content: bytes, match: str) -> None:
    """Unreadable Excel-named files: a specific ValueError, and the inventory lists the reason."""
    path = tmp_path / "t.xls"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=match):
        read_table(path)
    info = describe_table(path, tmp_path)
    assert info.columns == []
    assert "could not be read" in info.note and match.split()[0] in info.note


def test_truncated_xls_says_why(tmp_path: Path) -> None:
    """An .xls cut off mid-download is refused as damaged."""
    path = tmp_path / "t.xls"
    _write_xls(path, {"Sheet1": DEMOGRAPHICS})
    path.write_bytes(path.read_bytes()[:700])
    with pytest.raises(ValueError, match="damaged or truncated"):
        read_table(path)


def test_inventory_describes_xls(tmp_path: Path) -> None:
    """The table inventory reads an .xls (was: 'legacy .xls not read')."""
    path = tmp_path / "demographics.xls"
    _write_xls(path, {"Basis": DEMOGRAPHICS, "Follow-up": DEMOGRAPHICS}, title="Study XY")
    assert is_inventory_candidate(path)
    info = describe_table(path, tmp_path)
    assert info.columns == list(DEMOGRAPHICS.columns)
    assert info.subject_columns == ["subject_id"]
    assert info.date_columns == ["visit_date"]
    assert info.delimiter == "xls"
    assert info.n_rows == 4
    assert "first of 2 sheets ('Basis'; also 'Follow-up'" in info.note
    html = tmp_path / "export.xls"
    html.write_text(
        "<table><tr><th>PatID</th><th>Untersuchungsdatum</th></tr>"
        "<tr><td>1</td><td>01.02.2020</td></tr></table>",
        encoding="utf-8",
    )
    info = describe_table(html, tmp_path)
    assert info.columns == ["PatID", "Untersuchungsdatum"] and info.delimiter == "html"


def test_ingest_and_merge_xls(tmp_path: Path) -> None:
    """ingest_table and merge_biomarkers take an .xls, sheet= included."""
    clinical = tmp_path / "clinical.xls"
    _write_xls(clinical, {"Info": pd.DataFrame({"note": ["v2"]}), "Data": DEMOGRAPHICS})
    with pytest.raises(ValueError, match="Pass sheet="):
        ingest_table(clinical, tmp_path / "w", index_col="subject_id")
    cohort = ingest_table(clinical, tmp_path / "w", index_col="subject_id", sheet="Data")
    assert cohort["n_subjects"] == 4 and "age" in cohort["numeric_features"]
    biomarkers = tmp_path / "volumes.xls"
    _write_xls(
        biomarkers,
        {
            "Sheet1": pd.DataFrame(
                {"scan": ["S1", "S2", "S3", "S4"], "volume": [1.0, 2.0, 3.0, 4.0]}
            )
        },
    )
    merged = merge_biomarkers(Path(cohort["anndata_path"]), biomarkers, "scan", tmp_path / "w")
    assert merged["coverage"] == 1.0 and merged["added_columns"] == ["volume"]


def test_workbook_dates_and_mixed_columns_ingest(tmp_path: Path) -> None:
    """Date cells and number-and-text columns are stored as text, as a CSV gives them.

    Both stopped ingest_table with an h5ad write error (DatetimeArray, mixed
    object column) for .xlsx too.
    """
    path = tmp_path / "dates.xls"
    book = xlwt.Workbook()
    sheet = book.add_sheet("Sheet1")
    date_style = xlwt.easyxf(num_format_str="YYYY-MM-DD")
    for j, name in enumerate(("subject_id", "dob", "edss", "score")):
        sheet.write(0, j, name)
    for i, (sid, edss, score) in enumerate((("S1", 1.5, "2,5"), ("S2", "<1", "3,0")), start=1):
        sheet.write(i, 0, sid)
        sheet.write(i, 1, datetime.datetime(1960, i, 1), date_style)
        sheet.write(i, 2, edss)
        sheet.write(i, 3, score)
    book.save(str(path))
    frame = read_table(path)
    assert frame["dob"].tolist() == ["1960-01-01", "1960-02-01"]
    assert frame["edss"].tolist() == ["1.5", "<1"]
    assert frame["score"].tolist() == [2.5, 3.0]  # decimal commas, as in the CSV path
    cohort = ingest_table(path, tmp_path / "w", index_col="subject_id")
    assert cohort["numeric_features"] == ["score"]
    assert set(cohort["categorical_features"]) >= {"dob", "edss"}
