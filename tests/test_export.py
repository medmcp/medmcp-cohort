"""Tests for export_cohort (materialize a filtered cohort as a directory)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from medmcp_cohort.tools.cohort import define_cohort
from medmcp_cohort.tools.export import export_cohort
from medmcp_cohort.tools.ingest import ingest_table


def _setup(tmp_path: Path) -> tuple[str, Path]:
    """A longitudinal cohort (P1..P4, T1/T2) plus a matching scans/ tree."""
    rows = []
    for subject in range(1, 5):
        for tp in (1, 2):
            rows.append(
                {
                    "Patient": f"P{subject}",
                    "Timepoint": f"T{tp}",
                    "Age": 30 + subject,  # P1..P4 -> 31..34
                    "Sex": "F" if subject % 2 else "M",
                }
            )
    csv = tmp_path / "clinical.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    cohort = ingest_table(csv, tmp_path / "w", index_col="Patient", session_col="Timepoint")

    scans = tmp_path / "scans"
    for subject in range(1, 5):
        for tp in (1, 2):
            folder = scans / f"P{subject}" / f"T{tp}"
            folder.mkdir(parents=True)
            (folder / f"P{subject}_T{tp}_FLAIR.nii.gz").write_bytes(b"stub")
    return cohort["anndata_path"], scans


def test_export_filters_csv_and_copies_matching_scans(tmp_path: Path) -> None:
    """Filtered CSV has only the sub-cohort; only matched scan folders are copied."""
    h5ad, scans = _setup(tmp_path)
    sub = define_cohort(
        Path(h5ad),
        output_dir=tmp_path / "w",
        filters=[{"variable": "Sex", "op": "==", "value": "F"}],
    )
    out = tmp_path / "export"
    result = export_cohort(Path(sub["anndata_path"]), out, scans_dir=scans)

    # Clinical CSV is reduced to the female subjects (P1, P3 -> 4 visits).
    clinical = pd.read_csv(result["clinical_path"])
    assert (clinical["Sex"] == "F").all()
    assert result["n_rows"] == 4
    # Imaging copied for the 4 matched subject-sessions, with real files.
    assert result["n_copied"] == 4
    assert (out / "P1" / "T1" / "P1_T1_FLAIR.nii.gz").is_file()
    assert not (out / "P2").exists()  # male subject excluded


def test_export_reports_missing_imaging(tmp_path: Path) -> None:
    """Subjects without a scan folder are reported, not silently skipped."""
    h5ad, scans = _setup(tmp_path)
    (scans / "P1").rename(scans.parent / "_hidden_P1")  # remove P1's imaging
    result = export_cohort(Path(h5ad), tmp_path / "export", scans_dir=scans)
    assert any(m.startswith("P1|") for m in result["missing"])


def test_export_without_scans_writes_only_csv(tmp_path: Path) -> None:
    """With no scans_dir, only the filtered clinical CSV is written."""
    h5ad, _ = _setup(tmp_path)
    result = export_cohort(Path(h5ad), tmp_path / "export")
    assert result["n_copied"] == 0
    assert Path(result["clinical_path"]).is_file()
