"""Findings every tool leads with, short, for the assistant to pass on (``tell_the_user``).

The held-out rehearsal (G2-02, G2-04, G2-06, G2-12) had the facts in the tool
outputs, buried, and the assistant dropped them: the ACRIN study stored twice, b0
and b1400 in one QIN series, the CPTAC lung bases, the MSC coronal-named
sagittal venogram. Synthetic trees only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from medmcp_cohort.engine.dataset_index import INDEX_COLUMNS
from medmcp_cohort.engine.findings import MAX_CHARS, MAX_LINES, series_findings
from medmcp_cohort.tools.dataset import index_dataset, query_index, select_series, summarize_dataset
from medmcp_cohort.tools.review import review_selection
from tests.dataset_fixtures import write_nifti
from tests.test_index_facts import (  # pyright: ignore[reportPrivateUsage]
    _dwi,  # pyright: ignore[reportPrivateUsage]
    _stack,  # pyright: ignore[reportPrivateUsage]
)


def told(result: Any) -> list[str]:
    """The tell_the_user lines of a tool result."""
    return list(result.get("tell_the_user") or [])


def _row(**values: object) -> dict[str, object]:
    row: dict[str, object] = dict.fromkeys(INDEX_COLUMNS, "")
    row.update(
        subject_id="P01",
        session_id="2020-01-01",
        object_kind="image",
        is_localizer="False",
        modality="MR",
        series_number="3",
        series_description="T2",
        path="/d/P01/s3",
    )
    row.update(values)
    return row


def _frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=pd.Index(INDEX_COLUMNS)).astype(str)


# --------------------------------------------------------------------------- #
# 1. series_findings
# --------------------------------------------------------------------------- #


def test_each_finding_is_one_short_line() -> None:
    """Copy, plane conflict, mixed b, partial CT, name vs parameters; most important first."""
    frame = _frame(
        [
            _row(subject_id="ACRIN-300", study_uid="1.2", study_relation="copy"),
            _row(
                subject_id="sub-MSC02",
                session_id="ses-struct02",
                path="/b/sub-MSC02_ses-struct02_acq-coronal_run-01_veno.nii.gz",
                problems="plane conflict: the file name says coronal (acq-coronal), the image "
                "geometry is sagittal; check the orientation",
            ),
            _row(
                subject_id="PCAMPMRI-00001",
                n_b_values="2",
                b_values="0;1400",
                max_b_value="1400",
                diffusion_role="acquired",
            ),
            _row(
                subject_id="C3N-00957",
                modality="CT",
                series_number="5",
                series_description="LUNG 3.0 B70f",
                z_coverage_share="0.24",
                n_slices="25",
            ),
            _row(
                subject_id="ACRIN-865",
                series_description="BILAT T2 GRE",
                sequence="T2",
                sequence_confidence="low",
                sequence_evidence="'t2' in description 'BILAT T2 GRE', but a gradient echo "
                "(ScanningSequence GR, TE=2.292 TR=6.752): not T2-weighted as named",
            ),
        ]
    )
    lines = series_findings(frame)
    assert len(lines) == MAX_LINES
    assert all(len(line) <= MAX_CHARS for line in lines)
    assert "ACRIN-300: a study is stored twice" in lines[0]
    assert "not as a follow-up" in lines[0]
    assert "named coronal, but the image geometry is sagittal" in lines[1]
    assert "split by b-value to use b=1400 alone" in lines[2]
    assert "Partial coverage" in lines[3] and "'LUNG 3.0 B70f' 24%" in lines[3]
    assert "named T2, but a gradient echo" in lines[4]


def test_nothing_to_tell_is_an_empty_list() -> None:
    """A plain series, a monitoring scan of a few slices and a mask give no line."""
    frame = _frame(
        [
            _row(),
            _row(modality="CT", z_coverage_share="0.0", n_slices="2"),
            _row(
                object_kind="mask",
                problems="plane conflict: the file name says coronal "
                "(acq-coronal), the image geometry is sagittal",
            ),
        ]
    )
    assert series_findings(frame) == []
    assert series_findings(_frame([])) == []


# --------------------------------------------------------------------------- #
# 2. The tools lead with tell_the_user
# --------------------------------------------------------------------------- #


def test_g2_04_split_needed_leads_index_query_and_select(tmp_path: Path) -> None:
    """QIN: b0 and b1400 in one series is said first by every tool, not just as 0;1400."""
    root = tmp_path / "qin"
    _dwi(root / "dwi", [0, 1400])
    out = tmp_path / "work"
    indexed = index_dataset(root, out)
    assert next(iter(indexed)) == "tell_the_user"
    assert any("split by b-value" in line for line in told(indexed))
    assert indexed["_render"].startswith("TELL THE USER")
    counted = query_index(out, where={"sequence": "DWI"}, group_by=["b_values"])
    assert next(iter(counted)) == "tell_the_user"
    assert any("b=1400" in line for line in told(counted))
    selected = select_series(out, {"sequence": ["DWI"]}, name="dwi")
    assert any("split by b-value" in line for line in told(selected))
    reviewed = review_selection(Path(selected["selection_path"]), ["DWI"])
    assert any("split by b-value" in line for line in told(reviewed))


def test_g2_02_study_stored_twice_leads_index_and_summary(tmp_path: Path) -> None:
    """ACRIN 300: the duplicate study is a tell_the_user line, not a buried note."""
    root = tmp_path / "acrin"
    for study, numbers in (("1.7.1", (101, 201, 301)), ("1.7.2", (101, 201))):
        for number in numbers:
            _stack(
                root / study / str(number),
                patient="ACRIN-300",
                study_uid=study,
                study_description="MRM",
                description=f"series {number}",
                time=f"13{number // 100:02d}00",
                n=20,
                number=number,
                modality="MR",
            )
    out = tmp_path / "work"
    for result in (index_dataset(root, out), summarize_dataset(out)):
        assert told(result)[0].startswith("ACRIN-300: a study is stored twice")


def test_g2_12_plane_conflict_leads_the_index(tmp_path: Path) -> None:
    """MSC02: an acq-coronal file with sagittal-like geometry is told, not left in problems."""
    anat = tmp_path / "bids" / "sub-MSC02" / "ses-struct02" / "anat"
    write_nifti(anat / "sub-MSC02_ses-struct02_acq-coronal_run-01_veno.nii.gz", zooms=(1, 1, 3))
    indexed = index_dataset(tmp_path / "bids", tmp_path / "work")
    assert any("named coronal, but the image geometry is axial" in line for line in told(indexed))


def test_a_dataset_without_findings_tells_nothing(tmp_path: Path) -> None:
    """No findings: an empty list and no extra display rule."""
    anat = tmp_path / "bids" / "sub-01" / "ses-01" / "anat"
    write_nifti(anat / "sub-01_ses-01_T1w.nii.gz")
    indexed = index_dataset(tmp_path / "bids", tmp_path / "work")
    assert told(indexed) == []
    assert "TELL THE USER" not in indexed["_render"]
