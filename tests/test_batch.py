"""Tests for plan_batch (the reviewable input->output roll-out manifest)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from medmcp_cohort.tools.batch import plan_batch
from medmcp_cohort.tools.ingest import ingest_table


def _longitudinal(tmp_path: Path) -> tuple[str, Path]:
    """A longitudinal cohort (P1..P3, T1/T2) plus a matching FLAIR+MASK scans tree."""
    rows = [
        {"Patient": f"P{s}", "Timepoint": f"T{t}", "Age": 30 + s}
        for s in range(1, 4)
        for t in (1, 2)
    ]
    csv = tmp_path / "clinical.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    cohort = ingest_table(csv, tmp_path / "w", index_col="Patient", session_col="Timepoint")

    scans = tmp_path / "scans"
    for s in range(1, 4):
        for t in (1, 2):
            folder = scans / f"P{s}" / f"T{t}"
            folder.mkdir(parents=True)
            (folder / f"P{s}_T{t}_FLAIR.nii.gz").write_bytes(b"stub")
            (folder / f"P{s}_T{t}_MASK.nii.gz").write_bytes(b"stub")
    return cohort["anndata_path"], scans


def _cross_sectional_over_longitudinal(tmp_path: Path) -> tuple[str, Path]:
    """A cross-sectional cohort (P1..P3, no session) over a timepoint-foldered tree.

    Mirrors the real MSLesSeg trap: the T1-weighted file is named ``P{n}_T{t}_T1``,
    so ``*_T1.nii.gz`` matches it in *every* timepoint folder (T1/, T2/).
    """
    csv = tmp_path / "clinical.csv"
    frame = pd.DataFrame([{"Patient": f"P{s}", "Age": 30 + s} for s in range(1, 4)])
    frame.to_csv(csv, index=False)
    cohort = ingest_table(csv, tmp_path / "w", index_col="Patient")  # no session_col
    scans = tmp_path / "scans"
    for s in range(1, 4):
        for t in (1, 2):
            folder = scans / f"P{s}" / f"T{t}"
            folder.mkdir(parents=True)
            (folder / f"P{s}_T{t}_T1.nii.gz").write_bytes(b"stub")  # modality T1 == session name
    return cohort["anndata_path"], scans


_INPUTS = {"flair": "*FLAIR*.nii.gz", "mask": "*MASK*.nii.gz"}


def test_plan_all_resolved(tmp_path: Path) -> None:
    """A consistently-named cohort resolves every subject-session to its files."""
    h5ad, scans = _longitudinal(tmp_path)
    result = plan_batch(Path(h5ad), scans, dict(_INPUTS), tmp_path / "out")

    assert result["longitudinal"] is True
    assert result["n_units"] == 6
    assert result["n_ok"] == 6
    assert result["n_flagged"] == 0
    assert result["needs_confirmation"] is False
    assert result["coverage"] == 1.0

    plan = pd.read_csv(result["plan_path"])
    assert list(plan.columns) == ["subject", "session", "flair", "mask", "status", "reason"]
    assert (plan["status"] == "ok").all()
    assert plan.loc[0, "flair"].endswith("_FLAIR.nii.gz")


def test_plan_flags_missing_file(tmp_path: Path) -> None:
    """A subject-session missing a required role is flagged, not silently dropped."""
    h5ad, scans = _longitudinal(tmp_path)
    (scans / "P2" / "T1" / "P2_T1_MASK.nii.gz").unlink()  # remove one mask
    result = plan_batch(Path(h5ad), scans, dict(_INPUTS), tmp_path / "out")

    assert result["needs_confirmation"] is True
    assert result["n_flagged"] == 1
    flagged = result["flagged"][0]
    assert flagged["subject"] == "P2" and flagged["session"] == "T1"
    assert flagged["status"] == "missing" and "mask" in flagged["reason"]


def test_plan_flags_ambiguous_role(tmp_path: Path) -> None:
    """Two files matching one role's glob are flagged ambiguous, never guessed."""
    h5ad, scans = _longitudinal(tmp_path)
    (scans / "P1" / "T1" / "P1_T1_FLAIR_extra.nii.gz").write_bytes(b"stub")  # 2nd flair
    result = plan_batch(Path(h5ad), scans, dict(_INPUTS), tmp_path / "out")

    flagged = {(f["subject"], f["session"]): f for f in result["flagged"]}
    assert ("P1", "T1") in flagged
    assert flagged[("P1", "T1")]["status"] == "ambiguous"


def test_plan_output_root_adds_output_column(tmp_path: Path) -> None:
    """output_root materializes the output side of the mapping per item."""
    h5ad, scans = _longitudinal(tmp_path)
    result = plan_batch(
        Path(h5ad), scans, dict(_INPUTS), tmp_path / "out", output_root=tmp_path / "derivatives"
    )
    plan = pd.read_csv(result["plan_path"])
    assert "output_dir" in plan.columns
    assert plan.loc[0, "output_dir"].endswith("P1/T1")


def test_plan_cross_sectional(tmp_path: Path) -> None:
    """A cross-sectional cohort plans one row per subject (no session column)."""
    csv = tmp_path / "clinical.csv"
    frame = pd.DataFrame([{"Patient": f"P{s}", "Age": 40 + s} for s in range(1, 4)])
    frame.to_csv(csv, index=False)
    cohort = ingest_table(csv, tmp_path / "w", index_col="Patient")
    scans = tmp_path / "scans"
    for s in range(1, 4):
        folder = scans / f"P{s}"
        folder.mkdir(parents=True)
        (folder / f"P{s}_FLAIR.nii.gz").write_bytes(b"stub")
        (folder / f"P{s}_MASK.nii.gz").write_bytes(b"stub")

    result = plan_batch(Path(cohort["anndata_path"]), scans, dict(_INPUTS), tmp_path / "out")
    assert result["longitudinal"] is False
    assert result["n_ok"] == 3
    plan = pd.read_csv(result["plan_path"])
    assert "session" not in plan.columns


def test_cross_sectional_over_timepoints_flags_longitudinal(tmp_path: Path) -> None:
    """A cross-sectional cohort over timepoint folders flags with an actionable hint."""
    h5ad, scans = _cross_sectional_over_longitudinal(tmp_path)
    result = plan_batch(Path(h5ad), scans, {"t1": "*_T1.nii.gz"}, tmp_path / "out")
    assert result["n_ok"] == 0
    assert result["needs_confirmation"] is True
    reason = result["flagged"][0]["reason"]
    assert "sub-folders" in reason and "session=" in reason  # steers to the fix


def test_session_pin_scopes_to_one_timepoint(tmp_path: Path) -> None:
    """Passing session='T1' scopes each subject to its T1/ folder → all resolve."""
    h5ad, scans = _cross_sectional_over_longitudinal(tmp_path)
    result = plan_batch(Path(h5ad), scans, {"t1": "*_T1.nii.gz"}, tmp_path / "out", session="T1")
    assert result["n_ok"] == 3
    assert result["needs_confirmation"] is False
    plan = pd.read_csv(result["plan_path"])
    assert plan.loc[0, "t1"].endswith("P1/T1/P1_T1_T1.nii.gz")
