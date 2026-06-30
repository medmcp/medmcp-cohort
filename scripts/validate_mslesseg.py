r"""Longitudinal real-data validation on the open MSLesSeg dataset.

Exercises the subject+session pipeline end to end and, uniquely, cross-checks our
mask-derived lesion volume against the authors' tabulated volumes (same masks ->
expect a near-perfect correlation). Reproducibility artifact, not a unit test:
needs the (gitignored) ~1.5 GB dataset locally and skips cleanly if absent.

Setup::

    curl -L -o data/mslesseg.zip "https://ndownloader.figshare.com/files/52771814"
    unzip data/mslesseg.zip \
      "MSLesSeg Dataset/info_dataset/clinical_data.csv" \
      "MSLesSeg Dataset/train/*_MASK.nii.gz" -d data/mslesseg
    uv run python scripts/validate_mslesseg.py

Findings (53 train patients, 93 subject-timepoints): our lesion volume matches the
authors' tabulated volume at Spearman r=1.0 (ratio 1000 = mm3 vs mL), and lesion
volume ~ EDSS gives Spearman r~0.31 (p~0.002) — the canonical clinico-radiological
association, complementing the near-null seen on the single-centre Mendeley cohort.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from medmcp_cohort.tools.imaging import extract_lesion_volume
from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.merge import merge_biomarkers
from medmcp_cohort.tools.stats import correlate

ROOT = Path("data/mslesseg/MSLesSeg Dataset")


def main() -> int:
    """Run the longitudinal validation; return a process exit code."""
    clinical_csv = ROOT / "info_dataset" / "clinical_data.csv"
    train = ROOT / "train"
    if not clinical_csv.is_file() or not train.is_dir():
        print(f"dataset not found ({clinical_csv}); see this script's docstring to set it up.")
        return 0

    work = Path("data/_msles")
    work.mkdir(parents=True, exist_ok=True)

    # European CSV: ';' separator, decimal comma, UTF-8 BOM. Per-timepoint EDSS + volume.
    clinical = pd.read_csv(clinical_csv, sep=";", decimal=",", encoding="utf-8-sig")
    clinical.columns = [c.strip() for c in clinical.columns]
    clinical = clinical.rename(columns={"Lesion Volume": "tab_lesion_volume"})
    clinical[["Patient", "Timepoint", "Age", "Sex", "EDSS", "tab_lesion_volume"]].to_csv(
        work / "clin.csv", index=False
    )
    cohort = ingest_table(work / "clin.csv", work, index_col="Patient", session_col="Timepoint")

    volumes = extract_lesion_volume(
        train,
        work,
        mask_glob="*_MASK.nii.gz",
        subject_pattern=r"(?P<subject>P\d+)_T\d+_MASK",
        session_pattern=r"_(?P<session>T\d+)_MASK",
    )
    merged = merge_biomarkers(
        Path(cohort["anndata_path"]),
        Path(volumes["table_path"]),
        "subject_id",
        work,
        session_column="session",
    )
    print(
        f"ingest n_obs={cohort['n_subjects']} | extract rows={volumes['n_rows']} "
        f"subjects={volumes['n_subjects']} | merge coverage={merged['coverage']} "
        f"matched={merged['n_matched']} (train-only masks vs train+test clinical)"
    )

    xcheck = correlate(
        Path(merged["anndata_path"]), x="lesion_volume_ml", y="tab_lesion_volume", method="spearman"
    )
    print(
        f"  volume self-check vs authors' tabulated: spearman r={xcheck['r']:.3f} (n={xcheck['n']})"
    )

    assoc = correlate(
        Path(merged["anndata_path"]), x="lesion_volume_ml", y="EDSS", method="spearman"
    )
    ci = [round(c, 2) for c in assoc["ci95"]]
    print(
        f"  lesion volume ~ EDSS: spearman r={assoc['r']:.3f} 95%CI={ci} p={assoc['p_value']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
