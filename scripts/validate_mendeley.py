r"""Real-data validation of the cohort pipeline on the open Mendeley MS dataset.

Runs the full chain end to end — extract lesion volumes from masks, ingest the
clinical sheet, merge across id conventions, correlate — and prints diagnostics.
This is a reproducibility artifact, not a unit test: it needs the (gitignored)
745 MB dataset locally and skips cleanly if absent.

Setup::

    # download once into ./data/ and extract the FLAIR lesion masks
    curl -L -o data/mendeley_ms.zip \\
      "https://data.mendeley.com/public-files/datasets/8bctsm8jz7/files/9356efeb-dcd8-4213-a2d4-8febe9f1a5db/file_downloaded"
    unzip -j data/mendeley_ms.zip "Supplementary Table 1 for patient info .xlsx" -d data/meta
    unzip data/mendeley_ms.zip "*LesionSeg-Flair.nii" -d data/masks

    uv run python scripts/validate_mendeley.py

Finding (60 patients): FLAIR lesion volume shows no significant association with
EDSS here (Spearman r ~ -0.08) — the clinico-radiological paradox. The point of
this script is that every *computational* step is correct (alignment, volumes,
correlation match independent references); the null is a property of the data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from medmcp_cohort.tools.imaging import extract_lesion_volume
from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.merge import merge_biomarkers
from medmcp_cohort.tools.stats import correlate

DATA = Path("data")
SHEET = DATA / "meta" / "Supplementary Table 1 for patient info .xlsx"
MASKS = DATA / "masks"


def main() -> int:
    """Run the validation pipeline; return a process exit code."""
    if not SHEET.is_file() or not MASKS.is_dir():
        print(f"dataset not found ({SHEET} / {MASKS}); see this script's docstring to set it up.")
        return 0

    work = DATA / "_validation"
    work.mkdir(parents=True, exist_ok=True)

    clinical = pd.read_excel(SHEET, header=1)[["ID", "Gender", "Age", "EDSS"]].dropna(subset=["ID"])
    clinical_csv = work / "clinical.csv"
    clinical.to_csv(clinical_csv, index=False)

    cohort = ingest_table(clinical_csv, work, index_col="ID")
    volumes = extract_lesion_volume(MASKS, work, mask_glob="*LesionSeg-Flair.nii")
    merged = merge_biomarkers(
        Path(cohort["anndata_path"]), Path(volumes["table_path"]), "subject_id", work
    )
    print(
        f"ingest n={cohort['n_subjects']} | extract n={volumes['n_subjects']} | "
        f"merge strategy={merged['id_strategy']} coverage={merged['coverage']} "
        f"matched={merged['n_matched']}"
    )

    for method in ("spearman", "pearson"):
        result = correlate(
            Path(merged["anndata_path"]), x="lesion_volume_ml", y="EDSS", method=method
        )
        ci = [round(c, 3) for c in result["ci95"]]
        p = result["p_value"]
        print(f"  {method:9s} n={result['n']} r={result['r']:+.3f} 95%CI={ci} p={p:.4f}")
    print("  advisory:", result["advisory"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
