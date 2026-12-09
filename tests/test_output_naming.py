"""MedMCP's file convention in this stack: where each tool writes, and what the index skips.

Every tool that writes a cohort, table, figure or export puts it in
``<workspace>/results/medmcp/cohort/`` unless a folder is named, with a ``.json``
sidecar. The dataset index stays in ``<dataset>/.medmcp/`` and does not index the
masks, registered images and set folders other stacks write beside the scans.
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from medmcp_cohort import _outputs
from medmcp_cohort.engine.dataset_index import build_series_index
from medmcp_cohort.engine.dataset_query import load_index
from medmcp_cohort.engine.derivatives import derivative_source_stem, derived_names, is_derived
from medmcp_cohort.engine.index_freshness import folder_fingerprint
from medmcp_cohort.tools.batch import plan_batch
from medmcp_cohort.tools.cohort import define_cohort
from medmcp_cohort.tools.dataset import index_dataset, summarize_dataset
from medmcp_cohort.tools.export import export_cohort
from medmcp_cohort.tools.flow import flow_diagram
from medmcp_cohort.tools.imaging import extract_lesion_volume
from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.merge import merge_biomarkers
from medmcp_cohort.tools.transform import transform_table
from tests.dataset_fixtures import write_nifti

_OVER_32 = [{"variable": "Age", "op": ">", "value": 32}]


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace announced the way a host-native install sees it."""
    root = tmp_path / "ws"
    root.mkdir()
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(root))
    return root.resolve()


def _results(ws: Path) -> Path:
    return ws / "results" / "medmcp" / "cohort"


def _sidecar(path: str | Path) -> dict[str, object]:
    sidecar = _outputs.sidecar_path(path)
    assert sidecar.is_file(), sidecar
    return json.loads(sidecar.read_text(encoding="utf-8"))


def _medmcp_sidecar(path: Path, tool: str = "lst_ai_segment") -> None:
    _outputs.write_sidecar(path, stack="neuro-ms", tool=tool, sources=["x"])


def _clinical(ws: Path) -> Path:
    csv = ws / "data" / "clinical.csv"
    csv.parent.mkdir(parents=True)
    pd.DataFrame(
        {"Patient": [f"P{i}" for i in range(1, 5)], "Age": [31, 32, 33, 34], "EDSS": [1, 2, 3, 4]}
    ).to_csv(csv, index=False)
    return csv


def _mask(path: Path, voxels: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((6, 6, 6), dtype=np.uint8)
    data.reshape(-1)[:voxels] = 1
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(path))
    return path


# ── What the index does not count as a scan ──────────────────────────────────


def test_derivatives_beside_their_source_are_recognised(tmp_path: Path) -> None:
    """Masks, label maps, chains, set folders and their sidecars and tables."""
    folder = tmp_path / "patient01"
    names = {
        "FLAIR.nii.gz",
        "FLAIR.json",
        "FLAIR_label-lesion_desc-lstai_mask.nii.gz",
        "FLAIR_label-lesion_desc-lstai_mask.json",
        "T1w.nii.gz",
        "T1w_desc-hdbet.nii.gz",
        "T1w_desc-hdbet_space-MNI152_desc-ants.nii.gz",
        "T1w_to-MNI152_desc-ants_xfm.mat",
        "CT_desc-totalseg_dseg.nii.gz",
        "CT_desc-totalseg_dseg.tsv",
        "CT.nii.gz",
        "CT_desc-totalseg",
        "CT_desc-totalseg.json",
        "LIDC-0004",
        "LIDC-0004_label-nodule_desc-monai_mask.nii.gz",
        ".medmcp",
    }
    derived = derived_names(folder, names)
    assert derived == {
        "FLAIR_label-lesion_desc-lstai_mask.nii.gz",
        "FLAIR_label-lesion_desc-lstai_mask.json",
        "T1w_desc-hdbet.nii.gz",
        "T1w_desc-hdbet_space-MNI152_desc-ants.nii.gz",
        "T1w_to-MNI152_desc-ants_xfm.mat",
        "CT_desc-totalseg_dseg.nii.gz",
        "CT_desc-totalseg_dseg.tsv",
        "CT_desc-totalseg",
        "CT_desc-totalseg.json",
        "LIDC-0004_label-nodule_desc-monai_mask.nii.gz",
    }


def test_desc_alone_or_a_medmcp_sidecar_alone_is_not_a_derivative(tmp_path: Path) -> None:
    """BIDS derivatives (fMRIPrep) and scans converted from DICOM stay scans."""
    folder = tmp_path / "anat"
    folder.mkdir()
    # fMRIPrep: desc- names, no source beside them, no MedMCP sidecar.
    write_nifti(folder / "sub-01_desc-preproc_T1w.nii.gz", sidecar={"SkullStripped": False})
    write_nifti(folder / "sub-01_desc-brain_mask.nii.gz")
    # A scan dcm2niix converted, its sidecar extended by MedMCP: no desc- part.
    write_nifti(folder / "T2w.nii.gz", sidecar={"EchoTime": 0.1})
    _medmcp_sidecar(folder / "T2w.nii.gz", tool="convert")
    # A MedMCP mask whose source was moved away: its sidecar says what it is.
    write_nifti(folder / "PD_label-lesion_desc-lstai_mask.nii.gz")
    _medmcp_sidecar(folder / "PD_label-lesion_desc-lstai_mask.nii.gz")
    names = {p.name for p in folder.iterdir()}
    assert derived_names(folder, names) == {
        "PD_label-lesion_desc-lstai_mask.nii.gz",
        "PD_label-lesion_desc-lstai_mask.json",
    }


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("sub-01_ses-1_FLAIR_label-lesion_desc-lstai_mask", "sub-01_ses-1_FLAIR"),
        ("FLAIR_label-lesion_desc-flames_mask", "FLAIR"),
        ("T1w_desc-hdbet_space-MNI152_desc-ants", "T1w"),
        ("sub-01_label-lesion_desc-lstai_mask", "sub-01"),
        ("1-LesionSeg-Flair", None),
        ("sub-01_T1w", None),
    ],
)
def test_derivative_source_stem(stem: str, expected: str | None) -> None:
    """The source's stem is the name without its trailing key-value parts."""
    assert derivative_source_stem(stem) == expected


def test_index_skips_derivatives_and_stays_fresh_when_one_is_written(tmp_path: Path) -> None:
    """Only the scans are rows; a mask written later does not make the index stale."""
    root = tmp_path / "BraTS"
    for patient in ("patient01", "patient02"):
        write_nifti(root / patient / "FLAIR.nii.gz")
        write_nifti(root / patient / "T1w.nii.gz")
    mask = root / "patient01" / "FLAIR_label-lesion_desc-lstai_mask.nii.gz"
    write_nifti(mask)
    _medmcp_sidecar(mask)
    seg_set = root / "patient01" / "T1w_desc-totalseg"
    write_nifti(seg_set / "liver.nii.gz")
    _medmcp_sidecar(seg_set)
    write_nifti(root / "patient01" / "T1w_desc-totalseg_dseg.nii.gz")
    _outputs.write_label_table(root / "patient01" / "T1w_desc-totalseg_dseg.nii.gz", {1: "liver"})

    build = build_series_index(root)
    paths = {Path(str(p)).name for p in build.frame["path"]}
    assert paths == {"FLAIR.nii.gz", "T1w.nii.gz"}
    assert len(build.frame) == 4
    skipped = [p for p in build.problems if p.kind == "medmcp_derivatives_skipped"]
    assert len(skipped) == 1 and skipped[0].detail.startswith("6 file(s)")
    assert not any("dseg" in table.path for table in build.tables)

    before = folder_fingerprint(root)
    index_dataset(root)
    later = _mask(root / "patient02" / "FLAIR_label-lesion_desc-flames_mask.nii.gz")
    _medmcp_sidecar(later)
    assert folder_fingerprint(root) == before
    assert len(load_index(root)) == 4  # not stale: no rebuild, no refusal
    assert summarize_dataset(root)["n_subjects"] == 2


def test_a_renamed_scan_makes_the_index_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Folder mtimes no longer count, so a rename is caught by the names hash."""
    from medmcp_cohort.engine.dataset_query import StaleIndexError

    monkeypatch.setenv("MEDMCP_COHORT_AUTO_REINDEX_MAX_FILES", "0")
    root = tmp_path / "data"
    write_nifti(root / "p1" / "FLAIR.nii.gz")
    index_dataset(root)
    (root / "p1" / "FLAIR.nii.gz").rename(root / "p1" / "T2_FLAIR.nii.gz")
    with pytest.raises(StaleIndexError, match="renamed or moved"):
        load_index(root)


def test_is_derived_covers_files_inside_a_set_folder(tmp_path: Path) -> None:
    """A file inside <stem>_desc-<method>/ counts, up to the folder searched."""
    write_nifti(tmp_path / "item" / "CT.nii.gz")
    liver = tmp_path / "item" / "CT_desc-totalseg" / "liver.nii.gz"
    write_nifti(liver)
    assert is_derived(liver, below=tmp_path / "item")
    assert not is_derived(tmp_path / "item" / "CT.nii.gz", below=tmp_path / "item")


# ── Tools: default place, named folder, named file, sidecar ──────────────────


def test_ingest_table_default_named_folder_and_sidecar(ws: Path) -> None:
    """``results/medmcp/cohort/<table>.h5ad`` by default; a named folder as is."""
    csv = _clinical(ws)
    result = ingest_table(csv, index_col="Patient")
    assert Path(result["anndata_path"]) == _results(ws) / "clinical.h5ad"
    record = _sidecar(result["anndata_path"])
    assert result["sidecar_path"] == str(_results(ws) / "clinical.json")
    assert record["Sources"] == [str(csv.resolve())]
    assert record["GeneratedBy"][0]["Tool"] == "ingest_table"  # type: ignore[index]
    assert record["Parameters"]["index_col"] == "Patient"  # type: ignore[index]

    named = ingest_table(csv, ws / "mine", index_col="Patient")
    assert Path(named["anndata_path"]) == ws / "mine" / "clinical.h5ad"
    assert (ws / "mine" / "clinical.json").is_file()


def test_a_sidecar_never_replaces_an_input(ws: Path) -> None:
    """``clinical.json`` ingested into its own folder keeps its file; no sidecar."""
    table = ws / "data" / "clinical.json"
    table.parent.mkdir(parents=True)
    records = [{"Patient": "P1", "Age": 30}, {"Patient": "P2", "Age": 40}]
    table.write_text(json.dumps(records), encoding="utf-8")
    result = ingest_table(table, table.parent, index_col="Patient")
    assert result["sidecar_path"] is None
    assert json.loads(table.read_text(encoding="utf-8")) == records


def test_define_cohort_default_named_and_sidecars(ws: Path) -> None:
    """Filtered cohort, flow record and figure in results/, each with a sidecar."""
    cohort = Path(ingest_table(_clinical(ws), index_col="Patient")["anndata_path"])
    result = define_cohort(cohort, _OVER_32)  # type: ignore[arg-type]
    out = _results(ws)
    assert Path(result["anndata_path"]) == out / "clinical_filtered.h5ad"
    assert Path(result["flow_path"]) == out / "clinical_filtered_flow.json"
    assert Path(result["flow_figure_path"]) == out / "clinical_filtered_flow-figure.png"
    assert sorted(result["sidecar_paths"]) == sorted(
        str(out / name)
        for name in (
            "clinical_filtered.json",
            "clinical_filtered_flow_provenance.json",
            "clinical_filtered_flow-figure.json",
        )
    )
    assert "steps" in json.loads(Path(result["flow_path"]).read_text(encoding="utf-8"))
    assert _sidecar(result["anndata_path"])["Parameters"]["filters"] == _OVER_32  # type: ignore[index]

    named = define_cohort(cohort, _OVER_32, output_dir=ws / "mine", name="older")  # type: ignore[arg-type]
    assert Path(named["anndata_path"]) == ws / "mine" / "older.h5ad"
    assert (ws / "mine" / "older.json").is_file()


def test_export_cohort_table_only_and_with_scans(ws: Path) -> None:
    """The CSV alone is a result; with scans the export is a folder of its own."""
    cohort = Path(ingest_table(_clinical(ws), index_col="Patient")["anndata_path"])
    alone = export_cohort(cohort)
    assert Path(alone["clinical_path"]) == _results(ws) / "clinical_clinical.csv"
    assert alone["sidecar_path"] == str(_results(ws) / "clinical_clinical.json")

    scans = ws / "scans"
    for patient in ("P1", "P2"):
        write_nifti(scans / patient / "FLAIR.nii.gz")
    folder = export_cohort(cohort, scans_dir=scans, copy_mode="symlink")
    export_dir = _results(ws) / "clinical_export"
    assert Path(folder["output_dir"]) == export_dir
    assert Path(folder["clinical_path"]) == export_dir / "clinical.csv"
    assert (export_dir / "P1" / "FLAIR.nii.gz").exists()
    record = _sidecar(folder["clinical_path"])
    assert record["ScanFolders"] == ["P1", "P2"]
    assert record["Parameters"]["copy_mode"] == "symlink"  # type: ignore[index]

    named = export_cohort(cohort, ws / "share", scans_dir=scans)
    assert Path(named["clinical_path"]) == ws / "share" / "clinical.csv"
    assert (ws / "share" / "P2" / "FLAIR.nii.gz").is_file()


def test_flow_diagram_default_and_named(ws: Path) -> None:
    """Figure in three formats with one sidecar, counts CSV with its own."""
    cohort = Path(ingest_table(_clinical(ws), index_col="Patient")["anndata_path"])
    flow = define_cohort(cohort, _OVER_32)  # type: ignore[arg-type]
    result = flow_diagram([{"kind": "cohort", "path": flow["flow_path"]}])
    out = _results(ws)
    assert Path(result["png_path"]) == out / "flow_diagram.png"
    assert Path(result["counts_path"]) == out / "flow_diagram_counts.csv"
    assert sorted(result["sidecar_paths"]) == [
        str(out / "flow_diagram.json"),
        str(out / "flow_diagram_counts.json"),
    ]
    assert set(_sidecar(result["png_path"])["Formats"]) == {"png", "svg", "pdf"}  # type: ignore[arg-type]
    named = flow_diagram(
        [{"kind": "cohort", "path": flow["flow_path"]}], ws / "paper", name="figure1"
    )
    assert Path(named["pdf_path"]) == ws / "paper" / "figure1.pdf"


def test_plan_batch_default_and_skips_derivatives_beside_scans(ws: Path) -> None:
    """``*FLAIR*`` is not made ambiguous by a mask written beside FLAIR."""
    cohort = Path(ingest_table(_clinical(ws), index_col="Patient")["anndata_path"])
    scans = ws / "scans"
    for patient in ("P1", "P2", "P3", "P4"):
        write_nifti(scans / patient / "FLAIR.nii.gz")
    mask = _mask(scans / "P1" / "FLAIR_label-lesion_desc-lstai_mask.nii.gz")
    _medmcp_sidecar(mask)
    result = plan_batch(cohort, scans, {"flair": "*FLAIR*"})
    assert Path(result["plan_path"]) == _results(ws) / "clinical_batch_plan.csv"
    assert result["n_ok"] == 4
    assert result["sidecar_path"] == str(_results(ws) / "clinical_batch_plan.json")
    asked = plan_batch(cohort, scans, {"mask": "*_desc-lstai_mask.nii.gz"}, ws / "plans")
    assert Path(asked["plan_path"]) == ws / "plans" / "clinical_batch_plan.csv"
    assert asked["n_ok"] == 1


def test_extract_lesion_volume_finds_convention_masks_by_default(ws: Path) -> None:
    """Default glob: the convention's names; sidecars are never read as masks."""
    data = ws / "BraTS"
    for i, patient in enumerate(("P1", "P2", "P3"), start=1):
        write_nifti(data / patient / "FLAIR.nii.gz")
        mask = _mask(data / patient / "FLAIR_label-lesion_desc-lstai_mask.nii.gz", voxels=i)
        _medmcp_sidecar(mask)
    result = extract_lesion_volume(data)
    assert Path(result["table_path"]) == _results(ws) / "BraTS_lesion_volumes.csv"
    assert result["n_subjects"] == 3
    assert result["mask_glob"].startswith("*_label-lesion_desc-*_mask.nii.gz")
    record = _sidecar(result["table_path"])
    assert len(record["Sources"]) == 3  # type: ignore[arg-type]
    # A broad glob also matches the sidecars; only the images are read.
    broad = extract_lesion_volume(data, ws / "mine", mask_glob="*lesion*")
    assert Path(broad["table_path"]) == ws / "mine" / "BraTS_lesion_volumes.csv"
    assert broad["n_rows"] == 3
    # Two methods per patient: name one.
    _mask(data / "P1" / "FLAIR_label-lesion_desc-flames_mask.nii.gz")
    with pytest.raises(ValueError, match="collide"):
        extract_lesion_volume(data)
    one = extract_lesion_volume(data, mask_glob="*_label-lesion_desc-flames_mask.nii.gz")
    assert one["n_rows"] == 1


def test_extract_lesion_volume_reads_old_names_and_ids_from_stems(ws: Path) -> None:
    """Old neuro-ms names are found without a glob; stem ids drop the derivative parts."""
    old = ws / "old"
    _mask(old / "P1" / "FLAIR_seg-lst.nii.gz")
    _mask(old / "P2" / "FLAIR_seg-lst.nii.gz")
    assert extract_lesion_volume(old)["n_subjects"] == 2
    flat = ws / "flat"
    for subject in ("sub-01", "sub-02"):
        _mask(flat / f"{subject}_label-lesion_desc-lstai_mask.nii.gz")
    result = extract_lesion_volume(flat, id_from="stem")
    assert set(result["preview"]) == {"sub-01", "sub-02"}


def test_merge_biomarkers_default_and_named(ws: Path) -> None:
    """``<cohort>_merged.h5ad`` with a sidecar naming both inputs."""
    cohort = Path(ingest_table(_clinical(ws), index_col="Patient")["anndata_path"])
    table = ws / "data" / "volumes.csv"
    pd.DataFrame({"subject_id": ["P1", "P2", "P3", "P4"], "vol": [1, 2, 3, 4]}).to_csv(
        table, index=False
    )
    result = merge_biomarkers(cohort, table, "subject_id")
    assert Path(result["anndata_path"]) == _results(ws) / "clinical_merged.h5ad"
    assert _sidecar(result["anndata_path"])["Sources"] == [str(cohort), str(table.resolve())]
    named = merge_biomarkers(cohort, table, "subject_id", ws / "mine")
    assert Path(named["anndata_path"]) == ws / "mine" / "clinical_merged.h5ad"


def test_transform_table_default_named_file_and_sidecar(ws: Path) -> None:
    """Default ``<first input>_transformed.csv``; a named output_path used exactly."""
    csv = _clinical(ws)
    result = transform_table([str(csv)])
    out = _results(ws) / "clinical_transformed.csv"
    assert Path(result["output_path"]) == out
    assert Path(result["log_path"]) == _results(ws) / "clinical_transformed.transform.json"
    assert result["sidecar_path"] == str(_results(ws) / "clinical_transformed.json")
    record = _sidecar(out)
    assert record["TransformLog"] == result["log_path"]
    assert record["Sources"] == [str(csv.resolve())]
    named = transform_table([str(csv)], ws / "tables" / "mine.csv")
    assert Path(named["output_path"]) == ws / "tables" / "mine.csv"
    assert (ws / "tables" / "mine.json").is_file()
