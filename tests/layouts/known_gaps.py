"""Where the index gets a corpus variant wrong today: ``(variant, aspect) -> reason``.

Each entry becomes a strict ``xfail`` in ``tests/test_layout_corpus.py``: when a
fix makes the aspect pass, the test turns into an XPASS failure and the entry
must be deleted here. Line numbers refer to
``src/medmcp_cohort/engine/dataset_index.py`` at the time of writing; the full
analysis is in ``medmcp-design/research/layout-robustness.md``.
"""

from __future__ import annotations

from typing import Final

KNOWN_GAPS: Final[dict[tuple[str, str], str]] = {
    # ---- PACS DICOM ---------------------------------------------------------
    ("dicom_vendor_siemens", "labels"): (
        "MOSAIC: n_slices is the number of files (volumes); NumberOfImagesInMosaic "
        "(0019,100A) / ImageType MOSAIC is not read"
    ),
    ("dicom_anon_same_id", "subjects"): (
        "subject_id is PatientID whenever it is non-empty; an id shared by different "
        "PatientNames / StudyInstanceUIDs / patient folders is not questioned"
    ),
    # ---- BIDS ---------------------------------------------------------------
    ("bids_sidecar_inheritance", "dates"): (
        "only the same-stem sidecar is read (_nifti_row: path.with_name(stem + '.json')); "
        "the BIDS inheritance principle is not applied"
    ),
    ("bids_sidecar_inheritance", "labels"): (
        "dataset-level T1w.json / task-rest_bold.json are not inherited, so TR and field "
        "strength stay empty"
    ),
    ("bids_sidecar_inheritance", "findings"): (
        "image_without_sidecar fires although a dataset-level sidecar applies, and "
        "sidecar_without_image fires on the subject-level sub-01_T1w.json"
    ),
    ("bids_bidsignore", "series"): ".bidsignore is not read; ignored files are indexed as raw",
    ("bids_bidsignore", "subjects"): (
        "a non-BIDS folder at the dataset root (extra_data/) becomes a subject"
    ),
    ("bids_bidsignore", "sessions"): "the extra_data/ 'subject' brings its own session",
    ("bids_sourcedata", "series"): (
        "sourcedata/ is walked like raw data; its DICOMs become raw series"
    ),
    ("bids_sourcedata", "subjects"): (
        "sourcedata DICOMs are grouped by their original PatientID: extra subjects"
    ),
    ("bids_sourcedata", "sessions"): "sourcedata DICOMs add dated sessions of their own",
    # ---- Nested NIfTI -------------------------------------------------------
    # ---- Longitudinal -------------------------------------------------------
    # ---- Faults -------------------------------------------------------------
    ("fault_zero_byte", "reported"): (
        "_is_dicom_candidate silently skips extension-less files without 'DICM'"
    ),
    ("fault_truncated_dicom", "reported"): (
        "headers are read with stop_before_pixels; a file cut in its pixel data is never noticed"
    ),
    ("fault_truncated_nifti", "reported"): (
        "only the NIfTI header is read; short voxel data and a bad gzip CRC are not checked"
    ),
    ("fault_no_preamble", "reported"): (
        "an extension-less raw dataset (no preamble/DICM) is skipped silently by "
        "_is_dicom_candidate; with .dcm it is read without force=True and lost as "
        "InvalidDicomError"
    ),
    ("fault_missing_tags", "reported"): (
        "no check that an image SOP instance has PixelData, nor a note when "
        "ImagePositionPatient / ImageOrientationPatient are missing (plane just 'unknown')"
    ),
    ("fault_charsets", "reported"): (
        "undecodable or mis-declared text and over-long values are decoded with "
        "replacement characters by pydicom and not reported"
    ),
    ("fault_slices", "reported"): (
        "series are grouped by SeriesInstanceUID only: one stack split over two UIDs gives "
        "two half-series without a note; mixed matrix sizes inside a series are not "
        "checked"
    ),
    ("fault_nifti_values", "reported"): (
        "header-only: NaN/inf voxels and NaN scl_slope are not seen; an all-zero affine "
        "gives plane 'unknown' without a note"
    ),
    ("fault_symlinks", "reported"): (
        "_walk treats a folder symlink as a file (is_dir(follow_symlinks=False)) and "
        "_is_dicom_candidate drops it silently; a symlink loop is never mentioned"
    ),
}
