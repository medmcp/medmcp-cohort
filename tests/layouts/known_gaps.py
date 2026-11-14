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
    # ---- BIDS ---------------------------------------------------------------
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
