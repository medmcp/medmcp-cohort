"""Where the index gets a corpus variant wrong today: ``(variant, aspect) -> reason``.

Each entry becomes a strict ``xfail`` in ``tests/test_layout_corpus.py``: when a
fix makes the aspect pass, the test turns into an XPASS failure and the entry
must be deleted here. Line numbers refer to
``src/medmcp_cohort/engine/dataset_index.py`` at the time of writing; the full
analysis is in ``medmcp-design/research/layout-robustness.md``.
"""

from __future__ import annotations

from typing import Final

_DATE_FOLDER = (
    "_SESSION_DIR / _LABEL_DATE only know YYYYMMDD and YYYY-MM-DD (optionally after a "
    "ses-/visit- prefix in BIDS): the visit folder is not a session, so every visit "
    "collapses into session '1' and has no date"
)
_RELATIVE = "_SESSION_DIR has no 'day' word: day0/day7/... are not sessions and collapse into one"

KNOWN_GAPS: Final[dict[tuple[str, str], str]] = {
    # ---- PACS DICOM ---------------------------------------------------------
    ("dicom_no_study_date", "dates"): (
        "_dicom_row reads StudyDate, AcquisitionDate, AcquisitionDateTime, SeriesDate but "
        "not ContentDate"
    ),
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
    ("nifti_flat_v_number", "sessions"): (
        "_SESSION_IN_NAME knows study/ses/session/tp/timepoint/visit/week, not V1/V2"
    ),
    ("nifti_flat_v_number", "order"): "all visits collapse into one session",
    ("nifti_mixed_formats", "series"): (
        "_walk only collects .nii/.nii.gz and DICOM; .mha and .nrrd images are invisible"
    ),
    ("nifti_masks", "labels"): (
        "a file in masks/ is marked derived (_MASK_DIRS) but object_kind comes only from "
        "the name rule, which does not split 'brainmask'"
    ),
    ("nifti_processed_copies", "labels"): (
        "_PROCESSED_NAME lacks 'brain' (FSL BET output T1_brain); FLAIR_to_T1_warped is "
        "named after the target T1 (first matching rule wins)"
    ),
    # ---- Longitudinal -------------------------------------------------------
    **{
        (variant, aspect): _DATE_FOLDER
        for variant in (
            "long_dates_german",
            "long_dates_underscore",
            "long_dates_with_text",
            "long_dates_ses_prefix",
        )
        for aspect in ("sessions", "dates", "order")
    },
    ("long_dates_german_coded_subjects", "subjects"): (
        "neither MSB-0231 (_SUBJECT_DIR prefixes) nor 15.01.2021 (_SESSION_DIR) is "
        "recognised, so the visit folder becomes the subject and _assign_collections "
        "prefixes it: every visit is a separate person"
    ),
    ("long_dates_german_coded_subjects", "dates"): _DATE_FOLDER,
    ("long_dates_german_coded_subjects", "order"): _DATE_FOLDER,
    ("long_relative_days", "sessions"): _RELATIVE,
    ("long_relative_days", "order"): _RELATIVE,
    ("long_shifted_early", "dates"): (
        "parse_date rejects every year <= 1925 as a placeholder (_PLACEHOLDER_YEAR), "
        "including real dates shifted into the 1910s"
    ),
    ("long_shifted_early", "order"): (
        "with the dates rejected, DICOM sessions fall back to StudyInstanceUID labels and "
        "are ordered by UID"
    ),
    ("long_shifted_early", "findings"): "placeholder_date reported for distinct shifted dates",
    ("long_pre_post", "order"): (
        "undated sessions are ordered by natural sort of the label; 'post' < 'pre'"
    ),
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
