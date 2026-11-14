"""All corpus variants, in report order."""

from __future__ import annotations

from tests.layouts import corpus_bids, corpus_dicom, corpus_faults, corpus_formats, corpus_nifti
from tests.layouts.evaluate import Variant

GROUPS: tuple[str, ...] = ("PACS DICOM", "BIDS", "Nested NIfTI", "Longitudinal", "Faults")

VARIANTS: list[Variant] = [
    *corpus_dicom.VARIANTS,
    *corpus_bids.VARIANTS,
    *corpus_nifti.VARIANTS,
    *corpus_faults.VARIANTS,
    *corpus_formats.VARIANTS,
]
assert len({variant.id for variant in VARIANTS}) == len(VARIANTS), "variant ids must be unique"
