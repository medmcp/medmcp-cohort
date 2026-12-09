"""Files MedMCP tools wrote beside their sources: derivatives, never scans.

Under MedMCP's file convention (``_outputs.py``, NAMING.md in medmcp-template) a
mask, label map, probability map, registered or skull-stripped image or transform
is written into the folder of the image it was made from, as
``<source stem>[_space-X][_<key>-X…][_label-X]_desc-<method>[_<suffix>]`` with a
``.json`` sidecar; a set of files made together goes into a folder
``<source stem>_desc-<method>/``; a label map gets ``<name>_dseg.tsv``. The
dataset index must not count any of these as scans, nor their sidecars and label
tables as the dataset's metadata.

A file or folder counts as such a derivative when its name has a ``desc-<method>``
part **and** either

- its source lies beside it: the part of its name before one of its
  ``key-value`` parts is the name (without extension) of another file or folder
  in the same folder (``FLAIR_label-lesion_desc-lstai_mask.nii.gz`` beside
  ``FLAIR.nii.gz``; a chain ``T1w_desc-hdbet_space-MNI152_desc-ants.nii.gz``
  beside ``T1w.nii.gz`` or ``T1w_desc-hdbet.nii.gz``), or
- its sidecar says MedMCP made it (it has the ``MedMCPConvention`` key).

The ``desc-`` part alone is not enough: a BIDS derivatives dataset (fMRIPrep's
``sub-01_desc-preproc_T1w.nii.gz``) uses it for the data itself. The sidecar
alone is not enough either: a scan converted from DICOM keeps dcm2niix's sidecar,
which MedMCP extends with the same key, and it is still a scan.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Final

from medmcp_cohort._outputs import split_extension

#: The key every MedMCP sidecar carries (``_outputs.write_sidecar``).
CONVENTION_KEY: Final = "MedMCPConvention"

_ENTITY = re.compile(r"^[A-Za-z0-9]+-[A-Za-z0-9]+$")
_DESC = re.compile(r"^desc-[A-Za-z0-9]+$")
#: Metadata of a derivative, matched by its stem: the sidecar and a label table.
_METADATA_EXTENSIONS: Final = (".json", ".tsv")
_PROVENANCE: Final = "_provenance"


def has_desc_part(name: str) -> bool:
    """Whether a file or folder name has a ``desc-<method>`` part."""
    return any(_DESC.match(part) for part in split_extension(name)[0].split("_"))


def source_candidates(stem: str) -> list[str]:
    """The names the source of a derivative named *stem* can have, shortest first.

    The start of the name up to each ``key-value`` part that is, or is followed
    by, a ``desc-`` part: ``sub-01_ses-1_FLAIR_label-lesion_desc-lstai_mask``
    gives ``sub-01``, ``sub-01_ses-1`` and ``sub-01_ses-1_FLAIR``. Empty for a
    name without a ``desc-`` part.
    """
    parts = stem.split("_")
    out: list[str] = []
    for i in range(1, len(parts)):
        if _ENTITY.match(parts[i]) and any(_DESC.match(p) for p in parts[i:]):
            out.append("_".join(parts[:i]))
    return out


def derivative_source_stem(stem: str) -> str | None:
    """The stem of the image a derivative named *stem* was made from, or None.

    The name without its trailing ``key-value`` parts (and the suffix after
    ``desc-``): ``sub-01_ses-1_FLAIR`` for
    ``sub-01_ses-1_FLAIR_label-lesion_desc-lstai_mask``, ``T1w`` for the chain
    ``T1w_desc-hdbet_space-MNI152_desc-ants``. A leading ``key-value`` part
    stays (``sub-01`` for ``sub-01_label-lesion_desc-lstai_mask``). None for a
    name without a ``desc-`` part.
    """
    parts = stem.split("_")
    if not any(_DESC.match(p) for p in parts[1:]):
        return None
    end = len(parts)
    if not _ENTITY.match(parts[-1]):
        end -= 1  # the suffix (mask, dseg, xfm, ...)
    while end > 1 and _ENTITY.match(parts[end - 1]):
        end -= 1
    return "_".join(parts[:end])


def _is_medmcp_sidecar(path: Path) -> bool:
    try:
        loaded: object = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    return isinstance(loaded, dict) and CONVENTION_KEY in loaded


def derived_names(folder: Path, names: Iterable[str]) -> set[str]:
    """The entries of *folder* that MedMCP derived from a source beside them.

    Args:
        folder: The folder the entries are in (sidecars are read from it).
        names: The names of its entries (files and folders).

    Returns:
        The derivatives (files and set folders), their ``.json`` sidecars (and
        ``_provenance.json`` records) and their ``_dseg.tsv`` label tables.
    """
    listed = {name for name in names if not name.startswith(".")}
    stems: dict[str, str] = {}
    for name in listed:
        stem, ext = split_extension(name)
        if ext.lower() not in _METADATA_EXTENSIONS:
            stems[name] = stem
    present = set(stems.values()) | set(stems)
    derived: set[str] = set()
    derived_stems: set[str] = set()
    for name, stem in stems.items():
        candidates = source_candidates(stem)
        if not candidates:
            continue
        beside = any(candidate in present for candidate in candidates)
        sidecars = {f"{stem}.json", f"{name}.json"} & listed
        if beside or any(_is_medmcp_sidecar(folder / sidecar) for sidecar in sidecars):
            derived.add(name)
            derived_stems.update({stem, name})
    for name in listed - set(stems):
        stem = split_extension(name)[0]
        if stem in derived_stems or (
            stem.endswith(_PROVENANCE) and stem[: -len(_PROVENANCE)] in derived_stems
        ):
            derived.add(name)
    return derived


def is_derived(path: Path, *, below: Path | None = None) -> bool:
    """Whether *path*, or a folder it lies in (up to *below*), is a MedMCP derivative.

    A file inside a set folder (``FLAIR_desc-totalseg/liver.nii.gz``) counts.
    """
    current = path
    while True:
        parent = current.parent
        if parent == current or (below is not None and current == below):
            return False
        try:
            names = os.listdir(parent)
        except OSError:
            return False
        if current.name in derived_names(parent, names):
            return True
        if below is None:
            return False
        current = parent
