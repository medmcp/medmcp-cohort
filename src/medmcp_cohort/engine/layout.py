"""Folder layouts that name subjects in file names rather than folders.

Read once per dataset before the images are described, from the file list
only (and a ``dataset.json`` when there is one):

* **Flat folders per sequence or split** — IXI ``T1/IXI002-Guys-0828-T1.nii.gz``,
  SPIDER ``images/1_t1.mha``, the Medical Segmentation Decathlon
  ``imagesTr/la_003.nii.gz`` and nnU-Net ``imagesTr/case_0001_0000.nii.gz``:
  the folder names a sequence, a split or "images", and the subject is the
  case id at the start of each file name.
* **Label folders next to image folders** — ``labelsTr/la_003.nii.gz`` or
  ``masks/1_t1.mha`` with the same file name as an image: a segmentation of
  that image.
* **Version folders** — WMH 2017 ``<case>/orig/`` and ``<case>/pre/``: two
  versions of one case's images, the preprocessed one derived.
* **Annotation trees** — ``additional_annotations/observer_o3/training/...``:
  extra segmentations of cases indexed elsewhere, not new subjects.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

from medmcp_cohort.engine.series_rules import classify_sequence

#: A folder that holds images (or labels) of many cases rather than one case.
_CONTAINER_WORD = re.compile(
    r"^(?:images?|imgs?|labels?|masks?|segmentations?|segs?|volumes?|scans?|data|nifti|niftis|"
    r"raw|gt|ground[-_ ]?truth|annotations?|channels?)"
    r"(?:[-_ ]?(?:tr|ts|va|train(?:ing)?|test(?:ing)?|val(?:idation)?))?$",
    re.IGNORECASE,
)
#: A container whose files are segmentations.
MASK_CONTAINER: Final = re.compile(
    r"^(?:labels?|[a-z]*[-_ ]?masks?|segmentations?|segs?|gt|ground[-_ ]?truth|annotations?)"
    r"(?:[-_ ]?(?:tr|ts|va|train(?:ing)?|test(?:ing)?|val(?:idation)?))?$",
    re.IGNORECASE,
)
_TEST_SPLIT = re.compile(r"(?:ts|test(?:ing)?)$", re.IGNORECASE)
_VALIDATION_SPLIT = re.compile(r"(?:va|val(?:idation)?)$", re.IGNORECASE)
_TRAIN_SPLIT = re.compile(r"(?:tr|train(?:ing)?)$", re.IGNORECASE)
#: Case id at the start of a file name: ``IXI002``, ``la_003``, ``prostate_00``, ``1``.
_CASE_ID = re.compile(r"^((?:[A-Za-z]+[-_]?)?\d+)(?=$|[-_.])")
#: nnU-Net channel suffix of an image file: ``case_0001_0000``.
_CHANNEL = re.compile(r"_(\d{4})$")
#: Folder names that hold an unprocessed and a processed version of one case.
_ORIGINAL_VERSION = frozenset({"orig", "original", "raw"})
_PROCESSED_VERSION = frozenset({"pre", "preprocessed", "processed", "preproc"})
#: Folders of an annotation tree: extra segmentations by other raters.
ANNOTATION_DIR: Final = re.compile(
    r"^(?:(?:additional|extra|individual)[-_ ]?)?(?:annotations?|annotators?|observers?|raters?)$"
    r"|^(?:observer|rater|annotator|reader)[-_ ]?\w*$",
    re.IGNORECASE,
)
#: A file named by a DICOM UID (LUNA16 ``subset0/<SeriesInstanceUID>.mhd``).
_UID_NAME = re.compile(r"[0-2](?:\.\d+){4,}")
#: A word in a folder name that says it holds masks (``seg-lungs-LUNA16``).
_MASK_WORD = re.compile(
    r"(?<![a-z])(?:seg|segs|segmentations?|masks?|labels?|gt|ground[-_ ]?truth)(?![a-z])",
    re.IGNORECASE,
)
#: A fraction of the files of a folder that must carry a case id.
_MIN_ID_SHARE: Final = 0.8


@dataclass(frozen=True)
class FileCase:
    """Subject and split read from a file name in a flat container folder.

    Attributes:
        subject: The case id (``IXI002``, ``la_003``).
        split: ``training``, ``test``, ``validation`` or empty.
        channel: The nnU-Net channel number, or None.
        name_text: The file name without the case id and channel, for the
            sequence rules (``Guys-0828-T1``).
        container: The folder name (``T1``, ``imagesTr``).
    """

    subject: str
    split: str
    channel: int | None
    name_text: str
    container: str


@dataclass
class Layout:
    """Layout facts for the volume files of one dataset (see the module docstring).

    Attributes:
        cases: Files whose subject comes from their name.
        linked_masks: Label file -> the image file of the same name it segments.
        version_dirs: Folders that are a version of a case (``orig``, ``pre``).
        channels: Container folder -> channel names from ``dataset.json``
            (``{0: "T2", 1: "ADC"}`` or ``{0: "MRI"}``).
        uid_dirs: Folders whose files are named by a DICOM UID, one scan per file.
        mask_dirs: Such folders whose name says they hold masks.
    """

    cases: dict[Path, FileCase] = field(default_factory=lambda: {})
    linked_masks: dict[Path, Path] = field(default_factory=lambda: {})
    version_dirs: set[Path] = field(default_factory=lambda: set())
    channels: dict[Path, dict[int, str]] = field(default_factory=lambda: {})
    uid_dirs: set[Path] = field(default_factory=lambda: set())
    mask_dirs: set[Path] = field(default_factory=lambda: set())


def _split_of(folder: str) -> str:
    if _TEST_SPLIT.search(folder):
        return "test"
    if _VALIDATION_SPLIT.search(folder):
        return "validation"
    if _TRAIN_SPLIT.search(folder):
        return "training"
    return ""


def is_container(folder: str) -> bool:
    """Whether a folder name names images of many cases: a sequence, a split or 'images'."""
    if _CONTAINER_WORD.fullmatch(folder) or MASK_CONTAINER.fullmatch(folder):
        return True
    if ANNOTATION_DIR.fullmatch(folder):
        return True
    label = classify_sequence([("filename", folder)]).label
    return label not in {"unknown", "segmentation", "localizer", "calibration"}


def _case_of(stem: str, container: str) -> tuple[str, int | None, str] | None:
    channel: int | None = None
    base = stem
    found = _CHANNEL.search(stem)
    if found is not None and not MASK_CONTAINER.fullmatch(container):
        channel, base = int(found.group(1)), stem[: found.start()]
    match = _CASE_ID.match(base)
    if match is None:
        return None
    case = match.group(1)
    # "T1.nii.gz", "CT1.nii.gz" in a timepoint folder name a sequence, not a case.
    if classify_sequence([("filename", case)]).label != "unknown":
        return None
    return case, channel, base[match.end() :].strip("-_.")


def _channel_names(folder: Path) -> dict[int, str]:
    """Channel names of an MSD / nnU-Net ``dataset.json`` next to *folder*."""
    path = folder.parent / "dataset.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    data = cast("dict[str, Any]", data)
    names = data.get("channel_names") or data.get("modality")
    if not isinstance(names, dict):
        return {}
    out: dict[int, str] = {}
    for key, value in cast("dict[object, object]", names).items():
        try:
            out[int(str(key))] = str(value)
        except ValueError:
            continue
    return out


def read_layout(paths: list[Path], strip_suffix: Any) -> Layout:
    """Read the layout facts of a dataset from its volume file paths.

    Args:
        paths: Every NIfTI / MetaImage / NRRD file of the dataset.
        strip_suffix: Function turning a file name into its stem.

    Returns:
        The :class:`Layout`.
    """
    layout = Layout()
    by_folder: dict[Path, list[Path]] = {}
    for path in paths:
        by_folder.setdefault(path.parent, []).append(path)

    # Version folders: a case folder holding both an original and a processed version.
    children: dict[Path, set[str]] = {}
    for folder in by_folder:
        children.setdefault(folder.parent, set()).add(folder.name.lower())
    for folder in by_folder:
        names = children.get(folder.parent, set())
        both = bool(names & _ORIGINAL_VERSION) and bool(names & _PROCESSED_VERSION)
        if both and folder.name.lower() in _ORIGINAL_VERSION | _PROCESSED_VERSION:
            layout.version_dirs.add(folder)

    stems: dict[Path, dict[str, Path]] = {}
    for folder, files in by_folder.items():
        if not is_container(folder.name):
            continue
        found: dict[Path, tuple[str, int | None, str]] = {}
        for path in files:
            case = _case_of(strip_suffix(path.name), folder.name)
            if case is not None:
                found[path] = case
        ids = Counter(case for case, _, _ in found.values())
        channels = _channel_names(folder)
        # One case is enough beside a dataset.json (MSD / nnU-Net); otherwise the
        # ids must vary, or a folder of one patient's series would be split.
        enough = len(ids) >= 2 or (len(ids) == 1 and bool(channels))
        if not enough or len(found) < _MIN_ID_SHARE * len(files):
            continue
        split = _split_of(folder.name)
        if channels:
            layout.channels[folder] = channels
        for path, (case, channel, rest) in found.items():
            layout.cases[path] = FileCase(case, split, channel, rest, folder.name)
        stems[folder] = {strip_suffix(path.name): path for path in files}

    # Files named by a DICOM UID (LUNA16): one scan per file, whatever the folder is
    # called. The UID is the only key; the patient behind it is not recorded.
    for folder, files in by_folder.items():
        if folder in stems:
            continue
        uids = [path for path in files if _UID_NAME.fullmatch(strip_suffix(path.name))]
        if len(uids) < 2 or len(uids) < _MIN_ID_SHARE * len(files):
            continue
        layout.uid_dirs.add(folder)
        if _MASK_WORD.search(folder.name.replace("_", " ")):
            layout.mask_dirs.add(folder)
        for path in uids:
            layout.cases[path] = FileCase(strip_suffix(path.name), "", None, "", folder.name)
        stems[folder] = {strip_suffix(path.name): path for path in files}

    # A label container next to an image container with the same file names.
    def is_mask_folder(folder: Path) -> bool:
        return bool(MASK_CONTAINER.fullmatch(folder.name)) or folder in layout.mask_dirs

    for folder, names in stems.items():
        if not is_mask_folder(folder):
            continue
        for sibling, sibling_names in stems.items():
            if sibling.parent != folder.parent or is_mask_folder(sibling):
                continue
            if _split_of(sibling.name) != _split_of(folder.name):
                continue
            for stem, path in names.items():
                image = sibling_names.get(stem) or sibling_names.get(f"{stem}_0000")
                if image is not None:
                    layout.linked_masks[path] = image
    return layout
