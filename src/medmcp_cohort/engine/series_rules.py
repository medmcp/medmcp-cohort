"""Rule-based labels for one imaging series: sequence and contrast.

Pure string/number rules with no imaging dependency, so they are cheap to import
and easy to test. Every label comes with an *evidence* string naming what matched;
nothing is guessed silently and ``unknown`` is a normal outcome.

Sequence labels are layered:

1. an explicit BIDS suffix (``T1w``, ``FLAIR``, ``dwi`` ...),
2. name rules over the series description, protocol name, sequence name or file
   name (vendor and German terms included),
3. acquisition parameters alone (TR/TE/TI), which only ever give a low-confidence
   label.

When a name-derived label disagrees with the acquisition parameters, or a BIDS
suffix disagrees with the description, the label is kept but its confidence drops
to ``low`` and the evidence says why.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

Confidence = Literal["high", "medium", "low"]
Contrast = Literal["yes", "no", "unknown"]

#: Closed vocabulary of the ``sequence`` column.
SEQUENCE_LABELS: Final[tuple[str, ...]] = (
    "T1",
    "T2",
    "FLAIR",
    "PD",
    "STIR",
    "DWI",
    "ADC",
    "SWI",
    "T2star",
    "DIXON",
    "perfusion",
    "bold",
    "fieldmap",
    "angio",
    "T1map",
    "MP2RAGE_INV1",
    "MP2RAGE_INV2",
    "localizer",
    "calibration",
    "segmentation",
    "CT",
    "XR",
    "PET",
    "other",
    "unknown",
)

#: Sequence labels that only exist for MR, used to infer a missing modality.
MR_LABELS: Final[frozenset[str]] = frozenset(
    {
        "T1",
        "T2",
        "FLAIR",
        "PD",
        "STIR",
        "DWI",
        "ADC",
        "SWI",
        "T2star",
        "DIXON",
        "perfusion",
        "bold",
        "fieldmap",
        "angio",
        "T1map",
        "MP2RAGE_INV1",
        "MP2RAGE_INV2",
    }
)

# Labels whose weighting can be cross-checked against TR/TE/TI.
_WEIGHTED = frozenset({"T1", "T2", "FLAIR", "PD", "STIR"})

_BIDS_SUFFIX: Final[dict[str, str]] = {
    "t1w": "T1",
    "t2w": "T2",
    "flair": "FLAIR",
    "pdw": "PD",
    "pd": "PD",
    "t2starw": "T2star",
    "t2star": "T2star",
    "swi": "SWI",
    "dwi": "DWI",
    "adc": "ADC",
    "bold": "bold",
    "sbref": "bold",
    "asl": "perfusion",
    "m0scan": "perfusion",
    "angio": "angio",
    "fieldmap": "fieldmap",
    "phasediff": "fieldmap",
    "phase1": "fieldmap",
    "phase2": "fieldmap",
    "magnitude": "fieldmap",
    "magnitude1": "fieldmap",
    "magnitude2": "fieldmap",
    "epi": "fieldmap",
    # MP2RAGE: the uniform image (UNIT1) is the T1-weighted image; the inversion
    # images (``inv-1``/``inv-2`` with suffix ``MP2RAGE``) and the T1 map are not.
    "unit1": "T1",
    "t1map": "T1map",
    "inplanet1": "T1",
    "inplanet2": "T2",
    "pet": "PET",
    "ct": "CT",
    "dseg": "segmentation",
    "probseg": "segmentation",
    "mask": "segmentation",
}

#: BIDS quantitative-map suffixes other than ``T1map``: computed maps, not a
#: weighted image (``T2map`` would otherwise read as a T2 by its name).
_BIDS_MAPS: Final = frozenset(
    {
        "r1map",
        "t2map",
        "r2map",
        "t2starmap",
        "r2starmap",
        "pdmap",
        "m0map",
        "s0map",
        "mtrmap",
        "mtsat",
        "mwfmap",
        "mtvmap",
        "chimap",
        "tb1map",
        "rb1map",
        "pdt2",
    }
)

_NON_MR_MODALITY: Final[dict[str, str]] = {
    "CT": "CT",
    "CR": "XR",
    "DX": "XR",
    "RF": "XR",
    "XA": "XR",
    "MG": "XR",
    "PT": "PET",
    "SEG": "segmentation",
    "RTSTRUCT": "segmentation",
}


def _tok(pattern: str) -> re.Pattern[str]:
    """Compile *pattern* so it only matches as a whole token (not inside a word)."""
    return re.compile(rf"(?<![a-z0-9])(?:{pattern})(?![a-z])")


_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
# "STIRtoPET", "T1toPET": a glued lower-case "to" between two upper-case words.
_GLUED_TO = re.compile(r"(?<=[A-Z0-9])to(?=[A-Z])")
_SEPARATORS = re.compile(r"[^a-z0-9+*]+")
# "AXT1", "AXIALT2 FSE", "*AXT2SP", "SAGSTIR": a plane word glued to a weighting.
_GLUED_PLANE = re.compile(
    r"(?<![a-z])(ax|axi|axial|cor|coronal|sag|sagittal|tra|trans)(?=(?:t1|t2|pd|stir|flair|ir)"
    r"(?![0-9]))"
)


# "3DT1", "2DFLAIR" (WMH 2017): a dimension glued to a weighting.
_GLUED_DIMENSION = re.compile(r"(?<![a-z0-9])([23]d)(?=(?:t1|t2|pd|flair|stir)(?![0-9]))")


def normalise(text: str) -> str:
    """Lower-case *text* and turn separators into single spaces.

    ``AddPost`` and ``sT1W`` are split at the lower-to-upper boundary first, so
    vendor prefixes (Philips ``s``/``e``/``d``) and glued words become tokens;
    so are ``STIRtoPET`` (``stir to pet``) and a plane glued to a weighting
    (``AXT1`` becomes ``ax t1``), as is a dimension glued to a weighting
    (``3DT1`` becomes ``3d t1``). ``+`` and ``*`` are kept because ``+C`` and
    ``T2*`` carry meaning.
    """
    text = _CAMEL.sub(" ", _GLUED_TO.sub(" to ", text)).lower()
    text = _GLUED_PLANE.sub(r"\1 ", _SEPARATORS.sub(" ", text))
    return _GLUED_DIMENSION.sub(r"\1 ", text).strip()


@dataclass(frozen=True)
class _Rule:
    label: str
    pattern: re.Pattern[str]
    confidence: Confidence
    note: str = ""


# Order matters: the first matching rule names the series. More specific
# contrasts come before the weighting they are built on (FLAIR and STIR before
# T2, T2* before T2, localizers before everything).
_NAME_RULES: Final[tuple[_Rule, ...]] = (
    _Rule(
        "localizer",
        _tok(
            r"localizer|localiser|locali[sz]ers|scout|topogram|topo|surview|survey|scano|"
            r"scanogram|loc|3 ?pl(?:ane)? ?loc|tri ?plan(?:e|ar)|counting"
        ),
        "high",
    ),
    _Rule(
        "calibration",
        _tok(r"calibration|calib|ref ?scan|sense ?ref|swip ref|coil ?survey|asset cal|prescan"),
        "medium",
    ),
    _Rule("ADC", _tok(r"d?adc|e?adc|apparent diffusion"), "high"),
    _Rule(
        "DWI",
        _tok(
            r"[de]?dwi|diff|diffusion|dti|dki|hardi|trace|tracew|mddw|ep2d diff|resolve|"
            r"b ?\d{3,4}|\d{2,3} ?dir(?:ections?)?"
        ),
        "high",
    ),
    _Rule(
        "perfusion",
        _tok(r"perf|perfusion|dsc|dce|asl|pcasl|pasl|cbf|cbv|mtt|ttp"),
        "high",
    ),
    _Rule("bold", _tok(r"bold|f ?mri|rs ?f ?mri|resting state|rest\d*"), "medium"),
    _Rule("fieldmap", _tok(r"field ?map|fmap|b0 ?map|gre field ?mapping"), "high"),
    _Rule("angio", _tok(r"tof|mra|mrv|angio|angiography|venography"), "high"),
    # Siemens TWIST and the dynamic 3D FLASH sequence (SequenceName "fldyn3d1"): a
    # dynamic contrast-enhanced (DCE) series, one series per time phase. After
    # angio, because TWIST is also used for time-resolved angiography.
    _Rule(
        "perfusion",
        _tok(r"twist|fldyn ?3d\d*|dyn|dynamic"),
        "medium",
        "dynamic contrast-enhanced (DCE) series",
    ),
    _Rule("SWI", _tok(r"swi|swan|susceptibility|venobold"), "high"),
    _Rule(
        "T2star",
        re.compile(
            r"(?<![a-z0-9])t2 ?(?:\*|star)|(?<![a-z0-9])(?:t2s|hemo|medic|merge|m ?ffe)(?![a-z])"
        ),
        "high",
    ),
    _Rule("FLAIR", _tok(r"flair|dark ?fluid|da ?fl"), "high"),
    # Philips "T2ST" is a T2-weighted STIR (ImageType M_IR, ScanningSequence IR).
    _Rule("STIR", _tok(r"stir|t2 ?st"), "high"),
    _Rule("PD", _tok(r"pd|pdw|proton ?density"), "high"),
    # "CT1" (LUMIERE, BraTS-style names) is a contrast-enhanced T1, not a CT.
    _Rule("T1", _tok(r"ct1"), "high", "contrast-enhanced T1"),
    _Rule("T1", re.compile(r"(?<![a-z0-9])t1(?![0-9])"), "high"),
    _Rule("T2", re.compile(r"(?<![a-z0-9])t2(?![0-9])"), "high"),
    _Rule(
        "DIXON",
        _tok(r"m ?dixon|dixon|mdix|ideal|water|fat ?only|in ?phase|opp(?:osed)? ?phase"),
        "medium",
    ),
    _Rule(
        "T1",
        _tok(r"mp ?rage|mp2rage|bravo|fspgr|spgr|vibe|lava|thrive|tfl|flash|fl3d|stealth"),
        "medium",
        "vendor term",
    ),
    _Rule(
        "T2",
        _tok(r"fiesta|ciss|ci3d|drive|haste|fr ?fse|basg|cosmic|space|spc|cube|vista"),
        "medium",
        "vendor term",
    ),
    _Rule("CT", re.compile(r"(?<![a-z0-9])(?:ct|cta)(?![a-z0-9])"), "medium"),
    _Rule("PET", _tok(r"pet|fdg"), "medium"),
)
#: Name labels that name another modality; an MR series ("Aligned_T1toPET") never gets them.
_MODALITY_NAMES: Final = frozenset({"CT", "PET", "XR"})
# A bare "IR" (inversion recovery) with no other weighting word: STIR or FLAIR by TI.
_BARE_IR = _tok(r"ir")

# Only read from file names: in a DICOM description "seg" is usually a
# readout-segmented sequence, not a segmentation.
_SEGMENTATION = _tok(
    r"seg|segmentation|dseg|probseg|lesionseg|mask|masks|consensus|ground ?truth|gt|"
    r"labels?|labelmap|roi|annotation|wmh|lesions?"
)
_TIRM = _tok(r"tirm")
_T1_TOKEN = re.compile(r"(?<![a-z0-9])t1(?![0-9])")
_T2_TOKEN = re.compile(r"(?<![a-z0-9])t2(?![0-9])")
_DIXON_TOKEN = _tok(r"m ?dixon|dixon|mdix|water")


@dataclass(frozen=True)
class AcquisitionParams:
    """Acquisition parameters used to cross-check a name-derived label.

    Attributes:
        tr_ms: Repetition time in milliseconds, if known.
        te_ms: Echo time in milliseconds, if known.
        ti_ms: Inversion time in milliseconds, if known (0 is treated as absent).
        scanning_sequence: DICOM ScanningSequence (``SE``, ``GR``, ``IR``, ``EP``).
        image_type: DICOM ImageType values, upper-case.
        kernel: CT ConvolutionKernel, reported in the evidence only.
        n_volumes: Repeated volumes of the series (a time series has 2+), if known.
        b_value: Largest DiffusionBValue in the series, if recorded.
    """

    tr_ms: float | None = None
    te_ms: float | None = None
    ti_ms: float | None = None
    scanning_sequence: str = ""
    image_type: tuple[str, ...] = ()
    kernel: str = ""
    n_volumes: int | None = None
    b_value: float | None = None


@dataclass(frozen=True)
class SequenceLabel:
    """A sequence label with the reason it was given.

    Attributes:
        label: One of :data:`SEQUENCE_LABELS`.
        evidence: What matched, in words a reader can check against the header.
        confidence: ``high`` (explicit name or suffix), ``medium`` (vendor term),
            ``low`` (parameters only, a conflict, or nothing matched).
    """

    label: str
    evidence: str
    confidence: Confidence


def _fmt(value: float | None) -> str:
    return "?" if value is None else f"{value:g}"


def _spin_echo_regime(params: AcquisitionParams) -> bool:
    """True when TR/TE can be read as spin-echo weighting.

    Gradient-echo and steady-state sequences (TR of a few ms, or ScanningSequence
    ``GR`` without ``SE``/``IR``) get their contrast from the flip angle, and EPI
    is diffusion, perfusion or fMRI, so neither is classified from TR/TE here.
    """
    if params.tr_ms is None or params.te_ms is None:
        return False
    scanning = params.scanning_sequence.upper()
    if "EP" in scanning:
        return False
    if "GR" in scanning and "SE" not in scanning and "IR" not in scanning:
        return False
    return params.tr_ms >= 100


def parameter_class(params: AcquisitionParams) -> tuple[str, str] | None:
    """Name the weighting TR/TE/TI point to, or None when they do not decide it.

    Only clear regions are named; the wide grey zone between them stays None.

    Args:
        params: The acquisition parameters of the series.

    Returns:
        ``(label, reason)`` or None.
    """
    if not _spin_echo_regime(params):
        return None
    tr, te, ti = params.tr_ms, params.te_ms, params.ti_ms or None
    assert tr is not None and te is not None
    values = f"TR={_fmt(tr)} TE={_fmt(te)}" + (f" TI={_fmt(ti)}" if ti else "")
    if ti is not None and ti >= 1500 and te >= 60:
        return "FLAIR", f"{values} (long TI, long TE)"
    if ti is not None and 80 <= ti <= 300 and tr >= 1500:
        return "STIR", f"{values} (short TI)"
    if te >= 70 and tr >= 1500:
        return "T2", f"{values} (long TR, long TE)"
    if te <= 30 and 250 <= tr <= 1200:
        return "T1", f"{values} (short TR, short TE)"
    if te <= 50 and tr >= 1500 and ti is None:
        return "PD", f"{values} (long TR, short TE)"
    return None


#: Gradient-echo EPI time series (fMRI) have an echo time below this (ms) ...
_BOLD_MAX_TE_MS: Final = 50.0
#: ... and a repetition time of at least this (ms).
_BOLD_MIN_TR_MS: Final = 500.0


def header_class(params: AcquisitionParams) -> tuple[str, str] | None:
    """Name a sequence from header facts that decide it without any name.

    * A DiffusionBValue above 0 is diffusion-weighted.
    * ImageType ``FIELDMAP`` / ``FIELDMAPHZ`` (Philips B0 maps) is a field map.
    * An EPI series (ScanningSequence ``EP`` or ImageType ``EPI``) without
      diffusion, repeated over 2+ volumes, with TE < 50 ms and TR >= 500 ms is
      a BOLD time series: spin-echo and diffusion EPI have longer echo times,
      and a single-volume EPI (a distortion reference) is left alone.

    Args:
        params: The acquisition parameters of the series.

    Returns:
        ``(label, reason)`` or None when the header does not decide it.
    """
    image_type = {value.upper() for value in params.image_type}
    if params.b_value is not None and params.b_value > 0:
        return "DWI", f"DiffusionBValue {_fmt(params.b_value)}"
    if image_type & {"FIELDMAP", "FIELDMAPHZ"}:
        return "fieldmap", "ImageType FIELDMAP"
    epi = "EP" in params.scanning_sequence.upper().split("\\") or "EPI" in image_type
    if (
        epi
        and "DIFFUSION" not in image_type
        and params.n_volumes is not None
        and params.n_volumes >= 2
        and params.te_ms is not None
        and params.te_ms < _BOLD_MAX_TE_MS
        and params.tr_ms is not None
        and params.tr_ms >= _BOLD_MIN_TR_MS
    ):
        return "bold", (
            f"EPI time series: {params.n_volumes} volumes, TE={_fmt(params.te_ms)} "
            f"TR={_fmt(params.tr_ms)}, no diffusion"
        )
    return None


def parameter_conflict(label: str, params: AcquisitionParams) -> str | None:
    """Explain why TR/TE/TI contradict *label*, or None when they do not."""
    if label not in _WEIGHTED or not _spin_echo_regime(params):
        return None
    tr, te, ti = params.tr_ms, params.te_ms, params.ti_ms or None
    assert tr is not None and te is not None
    if label == "T1" and te >= 70 and tr >= 1500:
        return f"TR={_fmt(tr)} TE={_fmt(te)} suggest T2 weighting"
    if label == "T2" and te <= 30:
        return f"TE={_fmt(te)} is short for T2 weighting"
    if label == "PD" and te >= 70:
        return f"TE={_fmt(te)} is long for PD weighting"
    if label == "FLAIR" and ti is not None and ti < 1200:
        return f"TI={_fmt(ti)} is short for a fluid-suppressed FLAIR"
    if label == "STIR" and ti is not None and ti > 400:
        return f"TI={_fmt(ti)} is long for STIR"
    return None


def _bare_ir_label(text: str, params: AcquisitionParams) -> SequenceLabel | None:
    """Label a name whose only weighting word is ``IR`` (``AX IR``), by TI.

    Long TI is a FLAIR, short TI a STIR and a medium TI an IR-prepared T1. Without
    a TI, an inversion-recovery series that names no weighting is read as STIR at
    low confidence: a FLAIR or an IR-prepared T1 is nearly always named as such.
    """
    match = _BARE_IR.search(text)
    if match is None:
        return None
    ti = params.ti_ms or None
    if ti is not None and ti >= 1500:
        return SequenceLabel("FLAIR", f"'ir' with TI={_fmt(ti)}", "medium")
    if ti is not None and 80 <= ti <= 300:
        return SequenceLabel("STIR", f"'ir' with TI={_fmt(ti)}", "medium")
    if ti is not None and 600 <= ti <= 1300:
        return SequenceLabel("T1", f"'ir' with TI={_fmt(ti)} (IR-prepared T1)", "medium")
    if ti is not None:
        return SequenceLabel("unknown", f"'ir' with TI={_fmt(ti)}: no weighting fits", "low")
    return SequenceLabel(
        "STIR",
        "'ir' (inversion recovery) naming no other weighting and no TI: read as STIR; "
        "a FLAIR or IR-prepared T1 is usually named as such",
        "low",
    )


_MP2RAGE = _tok(r"mp ?2 ?rage|mp2rage\w*")
_MP2RAGE_INV = re.compile(r"(?<![a-z0-9])inv ?([12])(?![0-9])")
_MP2RAGE_UNI = _tok(r"uni(?: ?images?| ?den)?|unit1")
_MP2RAGE_T1_IMAGES = _tok(r"t1 ?images?")
_T1_MAP = _tok(r"t1 ?maps?|t1 ?mapping")


def _mp2rage_label(text: str) -> SequenceLabel | None:
    """Label the images of an MP2RAGE series from their name, or None.

    An MP2RAGE acquisition gives two inversion images (``INV1``, ``INV2``), the
    uniform image (``UNI``, the T1-weighted image) and a quantitative T1 map
    (``T1_Images`` / ``T1map``). Only the uniform image counts as a T1. A T1 map
    is a map whatever sequence made it.
    """
    t1_map = _T1_MAP.search(text)
    if t1_map is not None:
        return SequenceLabel("T1map", f"'{t1_map.group(0)}' (quantitative T1 map)", "high")
    if _MP2RAGE.search(text) is None:
        return None
    inversion = _MP2RAGE_INV.search(text)
    if inversion is not None:
        return SequenceLabel(
            f"MP2RAGE_INV{inversion.group(1)}",
            f"'{inversion.group(0)}' in an MP2RAGE name (inversion image, not the T1-weighted "
            "image)",
            "high",
        )
    if (uniform := _MP2RAGE_UNI.search(text)) is not None:
        return SequenceLabel(
            "T1", f"'{uniform.group(0)}' in an MP2RAGE name (uniform T1-weighted image)", "high"
        )
    if (images := _MP2RAGE_T1_IMAGES.search(text)) is not None:
        return SequenceLabel(
            "T1map", f"'{images.group(0)}' in an MP2RAGE name (quantitative T1 map)", "high"
        )
    return None


#: Names of gradient-echo sequences (vendor terms included).
_GRADIENT_NAME = _tok(
    r"gre|fgre|grass|spgr|ffe|t[12] ?ffe|fl ?[23]d\w*|flash|gradient ?echo|medic|merge|hemo"
)
#: Names of spin-echo sequences; such a name overrules a stray ``GR`` header value.
_SPIN_ECHO_NAME = _tok(r"tse|fse|frfse|se|haste|ssfse|space|spc|cube|vista|blade|propeller")
#: A gradient echo with an echo time at least this long (ms) is T2*-weighted.
_T2STAR_MIN_TE_MS: Final = 10.0


def gradient_echo_evidence(texts: list[tuple[str, str]], params: AcquisitionParams) -> str:
    """Why a series is a gradient echo (ScanningSequence ``GR``, a GRE name), or ''.

    A spin-echo word in a name (``TSE``, ``FSE``) wins over a header ``GR``: some
    vendors write ``GR`` on derived displays of a spin-echo series.
    """
    names = " ".join(normalise(raw) for _, raw in texts)
    if _SPIN_ECHO_NAME.search(names) is not None:
        return ""
    scanning = {part.strip() for part in params.scanning_sequence.upper().split("\\")}
    if "GR" in scanning and not scanning & {"SE", "IR", "EP"}:
        return f"ScanningSequence {params.scanning_sequence}"
    match = _GRADIENT_NAME.search(names)
    if match is not None:
        return f"'{match.group(0)}' in the name"
    return ""


def _t2_gradient_echo(
    named: SequenceLabel, evidence: str, texts: list[tuple[str, str]], params: AcquisitionParams
) -> SequenceLabel | None:
    """Relabel a series named T2 that is a gradient echo, or None when it is not one.

    A T2 weighting needs a spin echo. A gradient echo named ``T2`` (``BILAT T2
    GRE``) is T2*-weighted when its echo time is long enough, and of uncertain
    weighting when it is short (TE 2.3 ms with TR 6.8 ms is no T2 at all).
    """
    if named.label != "T2":
        return None
    gradient = gradient_echo_evidence(texts, params)
    if not gradient:
        return None
    te = params.te_ms
    times = f"TE={_fmt(te)} TR={_fmt(params.tr_ms)}"
    if te is not None and te >= _T2STAR_MIN_TE_MS:
        return SequenceLabel(
            "T2star",
            f"{evidence}, but a gradient echo ({gradient}, {times}): T2*-weighted, not a "
            "spin-echo T2",
            "medium",
        )
    return SequenceLabel(
        "T2",
        f"{evidence}, but a gradient echo ({gradient}, {times}): not T2-weighted as named; "
        "the weighting is uncertain",
        "low",
    )


def _name_label(
    text: str, params: AcquisitionParams, *, is_filename: bool, modality: str = ""
) -> SequenceLabel | None:
    """Apply the name rules to one normalised text."""
    if is_filename and " to " in f" {text} ":
        # "FLAIR_to_T1_warped": a registered copy is named after its source first,
        # the target after "to"; the target's weighting is not the image's.
        head = f" {text} ".split(" to ")[0].strip()
        if head:
            text = head
    if is_filename:
        mask = _SEGMENTATION.search(text)
        if mask is not None:
            return SequenceLabel("segmentation", f"'{mask.group(0)}'", "high")
    if _TIRM.search(text) and not re.search(r"dark ?fluid|flair|stir", text):
        # "tirm" is an inversion-recovery readout: FLAIR with a long TI, STIR with
        # a short one. Without TI the name alone does not decide it.
        ti = params.ti_ms or None
        if ti is not None and ti >= 1500:
            return SequenceLabel("FLAIR", f"'tirm' with TI={_fmt(ti)}", "high")
        if ti is not None and ti <= 300:
            return SequenceLabel("STIR", f"'tirm' with TI={_fmt(ti)}", "high")
        return SequenceLabel(
            "unknown", "'tirm' without a usable TI: FLAIR or STIR, cannot tell", "low"
        )
    mp2rage = _mp2rage_label(text)
    if mp2rage is not None:
        return mp2rage
    for rule in _NAME_RULES:
        if modality == "MR" and rule.label in _MODALITY_NAMES:
            continue
        match = rule.pattern.search(text)
        if match is None:
            continue
        label, confidence = rule.label, rule.confidence
        note = f" ({rule.note})" if rule.note else ""
        evidence = f"'{match.group(0).strip()}'{note}"
        if label == "FLAIR" and _T1_TOKEN.search(text) and not _T2_TOKEN.search(text):
            return SequenceLabel(
                "T1", f"{evidence} with 't1': T1-weighted FLAIR, not a T2 FLAIR", "medium"
            )
        if label in {"T1", "T2"}:
            dixon = _DIXON_TOKEN.search(text)
            if dixon is not None:
                evidence += f", Dixon image ('{dixon.group(0)}')"
        return SequenceLabel(label, evidence, confidence)
    return _bare_ir_label(text, params)


def classify_sequence(
    texts: list[tuple[str, str]],
    *,
    modality: str = "",
    bids_suffix: str = "",
    params: AcquisitionParams | None = None,
    bids_entities: Mapping[str, str] | None = None,
) -> SequenceLabel:
    """Label one series with a sequence, the evidence for it and a confidence.

    Args:
        texts: ``(source, text)`` pairs in order of trust, e.g.
            ``[("description", "t2_tirm_tra_dark-fluid"), ("filename", "...")]``.
            The first text that yields a label wins.
        modality: DICOM modality (``MR``, ``CT``, ``CR`` ...) or empty when unknown.
        bids_suffix: BIDS suffix of the file (``T1w``, ``FLAIR`` ...) or empty.
        params: Acquisition parameters for the cross-check.
        bids_entities: The BIDS entities of the file (``{"inv": "1"}`` ...), which
            tell the MP2RAGE inversion images apart.

    Returns:
        The label; ``unknown`` with low confidence when nothing matched.
    """
    params = params or AcquisitionParams()
    modality = modality.upper()
    named: SequenceLabel | None = None
    named_source = ""
    for source, raw in texts:
        text = normalise(raw)
        if not text:
            continue
        found = _name_label(text, params, is_filename=source == "filename", modality=modality)
        if found is not None:
            named, named_source = found, f"{source} '{raw.strip()}'"
            break

    image_type = {value.upper() for value in params.image_type}
    if "LOCALIZER" in image_type:
        return SequenceLabel("localizer", "ImageType contains LOCALIZER", "high")
    if image_type & {"T1 MAP", "T1MAP", "T1_MAP"} and modality in {"", "MR"}:
        return SequenceLabel("T1map", "ImageType names a T1 map (quantitative map)", "high")

    if modality in _NON_MR_MODALITY:
        label = _NON_MR_MODALITY[modality]
        evidence = f"modality {modality}"
        # Only a CT description names a scout; "Bone Survey" on a radiograph does not.
        scout = modality == "CT" and named_source.startswith("description")
        if scout and named is not None and named.label == "localizer":
            return SequenceLabel(
                "localizer", f"{evidence}; {named.evidence} in {named_source}", "high"
            )
        if params.kernel:
            evidence += f", kernel {params.kernel}"
        return SequenceLabel(label, evidence, "high")
    if modality and modality != "MR":
        return SequenceLabel("other", f"modality {modality} has no sequence rules", "high")

    suffix = bids_suffix.lower()
    entities = bids_entities or {}
    if suffix == "mp2rage":
        inversion = str(entities.get("inv", "")).lstrip("0")
        if inversion in {"1", "2"}:
            return SequenceLabel(
                f"MP2RAGE_INV{inversion}",
                f"BIDS suffix 'MP2RAGE' with inv-{entities.get('inv')} (inversion image, not "
                "the T1-weighted image)",
                "high",
            )
        return SequenceLabel("other", "BIDS suffix 'MP2RAGE' without a usable inv- entity", "low")
    if suffix in _BIDS_MAPS:
        return SequenceLabel(
            "other", f"BIDS suffix '{bids_suffix}' (quantitative map, not a weighted image)", "high"
        )
    suffix_label = _BIDS_SUFFIX.get(suffix)
    if suffix_label is not None:
        evidence = f"BIDS suffix '{bids_suffix}'"
        confidence: Confidence = "high"
        disagrees = (
            named is not None
            and named.label not in {suffix_label, "unknown"}
            and named_source.startswith(("description", "protocol"))
        )
        if disagrees and named is not None:
            evidence += f", but {named_source} suggests {named.label} ({named.evidence})"
            confidence = "low"
        conflict = parameter_conflict(suffix_label, params)
        if conflict is not None:
            evidence += f", but {conflict}"
            confidence = "low"
        return SequenceLabel(suffix_label, evidence, confidence)

    if named is None and bids_suffix.lower() == "flash":
        # Deprecated in BIDS 1.5: the weighting depends on the flip angle.
        return SequenceLabel(
            "T1",
            "deprecated BIDS suffix 'FLASH' (spoiled gradient echo, usually T1-weighted)",
            "low",
        )
    if named is None:
        if image_type & {"ADC", "EADC", "ADC_UNSPECIFIED", "EADC_UNSPECIFIED"}:
            return SequenceLabel("ADC", "ImageType contains ADC", "medium")
        if "DIFFUSION" in image_type:
            return SequenceLabel("DWI", "ImageType contains DIFFUSION", "medium")
        if "PERFUSION" in image_type:
            return SequenceLabel("perfusion", "ImageType contains PERFUSION", "medium")
        header = header_class(params)
        if header is not None:
            return SequenceLabel(header[0], f"header only: {header[1]}; no name matched", "low")
        guess = parameter_class(params)
        if guess is not None:
            return SequenceLabel(guess[0], f"parameters only: {guess[1]}; no name matched", "low")
        described = "; ".join(f"{source} '{raw.strip()}'" for source, raw in texts if raw.strip())
        return SequenceLabel("unknown", f"no rule matched {described or 'an empty name'}", "low")

    if named.label == "DWI" and image_type & {
        "ADC",
        "EADC",
        "ADC_UNSPECIFIED",
        "EADC_UNSPECIFIED",
    }:
        return SequenceLabel(
            "ADC", f"ImageType contains ADC; {named.evidence} in {named_source}", "high"
        )

    evidence = f"{named.evidence} in {named_source}"
    confidence = named.confidence
    gradient = _t2_gradient_echo(named, evidence, texts, params)
    if gradient is not None:
        return gradient
    conflict = parameter_conflict(named.label, params)
    if conflict is not None:
        return SequenceLabel(named.label, f"{evidence}, but {conflict}", "low")
    agreeing = parameter_class(params)
    if agreeing is not None and agreeing[0] == named.label:
        evidence += f"; {agreeing[1]}"
        if confidence == "medium":
            confidence = "high"
    return SequenceLabel(named.label, evidence, confidence)


# --------------------------------------------------------------------------- #
# Contrast agent
# --------------------------------------------------------------------------- #

_NEGATED = re.compile(
    r"(?<![a-z])(?:ohne|without|w o|wo|no|non)\s*(?:km|contrast|kontrastmittel|gad\w*|gd)(?![a-z])"
)
_NO_AGENT_VALUES = frozenset({"", "none", "no", "n", "na", "n a", "0", "nil", "null", "off"})
_YES_RULES: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"\+ ?c(?![a-z])|(?<![a-z0-9])c ?\+"), "+C"),
    (re.compile(r"(?<![a-z])post(?! ?(?:op|proc|surg|erior))(?![a-z])"), "post"),
    (re.compile(r"(?<![a-z])post ?(?:contrast|gad\w*|gd|km)"), "post contrast"),
    (
        re.compile(
            r"(?<![a-z])(?:gad|gd|gado\w*|dotarem|gadovist|magnevist|prohance|multihance|"
            r"omniscan|clariscan)(?![a-z])"
        ),
        "gadolinium agent",
    ),
    (re.compile(r"(?<![a-z])(?:km|kontrastmittel)(?![a-z])"), "KM"),
    (re.compile(r"(?<![a-z])ce(?![a-z])"), "CE"),
    (re.compile(r"(?<![a-z0-9])t1w?(?:c|ce|gd|km|ks)(?![a-z])"), "T1 contrast suffix"),
    (re.compile(r"(?<![a-z0-9])ct1(?![a-z0-9])"), "CT1 (contrast-enhanced T1)"),
    (
        re.compile(r"(?<![a-z])(?:with|w|mit|nach) (?:contrast|km|gad\w*|gd)(?![a-z])"),
        "with contrast",
    ),
    (re.compile(r"(?<![a-z])contrast ?enhanced(?![a-z])"), "contrast enhanced"),
)
_NO_RULES: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (
        re.compile(
            r"(?<![a-z])pre(?: ?contrast| ?gad\w*| ?km)?(?! ?(?:proc|op|surg|scan))(?![a-z])"
        ),
        "pre",
    ),
    (re.compile(r"(?<![a-z])nativ(?:e)?(?![a-z])"), "nativ"),
    (re.compile(r"(?<![a-z])(?:unenhanced|non ?enhanced|plain)(?![a-z])"), "unenhanced"),
)
_KEYWORD_MODALITIES = frozenset({"", "MR", "CT"})


def classify_contrast(
    texts: list[tuple[str, str]],
    *,
    modality: str = "",
    sequence: str = "",
    ce_entity: str = "",
    agent: str | None = None,
) -> tuple[Contrast, str]:
    """Decide whether a contrast agent was given: yes, no or unknown.

    A missing ``ContrastBolusAgent`` never means "no": many scanners leave the tag
    empty on enhanced series, so absence of evidence stays ``unknown``.

    Args:
        texts: ``(source, text)`` pairs to search for keywords.
        modality: DICOM modality; keywords are only read for MR and CT.
        sequence: The series' sequence label; perfusion and localizer names are
            not read for keywords ("pre" in a perfusion name is a preload bolus).
        ce_entity: Value of the BIDS ``ce-`` entity, if present.
        agent: The ContrastBolusAgent value, or None when the tag is absent.

    Returns:
        ``(contrast, evidence)``.
    """
    if ce_entity:
        return "yes", f"BIDS entity ce-{ce_entity}"
    if agent is not None:
        cleaned = normalise(agent)
        if cleaned not in _NO_AGENT_VALUES:
            return "yes", f"ContrastBolusAgent '{agent.strip()}'"
    if modality.upper() not in _KEYWORD_MODALITIES or sequence in {
        "perfusion",
        "localizer",
        "calibration",
        "segmentation",
    }:
        return "unknown", "no contrast tag; name not read for this series type"
    for source, raw in texts:
        text = normalise(raw)
        if not text:
            continue
        where = f"{source} '{raw.strip()}'"
        negated = _NEGATED.search(text)
        if negated is not None:
            return "no", f"'{negated.group(0)}' in {where} (medium confidence)"
        yes = next((name for pattern, name in _YES_RULES if pattern.search(text)), None)
        no = next((name for pattern, name in _NO_RULES if pattern.search(text)), None)
        if yes is not None and no is not None:
            return "unknown", f"both '{yes}' and '{no}' in {where}"
        if yes is not None:
            return "yes", f"keyword '{yes}' in {where} (medium confidence)"
        if no is not None:
            return "no", f"keyword '{no}' in {where} (medium confidence)"
    if agent is not None and normalise(agent) in _NO_AGENT_VALUES - {""}:
        return "no", f"ContrastBolusAgent '{agent.strip()}' (medium confidence)"
    return "unknown", "no contrast tag, entity or keyword; a missing tag does not mean no contrast"
