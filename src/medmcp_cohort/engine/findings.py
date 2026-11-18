"""Short findings a tool result leads with, for the assistant to pass on.

In the held-out rehearsal the facts were in the tool outputs but buried: the
duplicate ACRIN study in a ``same_day_studies`` note, b0 and b1400 in one QIN
series only as ``b_values`` ``0;1400``, the CPTAC lung bases as a
``z_coverage_share`` of 0.24 and the MSC coronal-named sagittal venogram in a
``problems`` cell. None reached the user. :func:`series_findings` turns them
into at most :data:`MAX_LINES` plain one-line sentences, most important first,
which every tool returns first as ``tell_the_user``.
"""

from __future__ import annotations

import re
from typing import Final

import pandas as pd

from medmcp_cohort.engine.dataset_index import STUDY_COPY, STUDY_SEPARATE, col, rows

#: Lines in ``tell_the_user``.
MAX_LINES: Final = 5
#: Characters per line.
MAX_CHARS: Final = 120
#: A series covering less than this share of its exam's head-foot range is partial.
PARTIAL_SHARE: Final = 0.5
#: Fewer slices are a monitoring or check scan, not a partial scan of the region.
MIN_SLICES: Final = 10

_PLANE_CONFLICT = re.compile(
    r"plane conflict: the file name says (\w+) \(acq-[^)]*\), the image geometry is (\w+)"
)
_BUT = re.compile(r",? but ([^(:;]+)")


def _numbers(frame: pd.DataFrame, name: str) -> pd.Series:
    return pd.Series(pd.to_numeric(col(frame, name), errors="coerce"), index=frame.index)


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MAX_CHARS else text[: MAX_CHARS - 1].rstrip() + "…"


def _name(row: pd.Series) -> str:
    """``C3N-00957 #3 'LUNG 3.0 B70f'``, or the file name without a description."""
    number = str(row.get("series_number", "") or "").removesuffix(".0")
    described = str(row.get("series_description", "") or "").strip()
    if not described:
        described = str(row.get("path", "")).rsplit("/", 1)[-1]
        return f"{row['subject_id']} {described}"
    return f"{row['subject_id']} " + (f"#{number} " if number else "") + f"'{described}'"


def _examples(names: list[str], n: int = 2) -> str:
    shown = ", ".join(names[:n])
    return shown + (f" +{len(names) - n} more" if len(names) > n else "")


def _copies(frame: pd.DataFrame) -> list[str]:
    studies = rows(frame, col(frame, "study_uid").astype(str) != "").drop_duplicates(
        ["subject_id", "study_uid"]
    )
    relation = col(studies, "study_relation").astype(str)
    lines: list[str] = []
    copies = list(dict.fromkeys(rows(studies, relation == STUDY_COPY)["subject_id"].astype(str)))
    if copies:
        lines.append(
            f"{_examples(copies)}: a study is stored twice (same series); counted as one exam, "
            "not as a follow-up."
        )
    separate = list(
        dict.fromkeys(rows(studies, relation == STUDY_SEPARATE)["subject_id"].astype(str))
    )
    if separate:
        lines.append(
            f"{_examples(separate)}: two separate exams on one day; each is its own session."
        )
    return lines


def _plane_conflicts(frame: pd.DataFrame) -> list[str]:
    found: dict[tuple[str, str, str, str], int] = {}
    images = rows(
        frame,
        (col(frame, "object_kind").astype(str) == "image")
        & ~col(frame, "path").astype(str).str.contains(r"mask[^/]*$", case=False, regex=True),
    )
    for _, row in images.iterrows():
        match = _PLANE_CONFLICT.search(str(row.get("problems", "")))
        if match is not None:
            key = (str(row["subject_id"]), str(row["session_id"]), match[1], match[2])
            found[key] = found.get(key, 0) + 1
    lines = []
    for (subject, session, named, geometry), n in found.items():
        files = f"{n} files" if n > 1 else "1 file"
        lines.append(
            f"{subject} {session}: {files} named {named}, but the image geometry is {geometry}; "
            "check before using it as either."
        )
    return lines


def _mixed_b(frame: pd.DataFrame) -> list[str]:
    n_b = _numbers(frame, "n_b_values")
    mixed = rows(frame, (n_b >= 2) & (col(frame, "diffusion_role").astype(str) != "map"))
    if mixed.empty:
        return []
    shells = sorted(set(col(mixed, "b_values").astype(str)))
    top = float(_numbers(mixed, "max_b_value").max())
    series = (
        "1 diffusion series holds" if len(mixed) == 1 else f"{len(mixed)} diffusion series hold"
    )
    return [
        f"{series} several b-values in one series ({' / '.join(shells[:2])}): split by b-value "
        f"to use b={top:g} alone."
    ]


def _partial(frame: pd.DataFrame) -> list[str]:
    share = _numbers(frame, "z_coverage_share")
    slices = _numbers(frame, "n_slices")
    mask = (
        (share < PARTIAL_SHARE)
        & (slices >= MIN_SLICES)
        & (col(frame, "object_kind").astype(str) == "image")
        & (col(frame, "is_localizer").astype(str) != "True")
        & (col(frame, "modality").astype(str) == "CT")
    )
    partial = rows(frame, mask).assign(_share=share[mask]).sort_values("_share", kind="stable")
    if partial.empty:
        return []
    names = [f"{_name(row)} {float(row['_share']):.0%}" for _, row in partial.iterrows()]
    what = (
        "Partial coverage: 1 CT series covers"
        if len(names) == 1
        else f"Partial coverage: {len(names)} CT series cover"
    )
    return [
        f"{what} under half of {'its' if len(names) == 1 else 'their'} exam head to foot: "
        f"{_examples(names)}."
    ]


def _name_vs_header(frame: pd.DataFrame) -> list[str]:
    evidence = col(frame, "sequence_evidence").astype(str)
    mask = (col(frame, "sequence_confidence").astype(str) == "low") & evidence.str.contains(
        ", but ", regex=False
    )
    doubtful = rows(frame, mask)
    if doubtful.empty:
        return []
    first = doubtful.iloc[0]
    why = _BUT.search(str(first["sequence_evidence"]))
    more = f" (+{len(doubtful) - 1} more)" if len(doubtful) > 1 else ""
    return [
        f"{_name(first)}{more}: named {first['sequence']}, but "
        + (why[1].strip() if why else "the parameters disagree")
        + "; ask first."
    ]


def series_findings(frame: pd.DataFrame) -> list[str]:
    """The findings in *frame* (index rows) the user must hear, short, most important first.

    Duplicate and same-day studies, file names contradicting the geometry,
    several b-values in one series, partial CT coverage, and a name the
    acquisition parameters contradict. At most :data:`MAX_LINES` lines of at
    most :data:`MAX_CHARS` characters; empty when there is nothing to say.
    """
    if frame.empty:
        return []
    lines = [
        *_copies(frame),
        *_plane_conflicts(frame),
        *_mixed_b(frame),
        *_partial(frame),
        *_name_vs_header(frame),
    ]
    return [_short(line) for line in lines[:MAX_LINES]]
