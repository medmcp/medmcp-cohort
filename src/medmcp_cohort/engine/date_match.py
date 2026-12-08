"""Match rows of two tables by key and by the nearest date within a window.

The engine of ``transform_table``'s date join: for every row of this table (e.g.
a scan), the row of the other table (e.g. a clinical visit) with the same key
whose date is nearest, the last one before, or the first one after, within
``within`` days. Built on
:func:`pandas.merge_asof`; ``nearest`` runs it backward and forward and keeps the
closer side, so a tie (as far before as after) goes to the earlier date by an
explicit rule rather than by pandas internals.

Every left row is kept, in its order, with the matched date and the signed
distance (matched date minus this row's date: negative = before). A time axis
that is a plain number (weeks, days since baseline) is matched the same way, in
its own unit.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

import numpy as np
import pandas as pd

DIRECTIONS = ("nearest", "before", "after")
AXES = ("auto", "date", "number")
_ASOF: dict[str, Literal["backward", "forward"]] = {"before": "backward", "after": "forward"}


@dataclass
class DateMatch:
    """The joined table and what the match did."""

    frame: pd.DataFrame
    matched_column: str
    distance_column: str
    axis: str
    n_rows: int = 0
    n_matched: int = 0
    n_no_date: int = 0
    n_ties: int = 0
    max_abs_distance: float | None = None
    notes: list[str] = field(default_factory=lambda: list[str]())


def _numbers(series: pd.Series) -> pd.Series:
    """The series as numbers; what is not a number becomes empty."""
    return cast("pd.Series", pd.to_numeric(series, errors="coerce"))


def _looks_like_yyyymmdd(values: pd.Series) -> bool:
    """Integers such as 20190314: a date written without separators, not a count."""
    whole = values.dropna()
    if whole.empty or not bool((whole == whole.round()).all()):
        return False
    return bool(whole.between(18000101, 22001231).all())


_DAY_MONTH_YEAR = re.compile(r"^(\d{1,2})([./-])(\d{1,2})\2(\d{4})(?:[ T].*)?$")


def parse_dates(text: pd.Series, date_format: str | None = None) -> pd.Series:
    """Dates from text; unreadable values become NaT.

    Without *date_format*, ``dd.mm.yyyy`` / ``mm/dd/yyyy`` style columns are read
    with one order for the whole column (pandas would guess it from the first
    value and drop or swap the rest): day first when a first number is above 12
    or the separator is a dot, month first when a second number is above 12.

    Raises:
        ValueError: The order cannot be told (only ``/`` or ``-`` and every
            number at most 12), or the column mixes both orders: the message asks
            for ``date_format``.
    """
    kwargs: dict[str, str] = {"errors": "coerce"}
    values = text.astype("string").str.strip()
    if date_format:
        kwargs["format"] = date_format
    else:
        filled = values.dropna()
        filled = filled[filled != ""]
        parts = filled.str.extract(_DAY_MONTH_YEAR)
        if len(filled) and bool(parts[0].notna().all()):
            first = parts[0].astype(int)
            second = parts[2].astype(int)
            separators = set(map(str, parts[1]))
            day_first = bool((first > 12).any())
            month_first = bool((second > 12).any())
            if day_first and month_first:
                raise ValueError(
                    "the dates mix day-first and month-first values (e.g. "
                    f"{filled.iloc[int((first > 12).to_numpy().argmax())]!r} and "
                    f"{filled.iloc[int((second > 12).to_numpy().argmax())]!r}); give "
                    "date_format, e.g. '%d.%m.%Y'"
                )
            if not (day_first or month_first):
                if separators != {"."}:
                    raise ValueError(
                        f"dates like {filled.iloc[0]!r} can be day-first or month-first; "
                        "give date_format, e.g. '%d/%m/%Y' or '%m/%d/%Y'"
                    )
                day_first = True
            day, month = (first, second) if day_first else (second, first)
            iso = (
                parts[3] + "-" + month.astype(str).str.zfill(2) + "-" + day.astype(str).str.zfill(2)
            )
            values = values.copy()
            values.loc[filled.index] = iso
            kwargs["format"] = "%Y-%m-%d"
    with warnings.catch_warnings():
        # Other text is read value by value (pandas warns about that); unreadable → NaT.
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(values, **kwargs).astype("datetime64[ns]")  # pyright: ignore[reportCallIssue, reportArgumentType]


def time_axis(
    series: pd.Series, *, axis: str = "auto", date_format: str | None = None
) -> tuple[pd.Series, str]:
    """The column as a time axis: dates (datetime64) or plain numbers (float).

    ``auto`` takes numbers when every filled value is a number (weeks, days since
    baseline), except eight-digit values like 20190314, which are read as
    ``%Y%m%d`` dates; anything else is parsed as dates. Unreadable values are
    empty (NaT/NaN).

    Raises:
        ValueError: An unknown axis.
    """
    if axis not in AXES:
        raise ValueError(f"axis must be one of {', '.join(AXES)}")
    if axis == "auto" and date_format is None:
        if pd.api.types.is_datetime64_any_dtype(series):
            return pd.to_datetime(series), "date"
        filled = series.dropna()
        filled = cast("pd.Series", filled[filled.astype("string").str.strip() != ""])
        numbers = _numbers(filled)
        if len(filled) and bool(numbers.notna().all()):
            if _looks_like_yyyymmdd(numbers):
                axis, date_format = "date", "%Y%m%d"
                series = _numbers(series).astype("Int64").astype("string")
            else:
                axis = "number"
        else:
            axis = "date"
    if axis == "number":
        return _numbers(series).astype("float64"), "number"
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series), "date"
    return parse_dates(series, date_format), "date"


def _distance(later: pd.Series, earlier: pd.Series, axis: str) -> pd.Series:
    """Later - earlier: in days for dates, in the column's unit for numbers."""
    diff = later - earlier
    if axis == "date":
        return cast("pd.Series", diff).dt.total_seconds() / 86400.0
    return cast("pd.Series", diff).astype("float64")


def _keys(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Key columns as text (so 7 matches "7"), empty when missing."""
    return pd.DataFrame(
        {f"__k{i}": frame[c].astype("string").str.strip() for i, c in enumerate(columns)},
        index=frame.index,
    )


def unique_name(name: str, taken: set[str]) -> str:
    """*name*, or *name* with ``_2``, ``_3`` ... when taken; the result is added to *taken*."""
    candidate, number = name, 1
    while candidate in taken:
        number += 1
        candidate = f"{name}_{number}"
    taken.add(candidate)
    return candidate


def match_by_date(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_on: Sequence[str],
    right_on: Sequence[str],
    left_date: str,
    right_date: str,
    direction: str = "nearest",
    within: float | None = None,
    same_day: bool = True,
    axis: str = "auto",
    date_format: str | None = None,
    suffix: str = "_joined",
    distance_column: str | None = None,
    keep_unmatched: bool = True,
) -> DateMatch:
    """For each left row, the right row with the same key nearest/before/after in time.

    Args:
        left: This table (one output row per row, in order).
        right: The table to match from.
        left_on: Key columns of *left* (may be empty: match on time only).
        right_on: Key columns of *right*, as many as *left_on*.
        left_date: Time column of *left*.
        right_date: Time column of *right*.
        direction: ``nearest``, ``before`` (last at or before) or ``after``
            (first at or after).
        within: Largest distance allowed (days for dates; the column's unit for
            numbers); ``None`` = any distance.
        same_day: Whether a right row at exactly the left time may match.
        axis: ``auto``, ``date`` or ``number`` (see :func:`time_axis`).
        date_format: strptime format for both date columns, e.g. ``%d.%m.%Y``.
        suffix: Added to right columns whose names clash with left ones.
        distance_column: Name of the signed distance column (default
            ``<right_date>_days`` for dates, ``<right_date>_offset`` for numbers).
        keep_unmatched: Keep left rows without a match (with empty right columns).

    Returns:
        A :class:`DateMatch`.

    Raises:
        ValueError: Unknown columns, direction or axis, mismatched key lists, a
            negative window, or one time column read as dates and the other as
            numbers.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {', '.join(DIRECTIONS)}")
    if len(left_on) != len(right_on):
        raise ValueError("left_on and right_on need the same number of columns")
    for name, frame, cols in (
        ("this table", left, [*left_on, left_date]),
        ("other table", right, [*right_on, right_date]),
    ):
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise ValueError(
                f"{name}: unknown column(s) {missing}; it has: "
                f"{', '.join(map(str, frame.columns[:40]))}"
            )
    if within is not None and (not np.isfinite(float(within)) or float(within) < 0):
        raise ValueError("within must be a number of days ≥ 0")

    lt, l_axis = time_axis(cast("pd.Series", left[left_date]), axis=axis, date_format=date_format)
    rt, r_axis = time_axis(
        cast("pd.Series", right[right_date]),
        axis=axis,
        date_format=date_format,
    )
    if l_axis != r_axis:
        raise ValueError(
            f"{left_date!r} reads as {l_axis}s but {right_date!r} as {r_axis}s; pass axis"
        )
    unit = "days" if l_axis == "date" else "units"
    notes: list[str] = []

    keys = [f"__k{i}" for i in range(len(left_on))]
    lk = _keys(left, left_on)
    rk = _keys(right, right_on)
    lview = lk.assign(__t=lt.values, __row=np.arange(len(left)))
    rview = rk.assign(__t=rt.values, __rid=np.arange(len(right)))
    l_ok = lview["__t"].notna() & lview[keys].notna().all(axis=1)
    r_ok = rview["__t"].notna() & rview[keys].notna().all(axis=1)
    n_no_date = int((~l_ok).sum())
    r_bad = int((~r_ok).sum())
    if r_bad:
        notes.append(
            f"{r_bad} row(s) of the other table have no readable {right_date!r} or key "
            "and were not used"
        )
    rview = rview.loc[r_ok]
    dup = rview.duplicated(subset=[*keys, "__t"], keep="first")
    if int(dup.sum()):
        notes.append(
            f"{int(dup.sum())} row(s) of the other table repeat a key and {right_date!r} of an "
            "earlier row; the first of them (in file order) is the one matched"
        )
        rview = rview.loc[~dup]
    lsorted = lview.loc[l_ok].sort_values("__t", kind="stable")
    rsorted = rview.sort_values("__t", kind="stable")
    if l_axis == "date":
        tol = None if within is None else pd.Timedelta(days=float(within))
    else:
        tol = None if within is None else float(within)

    def asof(how: Literal["backward", "forward"]) -> pd.DataFrame:
        merged = pd.merge_asof(
            lsorted[["__row", "__t", *keys]],
            rsorted[["__rid", "__t", *keys]].rename(columns={"__t": "__rt"}),
            left_on="__t",
            right_on="__rt",
            by=keys or None,
            direction=how,
            tolerance=tol,  # pyright: ignore[reportArgumentType]
            allow_exact_matches=same_day,
        )
        return cast("pd.DataFrame", merged.set_index("__row")[["__rid", "__rt"]])

    n_ties = 0
    if direction == "nearest":
        back, fwd = asof("backward"), asof("forward")
        t = cast("pd.Series", lsorted.set_index("__row")["__t"])
        d_back = _distance(t, cast("pd.Series", back["__rt"]), l_axis)
        d_fwd = _distance(cast("pd.Series", fwd["__rt"]), t, l_axis)
        take_fwd = fwd["__rid"].notna() & (back["__rid"].isna() | (d_fwd < d_back))
        n_ties = int(
            (
                back["__rid"].notna()
                & fwd["__rid"].notna()
                & (d_fwd == d_back)
                & (back["__rid"] != fwd["__rid"])
            ).sum()
        )
        chosen = back.copy()
        chosen.loc[take_fwd] = fwd.loc[take_fwd]
    else:
        chosen = asof(_ASOF[direction])
    rid = pd.Series(np.nan, index=np.arange(len(left)), dtype="float64")
    rid.loc[chosen.index] = chosen["__rid"].astype("float64")
    matched = rid.notna().to_numpy()

    other = right.reset_index(drop=True).copy()
    other.columns = [str(c) for c in other.columns]
    left_cols = set(map(str, left.columns))
    taken = set(left_cols)
    rename = {c: unique_name(f"{c}{suffix}", taken) for c in other.columns if c in left_cols}
    # The key columns are already on the left when they have the same names.
    drop = [c for c, lc in zip(right_on, left_on, strict=True) if c == lc]
    other = other.drop(columns=[c for c in drop if c != right_date])
    other = other.rename(columns=rename)
    matched_column = rename.get(right_date, right_date)
    other[matched_column] = rt.values if l_axis == "number" else rt.dt.strftime("%Y-%m-%d").values
    picked = other.reindex(rid.fillna(-1).astype(int).where(matched, -1).to_numpy())
    picked.index = left.index
    picked.loc[~matched, :] = pd.NA
    if distance_column is None:
        distance_column = f"{right_date}_{'days' if l_axis == 'date' else 'offset'}"
    rt_matched = pd.Series(rt.to_numpy(), dtype=rt.dtype).reindex(
        rid.fillna(-1).astype(int).to_numpy()
    )
    rt_matched.index = left.index
    distance = _distance(rt_matched, pd.Series(lt.to_numpy(), index=left.index), l_axis).where(
        matched
    )
    out = pd.concat([left, picked], axis=1)
    out[distance_column] = distance.to_numpy()
    if not keep_unmatched:
        out = out.loc[matched].reset_index(drop=True)

    n_matched = int(matched.sum())
    abs_d = distance.abs().dropna()
    max_abs = float(abs_d.max()) if len(abs_d) else None
    window = "any distance" if within is None else f"{within:g} {unit}"
    on_day = " on or" if same_day else ""
    which = {
        "nearest": f"the nearest {right_date!r} to",
        "before": f"the last {right_date!r}{on_day} before",
        "after": f"the first {right_date!r}{on_day} after",
    }[direction]
    notes.insert(
        0,
        f"{n_matched} of {len(left)} row(s) matched {which} their {left_date!r} within {window}"
        + (f" (largest distance {max_abs:g} {unit})" if max_abs is not None else ""),
    )
    unmatched = len(left) - n_matched - n_no_date
    if unmatched:
        notes.append(
            f"{unmatched} row(s) found no {right_date!r} within {window}"
            + ("" if keep_unmatched else " and were dropped")
        )
    if n_no_date:
        notes.append(
            f"{n_no_date} row(s) of this table have no readable {left_date!r} or key and "
            "were not matched"
        )
    if n_ties:
        notes.append(
            f"{n_ties} row(s) were as far from an earlier as from a later {right_date!r}; "
            "they took the earlier one"
        )
    return DateMatch(
        frame=out,
        matched_column=matched_column,
        distance_column=distance_column,
        axis=l_axis,
        n_rows=len(left),
        n_matched=n_matched,
        n_no_date=n_no_date,
        n_ties=n_ties,
        max_abs_distance=max_abs,
        notes=notes,
    )
