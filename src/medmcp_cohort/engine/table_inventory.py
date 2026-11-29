"""Inventory of tabular files (CSV/TSV/XLSX/XLS) lying in a dataset folder.

Clinical tables often hold what the image headers lack: visit dates, days
between studies, age at scan. This module only *lists* such tables — path, row
count, column names and which columns look like a subject id, a date, a time
span or a visit label — so that a summary can point at them. It never computes
anything from their values and never decides which column is the right one.

Only the header and a handful of rows are read. Semicolon delimiters, a title
row above the header and two-row headers are tolerated.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

from medmcp_cohort.engine.workbook import EXCEL_SUFFIXES

#: At most this many tables are described; further ones are only counted.
MAX_TABLES: Final = 40
#: Rows are only counted for files up to this size.
MAX_COUNT_BYTES: Final = 50 * 1024 * 1024
#: Columns kept per table.
MAX_COLUMNS: Final = 80
TABLE_SUFFIXES: Final = (".csv", ".tsv", ".tab", ".xlsx", ".xls")

_SAMPLE_LINES: Final = 8
_DELIMITERS: Final = (",", ";", "\t", "|")
# BIDS tables the index already consumes, or that describe signals, not visits.
_BIDS_CONSUMED = re.compile(
    r"(?:^participants|_scans|_sessions|_events|_channels|_electrodes|_physio|_stim|"
    r"_coordsystem|_bold|_dwi|_blood|_aslcontext)\.tsv$",
    re.IGNORECASE,
)
_ROLE_PATTERNS: Final[dict[str, re.Pattern[str]]] = {
    "subject": re.compile(
        r"^(?:id|ids|pid|mrn|subject|subjects|sub|patient|patienten|pat|participant|proband|"
        r"case|name)(?:$|[ _-]?(?:id|nr|no|number|code|name)$)|subject[ _-]?id|patient[ _-]?id|"
        r"participant[ _-]?id|^bids[ _-]?(?:id|subject|participant)$",
        re.IGNORECASE,
    ),
    "date": re.compile(
        # "exam" only as a word start: BodyPartExamined (IDC manifests) is no date.
        r"date|datum|acq[ _-]?time|birth|geburt|\bdob\b|untersuchung|(?<![a-z])exam",
        re.IGNORECASE,
    ),
    "time": re.compile(
        r"days?(?![a-z])|tage?(?![a-z])|interval|intervall|months?(?![a-z])|monate?(?![a-z])|"
        r"weeks?(?![a-z])|wochen?(?![a-z])|years?(?![a-z])|jahre?(?![a-z])|duration|dauer|"
        r"since|between|follow[ _-]?up|(?<![a-z])fu(?![a-z])|(?<![a-z])age(?![a-z])|"
        r"(?<![a-z])alter(?![a-z])|time|zeit|delay(?!ed)|onset",
        re.IGNORECASE,
    ),
    "session": re.compile(
        r"visit|session|(?<![a-z])ses(?![a-z])|time[ _-]?point|(?<![a-z])tp(?![a-z])|"
        r"wave|baseline|termin",
        re.IGNORECASE,
    ),
}


@dataclass
class TableInfo:
    """What one tabular file looks like from its first rows.

    Attributes:
        path: Path relative to the dataset folder.
        n_rows: Data rows (header excluded), or None when not counted.
        columns: Column names (truncated to :data:`MAX_COLUMNS`).
        delimiter: Detected delimiter (``,``, ``;``, ``tab``), or ``xlsx``, ``xls``
            or ``html`` for a workbook or an HTML page with an Excel name.
        header_rows: 1, or 2 when the header spans two rows.
        subject_columns: Columns that look like a subject id.
        date_columns: Columns that look like a date.
        time_columns: Columns that look like a time span or age (days, months,
            interval, age ...).
        session_columns: Columns that look like a visit or timepoint label.
        note: Anything unusual (unreadable, title row skipped ...).
    """

    path: str
    n_rows: int | None = None
    columns: list[str] = field(default_factory=lambda: [])
    delimiter: str = ""
    header_rows: int = 1
    subject_columns: list[str] = field(default_factory=lambda: [])
    date_columns: list[str] = field(default_factory=lambda: [])
    time_columns: list[str] = field(default_factory=lambda: [])
    session_columns: list[str] = field(default_factory=lambda: [])
    note: str = ""

    def as_record(self) -> dict[str, object]:
        """Flatten to one CSV row (lists joined with ``; ``)."""
        return {
            "path": self.path,
            "n_rows": "" if self.n_rows is None else self.n_rows,
            "n_columns": len(self.columns),
            "delimiter": self.delimiter,
            "header_rows": self.header_rows,
            "subject_columns": "; ".join(self.subject_columns),
            "date_columns": "; ".join(self.date_columns),
            "time_columns": "; ".join(self.time_columns),
            "session_columns": "; ".join(self.session_columns),
            "columns": "; ".join(self.columns),
            "note": self.note,
        }

    def as_summary(self) -> dict[str, object]:
        """Compact form for ``dataset_summary.json`` (all column names are in tables.csv)."""
        return {
            "path": self.path,
            "n_rows": self.n_rows,
            "n_columns": len(self.columns),
            "subject_columns": self.subject_columns,
            "date_columns": self.date_columns,
            "time_columns": self.time_columns,
            "session_columns": self.session_columns,
        }


def is_inventory_candidate(path: Path) -> bool:
    """True for a tabular file that is not a BIDS table the index already reads."""
    name = path.name.lower()
    if not name.endswith(TABLE_SUFFIXES) or name.startswith("~$"):
        return False
    return _BIDS_CONSUMED.search(name) is None


def _is_number(text: str) -> bool:
    try:
        float(text.replace(",", "."))
    except ValueError:
        return False
    return True


def _header_from_rows(rows: Sequence[Sequence[str]]) -> tuple[list[str], int, str]:
    """Pick the header among the first rows; returns (columns, header_rows, note).

    A leading row with a single filled cell is a title and is skipped. When the
    row under the header is also all text and the header has gaps (merged group
    labels), the two rows are combined into ``"group sub"`` names.
    """
    cleaned = [[cell.strip() for cell in row] for row in rows]
    cleaned = [row for row in cleaned if any(row)]
    if not cleaned:
        return [], 1, "empty table"
    note = ""
    width = max(len(row) for row in cleaned)
    start = 0
    while start < len(cleaned) - 1 and width > 1 and sum(1 for c in cleaned[start] if c) <= 1:
        start += 1
        note = "title row above the header skipped"
    top = cleaned[start] + [""] * (width - len(cleaned[start]))
    below = cleaned[start + 1] if start + 1 < len(cleaned) else []
    below = list(below) + [""] * (width - len(below))
    gaps = sum(1 for cell in top if not cell)
    below_is_text = bool(below) and all(not _is_number(cell) for cell in below if cell)
    if gaps and below_is_text and sum(1 for cell in below if cell) > sum(1 for c in top if c):
        columns: list[str] = []
        group = ""
        for upper, lower in zip(top, below, strict=True):
            group = upper or group
            columns.append(" ".join(part for part in (group, lower) if part) or "unnamed")
        return columns, 2, (note + "; " if note else "") + "two-row header combined"
    return [cell or f"unnamed_{i + 1}" for i, cell in enumerate(top)], 1, note


def _read_text_table(path: Path, info: TableInfo) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
        lines = [line for _, line in zip(range(_SAMPLE_LINES), handle, strict=False)]
    if not lines:
        return []
    counts = {delimiter: sum(line.count(delimiter) for line in lines) for delimiter in _DELIMITERS}
    delimiter = (
        "\t" if path.suffix.lower() in {".tsv", ".tab"} else max(counts, key=counts.__getitem__)
    )
    info.delimiter = "tab" if delimiter == "\t" else delimiter
    if path.stat().st_size <= MAX_COUNT_BYTES:
        with path.open("rb") as handle:
            total = sum(1 for line in handle if line.strip())
        info.n_rows = total
    return [list(row) for row in csv.reader(lines, delimiter=delimiter)]


def _read_xlsx(path: Path, info: TableInfo) -> list[list[str]]:
    # Imported here: openpyxl is only needed when a workbook is present.
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook.worksheets[0]
        info.delimiter = "xlsx"
        if len(workbook.worksheets) > 1:
            info.note = _sheets_note([ws.title for ws in workbook.worksheets])
        info.n_rows = sheet.max_row
        rows: list[list[str]] = []
        for row in sheet.iter_rows(min_row=1, max_row=_SAMPLE_LINES, values_only=True):
            rows.append(["" if cell is None else str(cell) for cell in row])
        return rows
    finally:
        workbook.close()


def _sheets_note(sheets: Sequence[str]) -> str:
    others = ", ".join(f"'{name}'" for name in sheets[1:])
    return f"first of {len(sheets)} sheets ('{sheets[0]}'; also {others}: pass sheet='<name>')"


def _read_excel(path: Path, info: TableInfo) -> list[list[str]]:
    """The first rows of an Excel-named file, read by what its bytes hold.

    ``.xlsx`` is read with openpyxl (rows streamed), legacy ``.xls`` and HTML
    tables saved under an Excel name through pandas, and a text table saved
    under an Excel name as text. An unreadable file raises ``ValueError`` with
    the reason.
    """
    from medmcp_cohort.engine.workbook import excel_kind, read_workbook, refusal, text_note

    kind = excel_kind(path)
    message = refusal(path, kind)
    if message is not None:
        raise ValueError(message)
    if kind == "text":
        rows = _read_text_table(path, info)
        info.note = text_note(path)
        return rows
    if kind == "xlsx":
        try:
            rows = _read_xlsx(path, info)
        except Exception as exc:  # zipfile/openpyxl errors share no base class
            raise ValueError(
                f"{path.name} looks like an .xlsx workbook but could not be read "
                f"({str(exc).strip() or type(exc).__name__}); it may be damaged or truncated"
            ) from exc
        if path.suffix.lower() != ".xlsx":
            info.note = "; ".join(
                part for part in (f"named {path.suffix} but an .xlsx workbook", info.note) if part
            )
        return rows
    # A legacy .xls holds at most 65,536 rows, so reading the sheet whole is cheap.
    book = read_workbook(path, kind=kind, header=None)
    frame = book.frame.astype(object).where(book.frame.notna(), None)
    info.delimiter = "html" if kind == "html" else "xls"
    info.n_rows = len(frame)
    notes = [*book.notes]
    if len(book.sheets) > 1:
        notes.append(_sheets_note(book.sheets))
    info.note = "; ".join(notes)
    return [
        ["" if cell is None else str(cell) for cell in row]
        for row in frame.head(_SAMPLE_LINES).to_numpy().tolist()
    ]


def describe_table(path: Path, root: Path) -> TableInfo:
    """Describe one tabular file from its first rows; never raises.

    Args:
        path: The table file.
        root: The dataset folder, for the relative path.

    Returns:
        A :class:`TableInfo`; unreadable files carry a note and no columns.
    """
    info = TableInfo(path=str(path.relative_to(root)))
    try:
        rows = (
            _read_excel(path, info)
            if path.suffix.lower() in EXCEL_SUFFIXES
            else _read_text_table(path, info)
        )
    except ValueError as exc:  # a broken table is listed with the reason, not fatal
        info.note = f"could not be read: {exc}"
        return info
    except Exception as exc:  # a broken table is listed, not fatal
        info.note = f"could not be read ({type(exc).__name__})"
        return info
    columns, header_rows, note = _header_from_rows(rows)
    info.header_rows = header_rows
    info.note = "; ".join(part for part in (info.note, note) if part)
    if info.n_rows is not None:
        skipped = header_rows + (1 if "title row" in note else 0)
        info.n_rows = max(0, info.n_rows - skipped)
    info.columns = columns[:MAX_COLUMNS]
    if len(columns) > MAX_COLUMNS:
        info.note = "; ".join(
            part
            for part in (info.note, f"{len(columns)} columns, first {MAX_COLUMNS} listed")
            if part
        )
    for column in info.columns:
        if _ROLE_PATTERNS["subject"].search(column):
            info.subject_columns.append(column)
        elif _ROLE_PATTERNS["date"].search(column):
            info.date_columns.append(column)
        elif _ROLE_PATTERNS["time"].search(column):
            info.time_columns.append(column)
        elif _ROLE_PATTERNS["session"].search(column):
            info.session_columns.append(column)
    return info


def inventory_tables(paths: Sequence[Path], root: Path) -> list[TableInfo]:
    """Describe up to :data:`MAX_TABLES` tabular files, shallowest paths first.

    Args:
        paths: Candidate table files found in the dataset folder.
        root: The dataset folder.

    Returns:
        One :class:`TableInfo` per described table.
    """
    ordered = sorted(paths, key=lambda path: (len(path.relative_to(root).parts), str(path)))
    return [describe_table(path, root) for path in ordered[:MAX_TABLES]]


#: An age column that says how old a person is, not when a visit took place.
_PLAIN_AGE = re.compile(
    r"^(?:age|alter|patient[ _-]?age)(?:[ _-]?(?:years?|yrs?|y|jahre|\(years?\)|in years))?$",
    re.IGNORECASE,
)
#: Session date columns the index already reads from BIDS ``*_sessions.tsv``.
_CONSUMED_SESSION_DATES: Final = frozenset({"acq_time", "acq_date", "acquisition_time"})


def is_plain_age(column: str) -> bool:
    """True for ``age`` / ``age_years``; False for ``age_at_scan`` or ``age_ses-2``."""
    return _PLAIN_AGE.match(column.strip()) is not None


def is_bids_visit_table(path: Path) -> bool:
    """``participants.tsv`` or a ``*_sessions.tsv``: read by the index, may hold intervals."""
    name = path.name.lower()
    return name == "participants.tsv" or name.endswith("_sessions.tsv")


def describe_visit_table(path: Path, root: Path) -> TableInfo | None:
    """Describe a BIDS participants / sessions table when it may hold visit times.

    The index reads these tables for age, sex and session dates, so they are not
    in the inventory as such. Columns such as ``months_time1_time2``,
    ``days_since_baseline``, ``scan_interval`` or ``age_at_ses-2`` (ds000220
    keeps its intervals there) and dates in ``participants.tsv`` are what a
    question about time between visits needs, so such a table is listed with
    only those columns.

    Returns:
        The description, or None when the table holds no such column.
    """
    info = describe_table(path, root)
    sessions_table = path.name.lower().endswith("_sessions.tsv")
    info.time_columns = [c for c in info.time_columns if not is_plain_age(c)]
    info.date_columns = [
        c
        for c in info.date_columns
        if not (sessions_table and c.strip().lower() in _CONSUMED_SESSION_DATES)
    ]
    if not info.time_columns and not info.date_columns:
        return None
    info.note = "; ".join(
        part
        for part in (
            info.note,
            "BIDS table read by the index for age, sex and session dates; its interval and "
            "date columns are listed",
        )
        if part
    )
    return info


#: Per-subject ``key: value`` / ``key=value`` metadata files (ACDC ``Info.cfg``,
#: CAMUS ``Info_2CH.cfg``).
KEY_VALUE_SUFFIXES: Final = (".cfg",)
_KEY_VALUE_LINE = re.compile(r"^\s*([A-Za-z][\w .-]{0,60}?)\s*[:=]\s*(.*?)\s*$")
#: A key-value file larger than this is not per-subject metadata.
_MAX_KEY_VALUE_BYTES: Final = 64 * 1024


def read_key_values(path: Path) -> dict[str, str] | None:
    """The ``key: value`` pairs of a small metadata file, or None when it is not one.

    Every non-empty, non-comment line must be ``key: value`` or ``key = value``.
    """
    try:
        if path.stat().st_size > _MAX_KEY_VALUE_BYTES:
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    pairs: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith(("#", ";", "[")):
            continue
        match = _KEY_VALUE_LINE.match(line)
        if match is None:
            return None
        pairs[match.group(1).strip()] = match.group(2)
    return pairs or None


def collect_key_values(paths: Sequence[Path], root: Path) -> dict[str, list[dict[str, str]]]:
    """Key-value metadata files grouped by file name, one record per file.

    Each record holds ``subject`` (the folder the file lies in), ``path``
    (relative to *root*) and the file's keys, so all ``Info.cfg`` files of a
    dataset form one per-subject table.
    """
    groups: dict[str, list[dict[str, str]]] = {}
    for path in sorted(paths):
        pairs = read_key_values(path)
        if pairs is None:
            continue
        record = {"subject": path.parent.name, "path": str(path.relative_to(root)), **pairs}
        groups.setdefault(path.name, []).append(record)
    return groups


#: A JSON clinical table larger than this is not read.
_MAX_JSON_TABLE_BYTES: Final = 20 * 1024 * 1024


def _flatten(record: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """One level of columns from a nested JSON record: ``comorbidities.copd``."""
    out: dict[str, str] = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(cast("dict[str, Any]", value), f"{name}."))
        elif isinstance(value, list):
            out[name] = json.dumps(value, ensure_ascii=False)
        else:
            out[name] = "" if value is None else str(value)
    return out


def read_json_records(path: Path) -> list[dict[str, str]] | None:
    """The records of a JSON clinical table (a list of 2+ objects), or None.

    Some datasets keep their clinical data in one JSON file: one object per
    case, some fields nested. Nested objects become ``parent.child`` columns, lists
    stay JSON text. Anything else (a sidecar, a config object) is None.
    """
    try:
        if path.stat().st_size > _MAX_JSON_TABLE_BYTES:
            return None
        with path.open("rb") as handle:
            if handle.read(64).lstrip()[:1] != b"[":
                return None
        loaded = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(loaded, list) or len(cast("list[Any]", loaded)) < 2:
        return None
    items = cast("list[Any]", loaded)
    if not all(isinstance(item, dict) for item in items):
        return None
    return [_flatten(cast("dict[str, Any]", item)) for item in items]


def json_table_csv_name(path: Path, root: Path) -> str:
    """File name of the flattened copy of the JSON table at *path*."""
    relative = str(path.relative_to(root)).rsplit(".", 1)[0]
    stem = re.sub(r"[^A-Za-z0-9]+", "_", relative).strip("_") or "table"
    return f"json_table_{stem}.csv"


def describe_json_records(
    path: Path, root: Path, records: Sequence[dict[str, str]], csv_name: str
) -> TableInfo:
    """A :class:`TableInfo` for a JSON clinical table flattened into *csv_name*."""
    info = describe_key_values(path.name, records, csv_name)
    info.note = (
        f"JSON table '{path.relative_to(root)}': {len(records)} records, flattened into "
        f"{csv_name} (nested fields as parent.child columns)"
    )
    return info


def describe_key_values(name: str, records: Sequence[dict[str, str]], csv_name: str) -> TableInfo:
    """A :class:`TableInfo` for one group of key-value files collected into *csv_name*."""
    columns = list(dict.fromkeys(key for record in records for key in record))
    info = TableInfo(
        path=csv_name,
        n_rows=len(records),
        columns=columns[:MAX_COLUMNS],
        delimiter=",",
        note=(
            f"collected from {len(records)} '{name}' key-value file(s), one row per folder "
            "(subject = the folder name)"
        ),
    )
    for column in info.columns:
        if column == "subject" or _ROLE_PATTERNS["subject"].search(column):
            info.subject_columns.append(column)
        elif column == "path":
            continue
        elif _ROLE_PATTERNS["date"].search(column):
            info.date_columns.append(column)
        elif _ROLE_PATTERNS["time"].search(column):
            info.time_columns.append(column)
        elif _ROLE_PATTERNS["session"].search(column):
            info.session_columns.append(column)
    return info


def key_value_csv_name(name: str) -> str:
    """File name of the collected table of the key-value files called *name*."""
    stem = re.sub(r"[^A-Za-z0-9]+", "_", name.rsplit(".", 1)[0]).strip("_") or "metadata"
    return f"key_values_{stem}.csv"
