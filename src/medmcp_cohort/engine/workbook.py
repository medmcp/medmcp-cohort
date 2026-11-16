"""Reading Excel-named tables (``.xlsx``, legacy ``.xls``) by what their bytes hold.

Exports from hospital and web systems often save an HTML page or a CSV under an
``.xls`` name, an ``.xlsx`` gets renamed ``.xls``, and a password-protected
workbook is an OLE2 container whatever its extension. The format is therefore
taken from the file's first bytes, not its name: ``.xlsx`` is read with
openpyxl, legacy Excel 97-2003 ``.xls`` with xlrd (both through pandas), an
HTML table with pandas/lxml, and a text table is left to the caller's CSV
reader. Encrypted, damaged and Excel 2003 XML files are refused with a
specific message.

pandas is imported inside the functions: the inventory imports this module on
paths that must stay light.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    import pandas as pd

#: File extensions treated as Excel workbooks.
EXCEL_SUFFIXES: Final = (".xlsx", ".xls")

ExcelKind = Literal["xlsx", "xls", "encrypted", "html", "spreadsheetml", "text", "empty", "unknown"]

_OLE2_MAGIC: Final = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC: Final = b"PK\x03\x04"
# The stream an OLE2 container holds when it is a password-protected .xlsx.
_ENCRYPTED_PACKAGE: Final = "EncryptedPackage".encode("utf-16-le")
_ENGINES: Final = {"xlsx": "openpyxl", "xls": "xlrd"}
_KIND_NAMES: Final = {"xlsx": ".xlsx workbook", "xls": "legacy Excel 97-2003 (.xls) workbook"}
_ENCRYPTED: Final = (
    "{name} is password-protected (encrypted), so it cannot be read. Open it in Excel "
    "or LibreOffice with the password, save an unprotected copy (.xlsx or .csv), and "
    "pass that file."
)


@dataclass
class Workbook:
    """One sheet of an Excel-named file, read.

    Attributes:
        frame: The sheet's cells.
        sheets: Sheet names of the workbook (empty for an HTML page).
        sheet: The sheet that was read.
        notes: How the file was read when it was not what its name says.
    """

    frame: pd.DataFrame
    sheets: list[str] = field(default_factory=lambda: list[str]())
    sheet: str = ""
    notes: list[str] = field(default_factory=lambda: list[str]())


def excel_kind(path: Path) -> ExcelKind:
    """What a file with an Excel name holds, judged from its bytes.

    Args:
        path: The file.

    Returns:
        ``xlsx``, ``xls``, ``encrypted``, ``html``, ``spreadsheetml`` (Excel 2003
        XML), ``text`` (a delimited table), ``empty`` or ``unknown``.
    """
    with path.open("rb") as handle:
        head = handle.read(8192)
    if head.startswith(_ZIP_MAGIC):
        return "xlsx"
    if head.startswith(_OLE2_MAGIC):
        return "encrypted" if _ENCRYPTED_PACKAGE in path.read_bytes() else "xls"
    if not head.strip():
        return "empty"
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = head.decode("utf-16", errors="ignore")
    elif b"\x00" in head:
        return "unknown"
    else:
        text = head.decode("utf-8", errors="ignore")
    start = text.lstrip("﻿ \t\r\n").lower()
    if start.startswith("<"):
        if "urn:schemas-microsoft-com:office:spreadsheet" in start:
            return "spreadsheetml"
        return "html" if b"<table" in path.read_bytes().lower() else "unknown"
    return "text"


def refusal(path: Path, kind: ExcelKind) -> str | None:
    """The message for a file of ``kind`` that cannot be read, None when it can."""
    if kind == "encrypted":
        return _ENCRYPTED.format(name=path.name)
    if kind == "spreadsheetml":
        return (
            f"{path.name} is an Excel 2003 XML spreadsheet (SpreadsheetML), not a binary "
            "workbook; open it in Excel or LibreOffice and save it as .xlsx or .csv"
        )
    if kind == "empty":
        return f"{path.name} is empty (0 bytes or only blank space)"
    if kind == "unknown":
        return (
            f"{path.name} has an Excel name but is not an Excel workbook (nor an HTML or "
            "text table); the file may be damaged or truncated. Re-export or re-download "
            "it, or save it as .xlsx or .csv."
        )
    return None


def text_note(path: Path) -> str:
    """The note for a delimited text table saved under an Excel name."""
    return (
        f"{path.name} is not an Excel workbook but a text table with an Excel name (a "
        "common export); it was read as delimited text"
    )


def _unreadable(path: Path, kind: str, exc: Exception) -> ValueError:
    reason = str(exc).strip() or type(exc).__name__
    if "encrypted" in reason.lower():
        return ValueError(_ENCRYPTED.format(name=path.name))
    return ValueError(
        f"{path.name} looks like a {_KIND_NAMES[kind]} but could not be read ({reason}); "
        "the file may be damaged or truncated. Re-export or re-download it, or open it "
        "in Excel or LibreOffice and save it as .xlsx or .csv."
    )


def _has_table(frame: pd.DataFrame) -> bool:
    """At least two filled rows and two filled columns."""
    filled = frame.notna().to_numpy() & (frame.astype(str).map(str.strip) != "").to_numpy()
    return int(filled.any(axis=0).sum()) >= 2 and int(filled.any(axis=1).sum()) >= 2


def _cells(frame: pd.DataFrame) -> pd.DataFrame:
    """Raw cells of a parsed HTML table: pandas lifts ``<th>`` rows into the columns."""
    import pandas as pd

    if isinstance(frame.columns, pd.RangeIndex):
        return frame
    levels = (
        [list(map(str, frame.columns.get_level_values(i))) for i in range(frame.columns.nlevels)]
        if isinstance(frame.columns, pd.MultiIndex)
        else [list(map(str, frame.columns))]
    )
    return pd.DataFrame([*levels, *frame.astype(object).to_numpy().tolist()], dtype=object)


def _read_html(path: Path, header: int | None) -> Workbook:
    import pandas as pd

    try:
        tables = pd.read_html(path, header=header)
    except Exception as exc:  # lxml/pandas parse errors share no base class
        raise ValueError(
            f"{path.name} has an Excel name but holds an HTML page whose table could not "
            f"be read ({exc}); open it in Excel or LibreOffice and save it as .xlsx or .csv"
        ) from exc
    if header is None:
        tables = [_cells(table) for table in tables]
    usable = [i for i, table in enumerate(tables) if _has_table(table)]
    pick = usable[0] if usable else 0
    note = (
        f"{path.name} is not an Excel workbook but an HTML page with an Excel name (a "
        "common export from web and hospital systems); its table was read"
    )
    if len(tables) > 1:
        note += f" (table {pick + 1} of {len(tables)})"
    return Workbook(frame=tables[pick], notes=[note])


def read_workbook(
    path: Path,
    *,
    kind: ExcelKind,
    sheet: str | None = None,
    header: int | None = 0,
    nrows: int | None = None,
) -> Workbook:
    """Read one sheet of an Excel-named file that :func:`excel_kind` called readable.

    The first sheet is read unless ``sheet`` names another (matched exactly, then
    case-insensitively).

    Args:
        path: The file.
        kind: Its :func:`excel_kind` (``xlsx``, ``xls`` or ``html``).
        sheet: Sheet name to read (default: the first).
        header: Zero-based header row, or None for raw cells.
        nrows: Read at most this many rows (after the header).

    Returns:
        The sheet with the workbook's sheet names.

    Raises:
        ValueError: If the file cannot be read or the sheet does not exist.
    """
    import pandas as pd

    message = refusal(path, kind)
    if message is not None or kind == "text":
        raise ValueError(message or text_note(path))
    if kind == "html":
        return _read_html(path, header)
    notes: list[str] = []
    expected = "xls" if path.suffix.lower() == ".xls" else "xlsx"
    if kind != expected:
        notes.append(
            f"{path.name} is named {path.suffix} but is a {_KIND_NAMES[kind]}; it was read as one"
        )
    try:
        book = pd.ExcelFile(path, engine=_ENGINES[kind])
    except Exception as exc:  # xlrd, openpyxl and zipfile errors share no base class
        raise _unreadable(path, kind, exc) from exc
    with book:
        sheets = [str(name) for name in book.sheet_names]
        chosen = sheets[0] if sheets else ""
        if sheet is not None:
            match = [s for s in sheets if s == sheet] or [
                s for s in sheets if s.casefold() == sheet.strip().casefold()
            ]
            if not match:
                raise ValueError(f"sheet {sheet!r} not found in {path.name}; its sheets: {sheets}")
            chosen = match[0]
        try:
            frame = pd.read_excel(book, sheet_name=chosen, header=header, nrows=nrows)
        except Exception as exc:  # a damaged sheet inside a readable workbook
            raise _unreadable(path, kind, exc) from exc
    return Workbook(frame=frame, sheets=sheets, sheet=chosen, notes=notes)
