"""Declarative table transforms: read many tables, reshape, derive, aggregate, join.

The generic answer to "the tools almost fit, so the assistant writes a script":
stack per-file tables, keep the rows that matter, turn a long table wide, compute a
column from other columns, summarise per subject, and join onto another table, all
as a list of named steps that is written next to the result. Nothing here tests
or models (that is medmcp-stats); a ``derive`` is arithmetic over named columns,
parsed into a small tree, never ``eval``-ed.

Readers (by suffix, or ``fmt``): CSV/TSV/Excel through :func:`read_table`; JSON
(a list of records, ``{key: record}``, or ``{"<key>": [records]}``); JSON Lines;
``Key: value`` text files (one record per file, e.g. ``Info.cfg``); a GDC MAF or
any TSV with leading ``#`` comment lines; each optionally gzip-compressed.
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import io
import json
import math
import operator
import re
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import pandas as pd

from medmcp_cohort.engine.anndata_io import read_table
from medmcp_cohort.engine.date_match import match_by_date, parse_dates, unique_name

FORMATS = ("auto", "csv", "tsv", "excel", "json", "jsonl", "key_value", "commented_tsv")
_KEY_VALUE_SUFFIXES = {".cfg", ".conf", ".ini", ".properties"}
_JSONL_SUFFIXES = {".jsonl", ".ndjson"}
_COMMENTED_SUFFIXES = {".maf", ".vcf_table", ".seg"}
_TEXT_TSV_SUFFIXES = {".tsv", ".tab", ".txt"}
_MAX_FILES = 20000


@dataclass
class TransformRun:
    """What a transform did: the table, and a record of every step."""

    frame: pd.DataFrame
    inputs: list[dict[str, Any]] = field(default_factory=lambda: list[dict[str, Any]]())
    steps: list[dict[str, Any]] = field(default_factory=lambda: list[dict[str, Any]]())
    warnings: list[str] = field(default_factory=lambda: list[str]())


# ── reading ─────────────────────────────────────────────────────────────────────


def expand_inputs(inputs: str | Iterable[str]) -> list[Path]:
    """Expand paths and glob patterns (``**`` allowed) into files, in a stable order.

    Raises:
        FileNotFoundError: A pattern or path matches nothing.
        ValueError: More files than the tool handles in one call.
    """
    items = [inputs] if isinstance(inputs, str) else list(inputs)
    if not items:
        raise ValueError("no input given: pass a table path or a glob pattern")
    files: list[Path] = []
    for item in items:
        text = str(item)
        if any(ch in text for ch in "*?["):
            matched = sorted(Path(p) for p in glob(text, recursive=True) if Path(p).is_file())
            if not matched:
                raise FileNotFoundError(f"the pattern {text!r} matches no file")
            files.extend(matched)
        else:
            path = Path(text)
            if not path.is_file():
                raise FileNotFoundError(f"table not found: {path}")
            files.append(path)
    unique = list(dict.fromkeys(files))
    if len(unique) > _MAX_FILES:
        raise ValueError(
            f"{len(unique)} files match; at most {_MAX_FILES} are read in one call. "
            "Narrow the pattern or split the work by folder."
        )
    return unique


def _logical_suffix(path: Path) -> tuple[str, bool]:
    """The suffix that names the format, and whether the file is gzip-compressed."""
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        return (suffixes[-2] if len(suffixes) > 1 else ""), True
    return (suffixes[-1] if suffixes else ""), False


def detect_format(path: Path) -> str:
    """The reader a file needs, from its name (see :data:`FORMATS`)."""
    suffix, _ = _logical_suffix(path)
    if suffix in {".xlsx", ".xls", ".xlsm"}:
        return "excel"
    if suffix == ".json":
        return "json"
    if suffix in _JSONL_SUFFIXES:
        return "jsonl"
    if suffix in _KEY_VALUE_SUFFIXES:
        return "key_value"
    if suffix in _COMMENTED_SUFFIXES or suffix in _TEXT_TSV_SUFFIXES:
        return "commented_tsv"
    return "csv"


def _read_text(path: Path, gz: bool) -> str:
    data = gzip.decompress(path.read_bytes()) if gz else path.read_bytes()
    return data.decode("utf-8-sig", errors="replace")


def _json_records(obj: Any, record_path: str | None) -> tuple[list[dict[str, Any]], str]:
    """Rows from a parsed JSON document, and how its shape was read."""
    if record_path:
        for part in record_path.split("."):
            if not isinstance(obj, Mapping) or part not in obj:
                raise ValueError(f"record_path {record_path!r}: no key {part!r} in the JSON")
            obj = cast("Mapping[str, Any]", obj)[part]
    if isinstance(obj, list):
        rows = cast("list[Any]", obj)
        if not all(isinstance(r, Mapping) for r in rows):
            return [{"value": r} for r in rows], "a list of values (one column 'value')"
        return [dict(cast("Mapping[str, Any]", r)) for r in rows], "a list of records"
    if isinstance(obj, Mapping):
        mapping = cast("Mapping[str, Any]", obj)
        lists = [k for k, v in mapping.items() if isinstance(v, list)]
        if len(lists) == 1 and all(
            isinstance(r, Mapping) for r in cast("list[Any]", mapping[lists[0]])
        ):
            records = cast("list[Mapping[str, Any]]", mapping[lists[0]])
            return [dict(r) for r in records], f"the record list under {lists[0]!r}"
        if mapping and all(isinstance(v, Mapping) for v in mapping.values()):
            return (
                [{"key": k, **dict(cast("Mapping[str, Any]", v))} for k, v in mapping.items()],
                "an object of records (its keys in column 'key')",
            )
        return [dict(mapping)], "a single record"
    raise ValueError("the JSON holds neither records nor an object of records")


def _read_key_value(text: str) -> dict[str, Any]:
    """One record from ``Key: value`` / ``Key = value`` lines; ``#``/``;`` lines skipped."""
    record: dict[str, Any] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";", "[")):
            continue
        match = re.match(r"^([^:=]+?)\s*[:=]\s*(.*)$", line)
        if match:
            record[match.group(1).strip()] = match.group(2).strip()
    return record


def read_one(
    path: Path,
    *,
    fmt: str = "auto",
    header_row: int = 0,
    sheet: str | None = None,
    record_path: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Read one file into a frame; also say how it was read.

    Raises:
        ValueError: An unknown format, or a file the format cannot read.
    """
    if fmt not in FORMATS:
        raise ValueError(f"format {fmt!r} is not one of {', '.join(FORMATS)}")
    kind = detect_format(path) if fmt == "auto" else fmt
    _, gz = _logical_suffix(path)
    if kind == "csv" and not gz and not _has_delimiter(path, header_row):
        # One column: the delimiter sniffer in read_table guesses wrong without one.
        return pd.read_csv(path, header=header_row, encoding="utf-8-sig"), "CSV, one column"
    if kind == "excel" or (kind in {"csv", "tsv"} and not gz):
        if kind == "tsv" and path.suffix.lower() not in {".tsv", ".tab"}:
            frame = pd.read_csv(path, sep="\t", header=header_row)
        else:
            frame = read_table(path, header_row=header_row, sheet=sheet)
        return frame, kind
    text = _read_text(path, gz)
    if kind == "json":
        rows, shape = _json_records(json.loads(text), record_path)
        return pd.json_normalize(rows, sep="."), f"JSON, {shape}"
    if kind == "jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        return pd.json_normalize(rows, sep="."), "JSON Lines"
    if kind == "key_value":
        return pd.DataFrame([_read_key_value(text)]), "Key: value lines"
    lines = text.splitlines()
    skipped = 0
    while skipped < len(lines) and lines[skipped].startswith("#"):
        skipped += 1
    body = "\n".join(lines[skipped:])
    sep = "," if kind == "csv" else "\t"
    frame = pd.read_csv(io.StringIO(body), sep=sep, header=header_row, low_memory=False)
    note = f"{'CSV' if sep == ',' else 'tab-separated'}"
    if skipped:
        note += f", {skipped} leading '#' line(s) skipped"
    return frame, note


def _has_delimiter(path: Path, header_row: int) -> bool:
    """Whether the header line of a text table holds a , ; or tab."""
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        for number, line in enumerate(handle):
            if number == header_row:
                return any(d in line for d in (",", ";", "\t"))
    return True


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_inputs(
    inputs: str | Iterable[str],
    *,
    fmt: str = "auto",
    header_row: int = 0,
    sheet: str | None = None,
    record_path: str | None = None,
    source_columns: bool | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str]]:
    """Read and stack every input file; record each file (path, how read, rows, SHA-256).

    With several files (or ``source_columns=True``), each row gets ``source_file``
    (the file's absolute path), ``source_name`` (its file name), ``source_folder``
    (its folder name) and ``source_stem`` (file name without suffixes), so a
    per-file record such as ``patient001/Info.cfg`` keeps its subject.
    """
    files = expand_inputs(inputs)
    frames: list[pd.DataFrame] = []
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    many = len(files) > 1 if source_columns is None else source_columns
    column_sets: list[set[str]] = []
    for path in files:
        frame, how = read_one(
            path, fmt=fmt, header_row=header_row, sheet=sheet, record_path=record_path
        )
        frame.columns = [str(c) for c in frame.columns]
        if many:
            frame = frame.copy()
            frame["source_file"] = str(path.resolve())
            frame["source_name"] = path.name
            frame["source_folder"] = path.parent.name
            frame["source_stem"] = path.name.split(".")[0]
        column_sets.append(set(frame.columns))
        frames.append(frame)
        records.append(
            {"path": str(path), "read_as": how, "rows": len(frame), "sha256": _sha256(path)}
        )
    if len(frames) == 1:
        return frames[0], records, warnings
    empty_files = [r["path"] for r in records if r["rows"] == 0]
    if empty_files:
        warnings.append(
            f"{len(empty_files)} of {len(files)} files have no rows "
            f"(e.g. {Path(empty_files[0]).name}); each is listed in the log with rows 0"
        )
    kept = [f for f in frames if len(f)] or frames[:1]
    if len(kept) == 1:
        return kept[0], records, warnings
    frames = kept
    column_sets = [set(f.columns) for f in kept]
    union = set[str]().union(*column_sets)
    partial = sorted(c for c in union if sum(c in s for s in column_sets) < len(column_sets))
    if partial:
        shown = ", ".join(partial[:12]) + (" …" if len(partial) > 12 else "")
        warnings.append(
            f"the {len(frames)} files do not share every column; missing values were left "
            f"empty in: {shown}"
        )
    return pd.concat(frames, ignore_index=True, sort=False), records, warnings


# ── expressions (derive) ────────────────────────────────────────────────────────

_COMPARE: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _is_number(value: Any) -> bool:
    if isinstance(value, pd.Series):
        series: pd.Series = value
        return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_date(value: Any) -> bool:
    if isinstance(value, pd.Series):
        return pd.api.types.is_datetime64_any_dtype(value)
    return isinstance(value, pd.Timestamp)


def _compare(op: type[ast.cmpop], left: Any, right: Any) -> Any:
    """Compare two values; missing → False.

    Dates compare as dates when either side is a date (``parse_date``), numbers
    as numbers when either side is a number, else as text.
    """
    if _is_date(left) or _is_date(right):
        a, b = _dates(left), _dates(right)
    elif _is_number(left) or _is_number(right):
        a, b = _num(left), _num(right)
    else:
        a, b = _txt(left), _txt(right)
    result = _COMPARE[op](a, b)
    if isinstance(result, pd.Series):
        out: pd.Series = result.fillna(False).astype(bool)
        if isinstance(a, pd.Series):
            out &= a.notna()
        if isinstance(b, pd.Series):
            out &= b.notna()
        return out
    return bool(result)


def _truth(value: Any) -> Any:
    if isinstance(value, pd.Series):
        series: pd.Series = value
        return series.fillna(False).astype(bool)
    return bool(value)


def _fn_not(value: Any) -> Any:
    t = _truth(value)
    return ~t if isinstance(t, pd.Series) else not t


def _fn_if_else(test: Any, yes: Any, no: Any) -> Any:
    t = _truth(test)
    if isinstance(t, pd.Series):
        index = t.index
        a = yes if isinstance(yes, pd.Series) else pd.Series([yes] * len(index), index=index)
        b = no if isinstance(no, pd.Series) else pd.Series([no] * len(index), index=index)
        picked = np.where(t.to_numpy(), a.astype(object).to_numpy(), b.astype(object).to_numpy())
        return pd.Series(picked, index=index, dtype=object).infer_objects()
    return yes if t else no


def _fn_is_null(value: Any) -> Any:
    if isinstance(value, pd.Series):
        series: pd.Series = value
        return series.isna()
    return value is None or (isinstance(value, float) and math.isnan(value))


_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_BACKTICK = re.compile(r"`([^`]+)`")


@dataclass
class _Expr:
    """A parsed ``derive`` expression: its tree and the column each name stands for."""

    tree: ast.expr
    names: dict[str, str]


def parse_expression(text: str, columns: Iterable[str]) -> _Expr:
    """Parse arithmetic over columns; names with spaces or dots go in backticks.

    Allowed: column names, numbers, quoted strings, ``+ - * /``, unary minus,
    parentheses, comparisons ``== != < <= > >=`` (one per pair), ``and or not``,
    and the functions ``abs, round, log, sqrt, min, max, coalesce, substr, split,
    lower, upper, strip, extract, concat, replace, lpad, contains, number, text,
    if_else, is_null`` and,
    for dates, ``parse_date(value[, format]), days_between(start, end),
    add_days(date, n), year(date)``.

    Raises:
        ValueError: The expression uses anything else, or an unknown column.
    """
    known = list(columns)
    names: dict[str, str] = {}

    def _sub(match: re.Match[str]) -> str:
        key = f"__col{len(names)}"
        names[key] = match.group(1)
        return key

    source = _BACKTICK.sub(_sub, text)
    _spelling_hint(source, text)
    try:
        with warnings.catch_warnings():
            # A regex like "frame(\d+)" in a string is an invalid Python escape; keep it as typed.
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"cannot parse the expression {text!r}: {exc.msg}") from None
    tree = _Literals(set(known)).visit(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in names:
                continue
            if node.id in _FUNCTIONS and _is_called(tree, node):
                continue
            names[node.id] = node.id
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError(
                    "functions are called by name, e.g. replace(col, ',', '.'), not as "
                    "col.replace(...); allowed: " + ", ".join(sorted(_FUNCTIONS))
                )
            if node.func.id not in _FUNCTIONS:
                name = node.func.id
                instead = _FUNCTION_ALIASES.get(name.lower())
                raise ValueError(
                    f"there is no function {name}(); "
                    + (f"use {instead}. " if instead else "")
                    + f"Allowed: {', '.join(sorted(_FUNCTIONS))}"
                )
            if node.keywords:
                raise ValueError("functions take positional arguments only")
        elif not isinstance(
            node,
            ast.BinOp
            | ast.UnaryOp
            | ast.Constant
            | ast.Load
            | ast.operator
            | ast.unaryop
            | ast.Compare
            | ast.cmpop
            | ast.BoolOp
            | ast.boolop,
        ):
            if isinstance(node, ast.IfExp):
                raise ValueError("use if_else(test, yes, no) instead of 'yes if test else no'")
            raise ValueError(
                f"{type(node).__name__} is not allowed in an expression; use + - * /, "
                "parentheses, numbers, column names and the listed functions"
            )
        if isinstance(node, ast.BinOp) and type(node.op) not in _BINARY:
            if isinstance(node.op, ast.BitAnd | ast.BitOr):
                raise ValueError("use and / or instead of & / |")
            raise ValueError("only + - * / are allowed between values")
        if isinstance(node, ast.UnaryOp) and not isinstance(node.op, ast.USub | ast.UAdd | ast.Not):
            raise ValueError("only a leading minus or not is allowed")
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise ValueError("compare two values at a time: (a < b) and (b < c)")
            if type(node.ops[0]) not in _COMPARE:
                raise ValueError(_comparison_hint(node.ops[0]))
    missing = sorted({c for c in names.values() if c not in known})
    if missing:
        raise ValueError(
            f"unknown column(s) {missing} in the expression; the table has: "
            f"{', '.join(known[:40])}{' …' if len(known) > 40 else ''}"
        )
    return _Expr(tree=tree, names=names)


#: Names agents reach for, and what to write instead.
_FUNCTION_ALIASES: Final[dict[str, str]] = {
    "isnull": "is_null(x)",
    "isna": "is_null(x)",
    "is_na": "is_null(x)",
    "notnull": "not is_null(x)",
    "notna": "not is_null(x)",
    "not_null": "not is_null(x)",
    "is_not_null": "not is_null(x)",
    "if": "if_else(test, yes, no)",
    "iif": "if_else(test, yes, no)",
    "ifelse": "if_else(test, yes, no)",
    "where": "if_else(test, yes, no)",
    "case": "if_else(test, yes, if_else(test2, yes2, no))",
    "ifnull": "coalesce(x, fallback)",
    "nvl": "coalesce(x, fallback)",
    "fillna": "coalesce(x, fallback)",
    "int": "number(x) (round(number(x), 0) for whole numbers)",
    "float": "number(x)",
    "to_number": "number(x)",
    "str": "text(x)",
    "string": "text(x)",
    "trim": "strip(x)",
    "substring": "substr(x, start, length)",
    "regexp_extract": "extract(x, 'regex with one (group)')",
    "regexp_replace": "replace(x, old, new) (plain text, not a pattern)",
    "includes": "contains(x, 'text')",
    "instr": "contains(x, 'text')",
    "str_contains": "contains(x, 'text')",
    "like": "contains(x, 'text') (plain text, no % or _ wildcards)",
    "regexp_like": "not is_null(extract(x, 'regex'))",
    "zfill": "lpad(x, width, '0')",
    "pad": "lpad(x, width, char)",
    "len": "the length is not available; filter or extract instead",
    "datediff": "days_between(start, end)",
    "date_diff": "days_between(start, end)",
    "to_date": "parse_date(x[, format])",
    "date": "parse_date(x[, format])",
    "todate": "parse_date(x[, format])",
    "dateadd": "add_days(date, n)",
    "date_add": "add_days(date, n)",
}


class _Literals(ast.NodeTransformer):
    """Bare null / true / false (any case) as values, unless a column has that name."""

    _VALUES: Final[dict[str, bool | None]] = {
        "null": None,
        "none": None,
        "true": True,
        "false": False,
    }

    def __init__(self, columns: set[str]) -> None:
        self.columns = columns

    def visit_Name(self, node: ast.Name) -> ast.AST:
        key = node.id.lower()
        if key in self._VALUES and node.id not in self.columns:
            return ast.copy_location(ast.Constant(self._VALUES[key]), node)
        return node


#: ``=`` not part of ``== != <= >=``.
_SINGLE_EQUALS = re.compile(r"(?<![=!<>])=(?!=)")
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")


def _spelling_hint(source: str, text: str) -> None:
    """Refuse SQL / C spellings with the expression's own spelling of the fix."""
    bare = _QUOTED.sub("''", source)
    hints = (
        (re.compile(r"\bis\s+not\s+null\b", re.I), "use not is_null(x) instead of 'x is not null'"),
        (re.compile(r"\bis\s+null\b", re.I), "use is_null(x) instead of 'x is null'"),
        (re.compile(r"<>"), "use != instead of <>"),
        (re.compile(r"&&"), "use and instead of &&"),
        (re.compile(r"\|\|"), "use or instead of ||"),
        (re.compile(r"!(?!=)"), "use not x instead of !x"),
        (_SINGLE_EQUALS, "use == instead of = to compare"),
        (re.compile(r"\bcase\s+when\b", re.I), "use if_else(test, yes, no) instead of CASE WHEN"),
        (re.compile(r"\bif\s*\("), "use if_else(test, yes, no) instead of if(...)"),
    )
    for pattern, hint in hints:
        if pattern.search(bare):
            raise ValueError(f"cannot read the expression {text!r}: {hint}")


def _comparison_hint(op: ast.cmpop) -> str:
    if isinstance(op, ast.Is | ast.IsNot):
        return "use is_null(x) or not is_null(x) instead of 'is' / 'is not'"
    if isinstance(op, ast.In | ast.NotIn):
        return (
            "use (x == 'a') or (x == 'b') instead of 'in' in an expression; a filter step "
            "has op 'in' with a list value"
        )
    return "comparisons allowed: == != < <= > >="


def _is_called(tree: ast.expr, name: ast.Name) -> bool:
    return any(isinstance(n, ast.Call) and n.func is name for n in ast.walk(tree))


#: ``1,5`` or ``0,125`` (a decimal comma); ``1,234`` could be a thousands
#: separator and stays unread.
_DECIMAL_COMMA = re.compile(r"^\s*[-+]?(?:0,\d+|\d+,(?:\d{1,2}|\d{4,}))\s*$")


def _numeric(series: pd.Series) -> pd.Series:
    """The series as numbers (``1,5`` with a decimal comma too); the rest becomes empty."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return cast("pd.Series", pd.to_numeric(series, errors="coerce"))
    text = series.astype("string")
    comma = text.str.match(_DECIMAL_COMMA).fillna(False).astype(bool)
    if bool(comma.any()):
        text = text.where(~comma, text.str.replace(",", ".", regex=False))
    return cast("pd.Series", pd.to_numeric(text, errors="coerce"))


def _num(value: Any) -> pd.Series | float:
    if isinstance(value, pd.Series):
        return _numeric(value)
    if isinstance(value, str) and _DECIMAL_COMMA.match(value):
        value = value.replace(",", ".")
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _text_of(value: Any) -> str:
    """One value as text; a whole number stored as a float reads ``7``, not ``7.0``."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _txt(value: Any) -> pd.Series | str:
    if isinstance(value, pd.Series):
        series: pd.Series = value
        # object dtype: on a nullable numeric column, where() would cast the text back.
        return pd.Series(
            [None if pd.isna(v) else _text_of(v) for v in series.tolist()],
            index=series.index,
            dtype=object,
        )
    return "" if value is None else _text_of(value)


def _fn_substr(value: Any, start: Any, length: Any = None) -> Any:
    s, b = _txt(value), int(start)
    end = None if length is None else b + int(length)
    return s.str.slice(b, end) if isinstance(s, pd.Series) else s[b:end]


def _fn_split(value: Any, sep: Any, index: Any) -> Any:
    s, i = _txt(value), int(index)
    if isinstance(s, pd.Series):
        return s.str.split(str(sep)).str[i]
    parts = s.split(str(sep))
    return parts[i] if -len(parts) <= i < len(parts) else None


def _fn_extract(value: Any, pattern: Any) -> Any:
    """The first match of *pattern*: its one (group), or the whole match without one."""
    s, rx = _txt(value), re.compile(str(pattern))
    if rx.groups == 0:
        rx = re.compile(f"({rx.pattern})")
    if rx.groups != 1:
        raise ValueError(
            "extract takes a regular expression with at most one (group); make the other "
            "groups non-capturing: (?:...)"
        )
    if isinstance(s, pd.Series):
        return s.str.extract(rx, expand=False)
    found = rx.search(s)
    return found.group(1) if found else None


def _fn_replace(value: Any, old: Any, new: Any) -> Any:
    """*value* with every *old* (plain text, not a pattern) replaced by *new*."""
    s = _txt(value)
    if isinstance(s, pd.Series):
        return s.str.replace(str(old), str(new), regex=False)
    return s.replace(str(old), str(new))


def _fn_contains(value: Any, part: Any) -> Any:
    """Whether *value* holds *part* (plain text, not a pattern; case-sensitive); empty → false."""
    s = _txt(value)
    if isinstance(part, pd.Series):
        parts = cast("pd.Series", _txt(part))
        texts = s if isinstance(s, pd.Series) else pd.Series([s] * len(parts), index=parts.index)
        return pd.Series(
            [
                t is not None and p is not None and str(p) in str(t)
                for t, p in zip(texts.tolist(), parts.tolist(), strict=True)
            ],
            index=parts.index,
            dtype=bool,
        )
    if isinstance(s, pd.Series):
        found = s.astype("string").str.contains(str(part), regex=False)
        return found.fillna(False).astype(bool)
    return not _fn_is_null(value) and str(part) in s


def _fn_lpad(value: Any, width: Any, char: Any = " ") -> Any:
    """*value* padded on the left with *char* to *width* characters (``lpad(7, 2, '0')`` → 07)."""
    fill = str(char)
    if len(fill) != 1:
        raise ValueError("lpad(text, width, char) pads with one character, e.g. '0'")
    s = _txt(value)
    if isinstance(s, pd.Series):
        return s.str.pad(int(width), side="left", fillchar=fill)
    return s.rjust(int(width), fill)


def _fn_minmax(func: str) -> Callable[..., Any]:
    def run(*values: Any) -> Any:
        cols = [_num(v) for v in values]
        frame = pd.concat([c if isinstance(c, pd.Series) else pd.Series([c]) for c in cols], axis=1)
        out = frame.min(axis=1) if func == "min" else frame.max(axis=1)
        return out if any(isinstance(c, pd.Series) for c in cols) else float(out.iloc[0])

    return run


def _fn_coalesce(*values: Any) -> Any:
    result: Any = values[0]
    for v in values[1:]:
        if isinstance(result, pd.Series):
            current: pd.Series = result
            result = current.where(current.notna(), v)
        elif result is None or (isinstance(result, float) and math.isnan(result)):
            result = v
    return result


def _fn_concat(*values: Any) -> Any:
    parts = [_txt(v) for v in values]
    out: Any = parts[0]
    for p in parts[1:]:
        out = out + p
    return out


def _fn_log(value: Any) -> Any:
    v = _num(value)
    if isinstance(v, pd.Series):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(v.where(v > 0))
    return math.log(v) if v > 0 else math.nan


def _fn_sqrt(value: Any) -> Any:
    v = _num(value)
    if isinstance(v, pd.Series):
        return np.sqrt(v.where(v >= 0))
    return math.sqrt(v) if v >= 0 else math.nan


def _fn_abs(value: Any) -> Any:
    v = _num(value)
    return v.abs() if isinstance(v, pd.Series) else abs(v)


def _fn_round(value: Any, digits: Any = 0) -> Any:
    v = _num(value)
    return v.round(int(digits)) if isinstance(v, pd.Series) else round(v, int(digits))


def _dates(value: Any, fmt: Any = None) -> Any:
    """Dates from text, numbers or dates; anything unreadable becomes empty (NaT)."""
    fmt_text = None if fmt is None else str(fmt)
    if isinstance(value, pd.Series):
        if pd.api.types.is_datetime64_any_dtype(value):
            return value
        return parse_dates(value, fmt_text)
    if isinstance(value, pd.Timestamp):
        return value
    return parse_dates(pd.Series([value]), fmt_text).iloc[0]


def _fn_parse_date(value: Any, fmt: Any = None) -> Any:
    return _dates(value, fmt)


def _fn_days_between(start: Any, end: Any) -> Any:
    """Days from *start* to *end* (negative when end is earlier); empty when either is."""
    delta = _dates(end) - _dates(start)
    if isinstance(delta, pd.Series):
        return delta.dt.total_seconds() / 86400.0
    return math.nan if pd.isna(delta) else delta.total_seconds() / 86400.0


def _fn_add_days(value: Any, days: Any) -> Any:
    offset = pd.to_timedelta(_num(days), unit="D")
    return _dates(value) + offset


def _fn_year(value: Any) -> Any:
    dates = _dates(value)
    if isinstance(dates, pd.Series):
        return dates.dt.year.astype("float")
    return math.nan if pd.isna(dates) else float(dates.year)


def _text_fn(method: str) -> Callable[[Any], Any]:
    def run(value: Any) -> Any:
        v = _txt(value)
        if isinstance(v, pd.Series):
            return getattr(v.str, method)()
        return getattr(v, method)()

    return run


_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": _fn_abs,
    "log": _fn_log,
    "sqrt": _fn_sqrt,
    "round": _fn_round,
    "min": _fn_minmax("min"),
    "max": _fn_minmax("max"),
    "coalesce": _fn_coalesce,
    "substr": _fn_substr,
    "split": _fn_split,
    "lower": _text_fn("lower"),
    "upper": _text_fn("upper"),
    "strip": _text_fn("strip"),
    "extract": _fn_extract,
    "concat": _fn_concat,
    "replace": _fn_replace,
    "lpad": _fn_lpad,
    "contains": _fn_contains,
    "number": _num,
    "text": _txt,
    "if_else": _fn_if_else,
    "is_null": _fn_is_null,
    "parse_date": _fn_parse_date,
    "days_between": _fn_days_between,
    "add_days": _fn_add_days,
    "year": _fn_year,
}


def evaluate(expr: _Expr, frame: pd.DataFrame) -> tuple[pd.Series, int]:
    """Evaluate a parsed expression on *frame*; also count divisions by zero (→ empty)."""
    zero_div = 0

    def walk(node: ast.expr) -> Any:
        nonlocal zero_div
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return frame[expr.names[node.id]]
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return _fn_not(walk(node.operand))
            value = _num(walk(node.operand))
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Compare):
            return _compare(type(node.ops[0]), walk(node.left), walk(node.comparators[0]))
        if isinstance(node, ast.BoolOp):
            values = [walk(v) for v in node.values]
            result = _truth(values[0])
            for v in values[1:]:
                result = (
                    (result & _truth(v)) if isinstance(node.op, ast.And) else (result | _truth(v))
                )
            return result
        if isinstance(node, ast.BinOp):
            left, right = _num(walk(node.left)), _num(walk(node.right))
            if isinstance(node.op, ast.Div):
                if isinstance(right, pd.Series):
                    zero_div += int((right == 0).sum())
                    right = right.where(right != 0)
                elif right == 0:
                    zero_div += len(frame)
                    right = math.nan
            with np.errstate(divide="ignore", invalid="ignore"):
                return _BINARY[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return _FUNCTIONS[node.func.id](*[walk(a) for a in node.args])
        raise ValueError(f"unsupported expression part: {ast.dump(node)}")

    value = walk(expr.tree)
    if isinstance(value, pd.Series):
        return value, zero_div
    return pd.Series([value] * len(frame), index=frame.index), zero_div


# ── conditions (filter, aggregate where) ────────────────────────────────────────

_OPS = (
    "==",
    "!=",
    ">",
    ">=",
    "<",
    "<=",
    "in",
    "not_in",
    "between",
    "contains",
    "is_null",
    "not_null",
)


def _comparable(series: pd.Series, value: Any) -> pd.Series:
    """Compare numbers as numbers when the value is a number, else as text."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return series
    return _numeric(series)


def condition_mask(frame: pd.DataFrame, cond: Mapping[str, Any]) -> pd.Series:
    """Rows meeting one ``{"column", "op", "value"}`` condition (missing values never match).

    Raises:
        ValueError: Unknown column or operator, or a value of the wrong shape.
    """
    column = str(cond.get("column", ""))
    op = str(cond.get("op", "=="))
    if column not in frame.columns:
        raise ValueError(
            f"unknown column {column!r}; the table has: {', '.join(map(str, frame.columns[:40]))}"
        )
    if op not in _OPS:
        raise ValueError(f"operator {op!r} is not one of {', '.join(_OPS)}")
    series = cast("pd.Series", frame[column])
    value = cond.get("value")
    other_column = cond.get("value_column")
    if other_column is not None:
        return _columns_compared(frame, column, op, str(other_column))
    if op == "is_null":
        return series.isna()
    if op == "not_null":
        return series.notna()
    if op in {"in", "not_in"}:
        if not isinstance(value, list):
            raise ValueError(f"{op} needs a list value")
        values = cast("list[Any]", value)
        numeric = all(isinstance(v, int | float) and not isinstance(v, bool) for v in values)
        base = _numeric(series) if numeric else series.astype("string")
        wanted: list[Any] = values if numeric else [str(v) for v in values]
        hit = base.isin(pd.Series(wanted)).fillna(False).astype(bool)
        return hit if op == "in" else (~hit & series.notna())
    if op == "between":
        if not (isinstance(value, list) and len(cast("list[Any]", value)) == 2):
            raise ValueError("between needs [low, high]")
        low, high = cast("list[Any]", value)
        num = _numeric(series)
        inside = num.ge(float(low)) & num.le(float(high))
        return inside.fillna(False).astype(bool)
    if op == "contains":
        return (
            series.astype("string").str.contains(str(value), regex=False).fillna(False).astype(bool)
        )
    base = _comparable(series, value)
    cmp: dict[str, Callable[[Any, Any], Any]] = {
        "==": operator.eq,
        "!=": operator.ne,
        ">": operator.gt,
        ">=": operator.ge,
        "<": operator.lt,
        "<=": operator.le,
    }
    if base is series and op not in {"==", "!="}:
        if isinstance(value, str) and value in frame.columns:
            raise ValueError(
                f"{value!r} is a column; value is a literal. To compare two columns use "
                f'"value_column": "{value}" instead of "value"'
            )
        when = _all_dates(series)
        if when is not None and isinstance(value, str):
            moment = _all_dates(pd.Series([value]))
            if moment is not None:
                hit = cmp[op](when, moment.iloc[0])
                return cast("pd.Series", hit).fillna(False).astype(bool) & when.notna()
        base = _numeric(series)
        try:
            value = float(cast("str | float", value))
        except (TypeError, ValueError):
            raise ValueError(
                f"{op} compares numbers or dates; {value!r} is neither (a date like "
                "'2015-01-31' works on a date column; for another column use value_column)"
            ) from None
    if base is series:
        result = cmp[op](series.astype("string"), str(value))
    else:
        result = cmp[op](base, value)
    out = cast("pd.Series", result).fillna(False).astype(bool)
    return out & series.notna()


#: A value that may be a date: digits with - . / separators (2015-01-31, 31.01.2015).
_DATE_LIKE = re.compile(r"^\s*\d{1,4}[-./]\d{1,2}[-./]\d{1,4}(?:[ T][\d:.]+)?\s*$")


def _all_dates(series: pd.Series) -> pd.Series | None:
    """*series* as dates when every filled value is one, else None."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series):
        return None
    filled = series.notna() & (series.astype("string").str.strip() != "")
    looks = cast("pd.Series", series[filled]).astype("string").str.match(_DATE_LIKE)
    if not bool(filled.any()) or not bool(looks.fillna(False).all()):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            dates = parse_dates(series)
    except ValueError:
        return None
    if not bool(filled.any()) or bool((dates.isna() & filled).any()):
        return None
    return dates


def _columns_compared(frame: pd.DataFrame, column: str, op: str, other: str) -> pd.Series:
    """Rows where *column* *op* *other* (dates, numbers, or text for == !=)."""
    if other not in frame.columns:
        raise ValueError(
            f"unknown value_column {other!r}; the table has: "
            f"{', '.join(map(str, frame.columns[:40]))}"
        )
    if op not in {"==", "!=", ">", ">=", "<", "<="}:
        raise ValueError(f"value_column works with == != > >= < <=, not {op!r}")
    left, right = cast("pd.Series", frame[column]), cast("pd.Series", frame[other])
    a, b = _all_dates(left), _all_dates(right)
    if a is None or b is None:
        a, b = _numeric(left), _numeric(right)
        if op not in {"==", "!="} and (
            bool((a.isna() & left.notna()).any()) or bool((b.isna() & right.notna()).any())
        ):
            raise ValueError(
                f"{op} compares numbers or dates; {column!r} and {other!r} are not both "
                "numbers or both dates (parse_date them first)"
            )
        if op in {"==", "!="} and (bool(a.isna().all()) or bool(b.isna().all())):
            a, b = left.astype("string"), right.astype("string")
    ops: dict[str, Callable[[Any, Any], Any]] = {
        "==": operator.eq,
        "!=": operator.ne,
        ">": operator.gt,
        ">=": operator.ge,
        "<": operator.lt,
        "<=": operator.le,
    }
    hit = cast("pd.Series", ops[op](a, b)).fillna(False).astype(bool)
    return hit & left.notna() & right.notna()


def conditions_mask(frame: pd.DataFrame, conds: Any) -> pd.Series:
    """Rows meeting every condition in a list (or the single condition given)."""
    items: list[Mapping[str, Any]] = [conds] if isinstance(conds, Mapping) else list(conds)
    mask = pd.Series(True, index=frame.index)
    for cond in items:
        mask &= condition_mask(frame, cond)
    return mask


# ── steps ───────────────────────────────────────────────────────────────────────

STEP_OPS = (
    "filter",
    "select",
    "drop",
    "rename",
    "derive",
    "pivot",
    "aggregate",
    "join",
    "concat",
    "sort",
    "distinct",
)
_AGG_FUNCS = (
    "count",
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "any",
    "all",
    "first",
    "last",
    "nunique",
)


def _need_columns(frame: pd.DataFrame, columns: Iterable[str], where: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(
            f"{where}: unknown column(s) {missing}; the table has: "
            f"{', '.join(map(str, frame.columns[:40]))}{' …' if len(frame.columns) > 40 else ''}"
        )


def _as_list(value: Any, name: str) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and value:
        return [str(v) for v in cast("list[Any]", value)]
    raise ValueError(f"{name} must be a column name or a non-empty list of names")


def _step_pivot(frame: pd.DataFrame, step: Mapping[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    index = _as_list(step.get("index"), "pivot.index")
    columns = _as_list(step.get("columns"), "pivot.columns")
    values = _as_list(step.get("values"), "pivot.values")
    _need_columns(frame, [*index, *columns, *values], "pivot")
    agg = step.get("aggregate")
    sep = str(step.get("separator", "_"))
    notes: list[str] = []
    dup = frame.duplicated(subset=[*index, *columns], keep=False)
    if dup.any() and agg is None:
        example = frame.loc[dup, [*index, *columns]].head(3).to_dict(orient="records")
        raise ValueError(
            f"pivot: {int(dup.sum())} rows share the same {index + columns} (e.g. {example}); "
            "filter them first or pass aggregate (e.g. 'first', 'mean', 'sum')"
        )
    if agg is not None and str(agg) not in _AGG_FUNCS:
        raise ValueError(f"pivot.aggregate {agg!r} is not one of {', '.join(_AGG_FUNCS)}")
    # groupby + unstack, not pivot_table(dropna=False): with several index columns that
    # builds every combination of their values (patient x group) and invents rows.
    grouped = frame.groupby([*index, *columns], dropna=False, sort=True, observed=True)[values]
    wide = grouped.agg(str(agg or "first")).unstack(columns)
    if len(values) == 1 and not isinstance(wide.columns, pd.MultiIndex):
        wide.columns = pd.MultiIndex.from_tuples([(values[0], c) for c in wide.columns])
    if dup.any():
        notes.append(f"{int(dup.sum())} rows shared a cell and were combined with {agg}")
    flat: list[str] = []
    for col in wide.columns:
        parts = [str(p) for p in (col if isinstance(col, tuple) else (col,))]
        if len(values) == 1:
            parts = parts[1:] if len(parts) > 1 else parts
        flat.append(sep.join(parts))
    wide.columns = flat
    return wide.reset_index(), notes


def _step_aggregate(frame: pd.DataFrame, step: Mapping[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    by = _as_list(step.get("by"), "aggregate.by")
    _need_columns(frame, by, "aggregate")
    specs = step.get("values")
    if not isinstance(specs, Mapping) or not specs:
        raise ValueError(
            "aggregate.values must map each new column to {func, column?, where?}, e.g. "
            '{"IDH1_mutated": {"func": "any", "where": '
            '{"column": "Hugo_Symbol", "op": "==", "value": "IDH1"}}}'
        )
    groups = frame.groupby(by, dropna=False, sort=True)
    out = groups.size().to_frame("__rows").reset_index()
    notes: list[str] = []
    for name, spec_any in cast("Mapping[str, Any]", specs).items():
        spec = (
            cast("Mapping[str, Any]", spec_any)
            if isinstance(spec_any, Mapping)
            else {"func": spec_any}
        )
        func = str(spec.get("func", ""))
        if func not in _AGG_FUNCS:
            raise ValueError(
                f"aggregate {name!r}: func {func!r} is not one of {', '.join(_AGG_FUNCS)}"
            )
        column = spec.get("column")
        where = spec.get("where")
        mask = conditions_mask(frame, where) if where else pd.Series(True, index=frame.index)
        if column is None:
            if func not in {"count", "any", "all"}:
                raise ValueError(f"aggregate {name!r}: {func} needs a column")
            flags = frame[by].assign(__hit=mask)
            grouped = flags.groupby(by, dropna=False, sort=True)["__hit"]
            series = {"count": grouped.sum, "any": grouped.any, "all": grouped.all}[func]()
            series = series.astype(int) if func == "count" else series
        else:
            _need_columns(frame, [str(column)], f"aggregate {name!r}")
            sub = frame.loc[mask, [*by, str(column)]]
            values = sub[str(column)]
            dates = (
                _all_dates(cast("pd.Series", values))
                if func in {"min", "max"} and not pd.api.types.is_numeric_dtype(values)
                else None
            )
            if dates is not None:
                # Earliest / latest date stays a date (not nanoseconds since 1970).
                values = dates
            elif func in {"sum", "mean", "median", "min", "max"}:
                values = pd.to_numeric(values, errors="coerce")
            sub = sub.assign(**{str(column): values})
            series = getattr(sub.groupby(by, dropna=False, sort=True)[str(column)], func)()
        out = out.merge(series.to_frame(str(name)).reset_index(), on=by, how="left")
        if func in {"count"}:
            out[str(name)] = out[str(name)].fillna(0).astype(int)
        if func in {"any"}:
            out[str(name)] = out[str(name)].fillna(False).astype(bool)
    out = out.rename(columns={"__rows": str(step.get("rows_column", "n_rows"))})
    if step.get("rows_column") is False:
        out = out.drop(columns=["n_rows"], errors="ignore")
    return out, notes


def _reduce_by_key(other: pd.DataFrame, keys: list[str], spec: Any) -> tuple[pd.DataFrame, str]:
    """One row per key of the table being joined: its first/last row, or aggregates.

    Raises:
        ValueError: *spec* is neither "first"/"last" nor a mapping of aggregates.
    """
    rows = len(other)
    if isinstance(spec, str) and spec in {"first", "last"}:
        reduced = other.drop_duplicates(subset=keys, keep=cast("Literal['first', 'last']", spec))
        how = f"its {spec} row per key"
    elif isinstance(spec, Mapping) and spec:
        reduced, _ = _step_aggregate(other, {"by": keys, "values": spec, "rows_column": False})
        how = "aggregates per key (" + ", ".join(map(str, cast("Mapping[str, Any]", spec))) + ")"
    else:
        raise ValueError(
            'join.reduce must be "first", "last", or a mapping like aggregate.values, e.g. '
            '{"age": {"func": "first", "column": "age_at_index"}}'
        )
    return reduced.reset_index(drop=True), (
        f"the joined table was reduced from {rows} to {len(reduced)} row(s), {how}"
    )


def _step_join(
    frame: pd.DataFrame,
    step: Mapping[str, Any],
    read: Callable[..., tuple[pd.DataFrame, list[dict[str, Any]], list[str]]],
) -> tuple[pd.DataFrame, list[str], list[dict[str, Any]]]:
    table = step.get("table")
    if not table:
        raise ValueError("join needs table: a path or glob of the table to join")
    other, records, warnings = read(
        table,
        fmt=str(step.get("format", "auto")),
        header_row=int(step.get("header_row", 0)),
        sheet=step.get("sheet"),
        record_path=step.get("record_path"),
    )
    other.columns = [str(c) for c in other.columns]
    notes = list(warnings)
    table_steps = step.get("steps")
    if table_steps:
        # Steps on the joined table first (derive its key, filter, aggregate …).
        if not isinstance(table_steps, list):
            raise ValueError("join.steps must be a list of steps for the joined table")
        if any(
            isinstance(t, Mapping) and t.get("op") == "join" for t in cast("list[Any]", table_steps)
        ):
            raise ValueError("join.steps cannot contain another join")
        sub = apply_steps(other, cast("list[Mapping[str, Any]]", table_steps), read=read)
        other = sub.frame
        notes.extend(f"joined table: {w}" for w in sub.warnings)
        records = [*records, *sub.inputs]
    on = step.get("on")
    left_on = _as_list(step.get("left_on") or on, "join.left_on/on")
    right_on = _as_list(step.get("right_on") or on, "join.right_on/on")
    if len(left_on) != len(right_on):
        raise ValueError("join: left_on and right_on need the same number of columns")
    for table_frame, names, side in (
        (frame, left_on, "this table"),
        (other, right_on, "other table"),
    ):
        try:
            _need_columns(table_frame, names, f"join ({side})")
        except ValueError as exc:
            if on is None or step.get("left_on") or step.get("right_on"):
                raise
            raise ValueError(
                f"{exc}. 'on' needs the same key column name in both tables. When the key "
                "is named differently, give left_on (this table's column) and right_on (the "
                "joined table's column) instead of on, e.g. "
                "{'left_on': 'subject', 'right_on': 'Patient'}."
            ) from exc
    how_text = str(step.get("how", "left"))
    hows: dict[str, Literal["left", "inner", "outer", "right"]] = {
        "left": "left",
        "inner": "inner",
        "outer": "outer",
        "right": "right",
    }
    if how_text not in hows:
        raise ValueError("join.how must be left, inner, outer or right")
    how = hows[how_text]
    keep: list[str] = []
    if step.get("columns"):
        keep = _as_list(step.get("columns"), "join.columns")
        _need_columns(other, keep, "join.columns")
    reduce_spec = step.get("reduce")
    date = step.get("date")
    left_date = step.get("left_date") or date
    right_date = step.get("right_date") or date
    if left_date or right_date:
        if reduce_spec is not None:
            raise ValueError("a date join picks one row per key and date; leave out reduce")
        if how not in {"left", "inner"}:
            raise ValueError("a date join keeps this table's rows: how must be left or inner")
        if not (left_date and right_date):
            raise ValueError("a date join needs date (both tables) or left_date and right_date")
        if keep:
            other = other[list(dict.fromkeys([*right_on, str(right_date), *keep]))]
        within = step.get("within_days")
        result = match_by_date(
            frame,
            cast("pd.DataFrame", other),
            left_on=left_on,
            right_on=right_on,
            left_date=str(left_date),
            right_date=str(right_date),
            direction=str(step.get("direction", "nearest")),
            within=None if within is None else float(within),
            same_day=bool(step.get("same_day", True)),
            axis=str(step.get("axis", "auto")),
            date_format=step.get("date_format"),
            suffix=str(step.get("suffix", "_joined")),
            distance_column=step.get("distance_column"),
            keep_unmatched=how == "left",
        )
        notes.extend(result.notes)
        return result.frame, notes, records
    if keep:
        other = other[list(dict.fromkeys([*right_on, *keep]))]
    if reduce_spec is not None:
        other, note = _reduce_by_key(cast("pd.DataFrame", other), right_on, reduce_spec)
        notes.append(note)
    left_keys = frame[left_on].astype("string")
    right_keys = other[right_on].astype("string")
    left_view = frame.assign(**{f"__k{i}": left_keys[c] for i, c in enumerate(left_on)})
    right_view = other.assign(**{f"__k{i}": right_keys[c] for i, c in enumerate(right_on)})
    keys = [f"__k{i}" for i in range(len(left_on))]
    dups = int(right_view.duplicated(subset=keys).sum())
    if dups:
        notes.append(
            f"the joined table has {dups} repeated key(s) in {right_on}; matching rows were "
            "repeated. If each key should appear once, add reduce to this join step "
            '("first", "last", or {"new_column": {"func": ..., "column": ...}}).'
        )
    suffix = str(step.get("suffix", "_joined"))
    # Right columns named like left ones get the suffix, numbered when an earlier
    # join already used it ("Patient_joined_2"): duplicate names break later steps.
    taken = set(map(str, left_view.columns))
    clash = {
        c: unique_name(f"{c}{suffix}", taken)
        for c in map(str, other.columns)
        if c in taken and c not in keys
    }
    right_view = right_view.rename(columns=clash)
    merged = left_view.merge(right_view, on=keys, how=how, indicator=True)
    unmatched = int((merged["_merge"] == "left_only").sum())
    if unmatched and how in {"left", "outer"}:
        notes.append(f"{unmatched} row(s) of this table found no match in the joined table")
    merged = merged.drop(columns=[*keys, "_merge"])
    if left_on == right_on:
        merged = merged.drop(columns=[clash[c] for c in right_on if c in clash])
    return merged, notes, records


def apply_steps(
    frame: pd.DataFrame,
    steps: list[Mapping[str, Any]],
    *,
    read: Callable[..., tuple[pd.DataFrame, list[dict[str, Any]], list[str]]] = read_inputs,
) -> TransformRun:
    """Apply *steps* in order; record rows/columns before and after each one.

    Raises:
        ValueError: A step is malformed; the message names the step number.
    """
    run = TransformRun(frame=frame)
    # Columns an earlier step removed, and which step: named when a later step asks for one.
    dropped: dict[str, str] = {}
    for number, step in enumerate(steps, 1):
        if not isinstance(cast("object", step), Mapping):
            raise ValueError(f"step {number} must be an object with an 'op'")
        op = str(step.get("op", ""))
        if op not in STEP_OPS:
            raise ValueError(f"step {number}: op {op!r} is not one of {', '.join(STEP_OPS)}")
        before = (len(run.frame), len(run.frame.columns))
        notes: list[str] = []
        try:
            current: pd.DataFrame = run.frame
            if op == "filter":
                conds = step.get("where", step)
                if isinstance(conds, Mapping) and "column" not in conds:
                    raise ValueError("filter needs where: a condition or a list of conditions")
                current = current.loc[conditions_mask(current, conds)].reset_index(drop=True)
            elif op == "select":
                cols = _as_list(step.get("columns"), "select.columns")
                _need_columns(current, cols, "select")
                current = current.loc[:, cols]
            elif op == "drop":
                cols = _as_list(step.get("columns"), "drop.columns")
                _need_columns(current, cols, "drop")
                current = current.drop(columns=cols)
            elif op == "rename":
                mapping = step.get("columns")
                if not isinstance(mapping, Mapping) or not mapping:
                    raise ValueError("rename.columns must map old names to new names")
                ren = {str(k): str(v) for k, v in cast("Mapping[str, Any]", mapping).items()}
                _need_columns(current, ren, "rename")
                current = current.rename(columns=ren)
            elif op == "derive":
                name = str(step.get("column") or "")
                text = str(step.get("expression") or "")
                if not name or not text:
                    raise ValueError("derive needs column (the new name) and expression")
                expr = parse_expression(text, map(str, current.columns))
                value, zero_div = evaluate(expr, current)
                current = current.assign(**{name: value.values})
                if zero_div:
                    notes.append(
                        f"{zero_div} division(s) by zero left {name!r} empty in those rows"
                    )
                empty = int(current[name].isna().sum())
                if empty:
                    notes.append(f"{empty} row(s) have no value for {name!r}")
            elif op == "pivot":
                current, notes = _step_pivot(current, step)
            elif op == "aggregate":
                current, notes = _step_aggregate(current, step)
            elif op == "join":
                current, notes, records = _step_join(current, step, read)
                run.inputs.extend({**r, "role": f"join (step {number})"} for r in records)
            elif op == "concat":
                other, records, warnings = read(
                    step.get("tables") or [], fmt=str(step.get("format", "auto"))
                )
                current = pd.concat([current, other], ignore_index=True, sort=False)
                notes.extend(warnings)
                run.inputs.extend({**r, "role": f"concat (step {number})"} for r in records)
            elif op == "sort":
                cols = _as_list(step.get("by"), "sort.by")
                _need_columns(current, cols, "sort")
                current = current.sort_values(
                    cols, ascending=bool(step.get("ascending", True)), kind="stable"
                ).reset_index(drop=True)
            elif op == "distinct":
                cols = (
                    _as_list(step["columns"], "distinct.columns") if step.get("columns") else None
                )
                if cols:
                    _need_columns(current, cols, "distinct")
                current = current.drop_duplicates(subset=cols).reset_index(drop=True)
            for name in set(map(str, run.frame.columns)) - set(map(str, current.columns)):
                dropped[name] = f"step {number} ({op})"
            for name in map(str, current.columns):
                dropped.pop(name, None)
            run.frame = current
        except (ValueError, KeyError, TypeError) as exc:
            text = str(exc)
            hints = [f"{c!r} was removed by {by}" for c, by in dropped.items() if repr(c) in text]
            if hints:
                text += (
                    "; " + "; ".join(hints) + ": keep it in that step (e.g. add it to select) "
                    "or move this step before it"
                )
            raise ValueError(f"step {number} ({op}): {text}") from None
        after = (len(run.frame), len(run.frame.columns))
        run.steps.append(
            {
                "step": number,
                "op": op,
                "spec": dict(step),
                "rows_before": before[0],
                "rows_after": after[0],
                "columns_after": after[1],
                "notes": notes,
            }
        )
        run.warnings.extend(f"step {number} ({op}): {n}" for n in notes)
    return run
