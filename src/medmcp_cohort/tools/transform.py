"""Tool: reshape tables with named steps instead of a script."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from medmcp_cohort.tools import _files
from medmcp_cohort.tools.notice import NoticeField, announce
from medmcp_cohort.tools.workspace import check_output_inside, data_folder_warning

if TYPE_CHECKING:
    import pandas as pd


class TransformResult(NoticeField):
    """Result of a table transform.

    Attributes:
        output_path: The written ``.csv``.
        log_path: The JSON record next to it: inputs (with SHA-256), every step,
            rows before and after each step.
        sidecar_path: The ``.json`` sidecar of the CSV (MedMCP's provenance
            keys; the log holds the detail).
        rows: Rows in the result.
        columns: Column names of the result (the first 60).
        n_columns: Number of columns.
        inputs: Files read (count; each one is in the log).
        steps: Per step: op, rows before and after, notes.
        tell_the_user: Short findings to say first (warnings, empty columns).
        _render: Mandatory display instructions for this result.
    """

    output_path: str
    log_path: str
    sidecar_path: str | None
    rows: int
    columns: list[str]
    n_columns: int
    inputs: int
    steps: list[dict[str, Any]]
    tell_the_user: list[str]
    _render: str


def transform_table(
    inputs: list[str],
    output_path: Path | None = None,
    steps: list[dict[str, Any]] | None = None,
    format: str = "auto",
    header_row: int = 0,
    sheet: str | None = None,
    record_path: str | None = None,
    source_columns: bool | None = None,
    overwrite: bool = False,
) -> TransformResult:
    r"""Merge, combine, reshape or pivot tables (CSV, TSV, JSON, MAF, .cfg) into one CSV.

    The table tool for anything a script would otherwise do with tables: merge
    or join tables, combine many CSV/per-patient files into one, pivot long to
    wide, compute a new column (a ratio, a difference, an ejection fraction,
    days between dates, an id cut from a longer code), filter rows, group by and
    count or summarise per patient (e.g. count mutations per patient), and pair
    rows such as two time points or two labels of one case. Use it instead of
    writing a Python, awk or bash script: stacking per-file tables
    (one ``Info.cfg`` per patient, one mutation file per sample), keeping some
    rows, turning a long table wide (one row per case and label → one row per
    case), computing a column from others (a ratio, a difference, an id taken
    from a longer code), summarising per subject (count, mean, any), and joining
    onto another table. Every step and every input file (with its SHA-256) is
    written to ``<output>.transform.json``, so the result can be checked and
    replayed. It computes no statistics: tests, models and figures are
    medmcp-stats tools on the CSV.

    Inputs are paths or glob patterns (``**`` allowed); several files are
    stacked, and each row then gets ``source_file`` (absolute path),
    ``source_name`` (file name), ``source_folder`` (its folder name, e.g. the
    patient) and ``source_stem``. Formats by suffix:
    CSV (``;`` and decimal commas too), TSV/TXT, Excel (``sheet``), JSON (a list
    of records, an object of records, or one record list inside an object;
    ``record_path`` picks a nested list, e.g. ``"training"``), JSON Lines,
    ``Key: value`` files (``.cfg``/``.ini``; one row per file), tab-separated
    files with leading ``#`` lines (``.maf``); each may be ``.gz``.
    ``format`` forces one of: csv, tsv, excel, json, jsonl, key_value,
    commented_tsv.

    Steps, applied in order (each an object with ``op``):

    - ``{"op": "filter", "where": [{"column": "gene", "op": "in", "value": ["IDH1", "TP53"]}]}``
      keeps rows meeting every condition (a list: all must hold). Ops: ``== != > >= < <= in not_in
      between contains is_null not_null``. ``value`` is a literal (a date like
      ``"2015-01-31"`` works on a date column); ``"value_column": "other"``
      compares two columns (dates as dates).
    - ``{"op": "select", "columns": [...]}``, ``{"op": "drop", "columns": [...]}``,
      ``{"op": "rename", "columns": {"old": "new"}}``.
    - ``{"op": "derive", "column": "EF", "expression": "(LV_ED - LV_ES) / LV_ED"}``
      adds a column: ``+ - * /``, parentheses, numbers, column names (in
      backticks when they hold spaces, dots or dashes: ``\`cases.submitter_id\```),
      ``null``, ``true``, ``false``, and the functions abs, round, log, sqrt,
      min, max, coalesce, number (reads ``1,5``), text, lower, upper, strip,
      substr(col, start, length), split(col, sep, index), replace(col, old,
      new), lpad(col, width, char), extract(col, "regex") (its one (group),
      or the whole match), concat(a, b, ...), contains(col, "text") (true when
      the text holds it: plain text, case-sensitive; ``contains(lower(col),
      "abc")`` ignores case, ``not is_null(extract(col, "regex"))`` tests a
      pattern); comparisons ``== != < <= > >=``
      (two dates compare as dates), ``and or not``, ``if_else(test, a, b)``,
      ``is_null(col)`` / ``not is_null(col)``, e.g. ``"high_grade":
      "number(grade) >= 3"`` or
      ``if_else(number(frame) == number(ED), "ED", "ES")``; for dates
      ``parse_date(col[, "%Y%m%d"])``, ``days_between(start, end)``,
      ``add_days(date, n)`` and ``year(date)``, e.g. follow-up in years:
      ``days_between(scan_date, last_visit) / 365.25``. A division by zero
      gives an empty value and is counted.
    - ``{"op": "pivot", "index": "case_id", "columns": ["frame", "label"], "values": "mm3"}``
      long → wide, one column per combination (joined with ``separator``,
      default ``_``). Rows that share a cell are an error unless ``aggregate``
      (first, mean, sum, ...) says how to combine them.
    - ``{"op": "aggregate", "by": "patient", "values": {"IDH1_mut": {"func": "any",
      "where": {"column": "Hugo_Symbol", "op": "==", "value": "IDH1"}}}}`` one row
      per group. Funcs: count, sum, mean, median, min, max, any, all, first,
      last, nunique; ``column`` names the column to summarise (count/any/all
      need none: they count or test the rows meeting ``where``). Adds
      ``n_rows`` (rows per group) unless ``"rows_column": false``.
    - ``{"op": "join", "table": "/data/clinical.tsv", "left_on": "patient",
      "right_on": "case_id", "how": "left"}`` joins another table (same readers;
      ``columns`` keeps only some of it). Repeated keys in it and unmatched rows
      are reported. ``"reduce": "first"`` (or ``"last"``, or a mapping like
      ``aggregate.values``) first cuts the other table to one row per key, e.g.
      a clinical table with several rows per patient. ``"steps": [...]`` runs
      steps on the other table before joining (any op but join), e.g. derive
      its key: ``{"op": "derive", "column": "patient", "expression":
      "substr(barcode, 0, 12)"}``.
    - Date join: match each row to the other table's row with the same key and
      the nearest date: ``{"op": "join", "table": "/data/visits.csv", "on":
      "patient", "left_date": "scan_date", "right_date": "visit_date",
      "direction": "nearest", "within_days": 90}`` (``date`` when both columns
      share a name). ``direction``: ``nearest`` (a tie goes to the earlier
      date), ``before`` (last on or before) or ``after`` (first on or after);
      ``"same_day": false`` skips a same-day match. Adds the matched date and
      ``<right_date>_days`` (matched date minus this row's date; negative =
      before). Rows with no match within the window stay, empty, and are
      counted (``"how": "inner"`` drops them). Number columns (weeks, days
      since baseline) are matched as numbers (``<right_date>_offset``, in
      their unit). ``dd.mm.yyyy`` dates are read day-first; a slashed column
      whose order no value decides (``01/02/2020``) needs ``date_format``
      (e.g. ``%d/%m/%Y``). A joined column named like one already in the
      table gets ``_joined`` (``_joined_2`` ...). To exclude rows with an
      event within N days before a date (e.g. steroids within 30 days
      before the scan): join with ``"direction": "before", "within_days":
      30``, then ``filter``
      ``<right_date>_days`` ``is_null``.
    - ``{"op": "concat", "tables": [...]}`` appends more tables;
      ``{"op": "sort", "by": [...]}``; ``{"op": "distinct", "columns": [...]}``.

    Args:
        inputs: Absolute paths or glob patterns of the tables to read.
        output_path: Optional; leave it out for
            ``results/medmcp/cohort/<first input name>_transformed.csv`` in the
            workspace. A path given is used exactly (it must end in ``.csv``).
        steps: The steps, in order; none just stacks the inputs.
        format: Reader for every input: ``auto`` (by suffix) or one of the listed.
        header_row: Zero-based header row for CSV/TSV/Excel.
        sheet: Excel sheet name.
        record_path: Dotted key of the record list inside a JSON document.
        source_columns: Add source_file/source_name/source_folder/source_stem
            (default: when several files are read).
        overwrite: Replace an existing output (and its log).

    Returns:
        A :class:`TransformResult`: the CSV, its log, rows and columns, and a
        line per step.

    Raises:
        FileNotFoundError: An input or pattern matches no file.
        FileExistsError: The output exists and ``overwrite`` is false.
        ValueError: A malformed step (the message names it), an unknown column
            or format, or an output that is not a ``.csv``.
    """
    check_output_inside(output_path, "output_path")
    from medmcp_cohort.engine.anndata_io import save_table
    from medmcp_cohort.engine.drafts import refuse_draft
    from medmcp_cohort.engine.transform import apply_steps, expand_inputs, read_inputs

    if output_path is None:
        first = expand_inputs(inputs)
        name = f"{_files.stem(first[0])}_transformed" if first else "transformed"
        out = _files.output_path(name, ".csv")
    else:
        out = Path(output_path)
    if out.suffix.lower() != ".csv":
        raise ValueError(f"output_path must end in .csv: {out}")
    log_path = out.with_name(out.name[: -len(".csv")] + ".transform.json")
    if not overwrite and (out.exists() or log_path.exists()):
        raise FileExistsError(
            f"{out if out.exists() else log_path} already exists; pass overwrite=True to "
            "replace it, or choose another output_path"
        )
    input_files = expand_inputs(inputs)
    refuse_draft(input_files, what="transform_table")
    from medmcp_cohort.engine.index_upkeep import check_manifest_index

    unchecked = check_manifest_index(input_files, what="transform_table")
    frame, records, read_warnings = read_inputs(
        inputs,
        fmt=format,
        header_row=header_row,
        sheet=sheet,
        record_path=record_path,
        source_columns=source_columns,
    )
    if out.resolve() in {Path(r["path"]).resolve() for r in records}:
        raise ValueError("output_path is one of the inputs; choose another name")
    run = apply_steps(frame, list(steps or []))
    run.inputs[:0] = [{**r, "role": "input"} for r in records]
    run.warnings[:0] = read_warnings
    out = save_table(run.frame, out)
    blank = cast("pd.Series", run.frame.isna().all())
    empty = [str(c) for c, none in blank.items() if bool(none)]
    if empty and len(run.frame):
        run.warnings.append(
            f"{len(empty)} column(s) are empty in every row: {', '.join(empty[:10])}"
        )
    if len(run.frame) == 0:
        run.warnings.append("the result has no rows: check the filter values and join keys")
    options: dict[str, object] = {
        "format": format,
        "header_row": header_row,
        "sheet": sheet,
        "record_path": record_path,
        "source_columns": source_columns,
    }
    log = {
        "tool": "medmcp-cohort transform_table",
        "output": str(out),
        "rows": len(run.frame),
        "columns": [str(c) for c in run.frame.columns],
        "inputs": run.inputs,
        "options": options,
        "steps": run.steps,
        "warnings": run.warnings,
    }
    log_path.write_text(json.dumps(log, indent=1, default=str))
    # The log is this CSV's detailed record; it gets no sidecar of its own.
    sidecar = _files.sidecar(
        out,
        tool="transform_table",
        sources=list(dict.fromkeys(str(r["path"]) for r in run.inputs if r.get("path"))),
        parameters={**options, "steps": list(steps or [])},
        extra={"TransformLog": str(log_path.resolve())},
    )
    columns = [str(c) for c in run.frame.columns]
    reply = TransformResult(
        output_path=str(out),
        log_path=str(log_path.resolve()),
        sidecar_path=sidecar,
        rows=len(run.frame),
        columns=columns[:60],
        n_columns=len(columns),
        inputs=len([r for r in run.inputs if r.get("role") == "input"]),
        steps=[
            {
                "step": s["step"],
                "op": s["op"],
                "rows_before": s["rows_before"],
                "rows_after": s["rows_after"],
                "notes": s["notes"],
            }
            for s in run.steps
        ],
        tell_the_user=run.warnings[:8],
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Say tell_the_user first. Then one line per step (op, rows before → after) "
            "and the output_path. Do NOT display subject identifiers or row values.\n"
            "NEXT ACTION: pass output_path to the next tool (merge_biomarkers, "
            "ingest_table, or a medmcp-stats tool as table_path). If a step did not do "
            "what was asked, fix the step and call again with overwrite=True; do not "
            "switch to a script."
        ),
    )
    warning = data_folder_warning(
        out.parent if output_path is not None else None, [str(r["path"]) for r in records]
    )
    announce(reply, " ".join(part for part in (unchecked, warning) if part))
    return reply
