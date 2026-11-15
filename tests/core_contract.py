"""The MedMCP core's readers of what this stack writes, mirrored for the tests.

Copied from medmcp/medmcp at 2dcf176 ("Keep the core stack-agnostic", #179):
``workspace_note.parse_dataset_index`` and ``_summary_description`` (the
``dataset_index`` declaration in the image label and the summary's
``description``) and ``batchplan.check_confirmation`` (the confirmation record
beside a ``<name>_confirmed.csv``). Only what the core checks is kept; when the
core changes these readers, update this file and the commit above.

``tests/test_core_contract.py`` also runs the same checks against the real core
when ``MEDMCP_CORE_SRC`` points at a core checkout's ``src`` folder.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any, cast

CORE_COMMIT = "2dcf176"

_MAX_DESCRIPTION_CHARS = 400
_TOOL_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
_MAX_QUERY_TOOLS = 4

CONFIRMATION_MARKER = "medmcp_selection_confirmation"
CONFIRMATION_VERSION = 1


class ConfirmationError(ValueError):
    """The record is missing, not a confirmation record, or does not match the CSV."""


def parse_dataset_index(raw: object) -> dict[str, Any] | None:
    """The declaration as the core stores it, or ``None`` when the core drops it."""
    if not isinstance(raw, dict):
        return None
    decl = cast("dict[str, Any]", raw)
    summary, build, query = decl.get("summary"), decl.get("build"), decl.get("query", [])
    if not isinstance(summary, str) or not isinstance(build, str) or not isinstance(query, list):
        return None
    relpath = PurePosixPath(summary.strip())
    if not relpath.parts or relpath.is_absolute() or ".." in relpath.parts:
        return None
    tools = cast("list[object]", query)
    if len(tools) > _MAX_QUERY_TOOLS or not all(
        isinstance(n, str) and _TOOL_NAME_RE.fullmatch(n) for n in [build, *tools]
    ):
        return None
    return {"summary": str(relpath), "build": build, "query": list(tools)}


def summary_description(summary_file: Path) -> str | None:
    """What the core quotes: ``""`` without a description, ``None`` if unreadable."""
    try:
        loaded: object = json.loads(summary_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(loaded, dict):
        return None
    text = cast("dict[str, Any]", loaded).get("description")
    if not isinstance(text, str):
        return ""
    flat = " ".join(text.replace("[", "(").replace("]", ")").split())
    if len(flat) > _MAX_DESCRIPTION_CHARS:
        flat = flat[: _MAX_DESCRIPTION_CHARS - 1].rstrip() + "…"
    return flat


def check_confirmation(manifest: Path, data: bytes) -> dict[str, Any]:
    """The record beside *manifest*, checked as the core checks it; returns its summary."""
    record_path = manifest.with_suffix(".json")
    try:
        raw = record_path.read_bytes()
    except OSError:
        raise ConfirmationError(f"{manifest.name} has no confirmation record") from None
    try:
        loaded: object = json.loads(raw)
    except ValueError as exc:
        raise ConfirmationError(f"{record_path.name} is not valid JSON: {exc}") from None
    record = cast("dict[str, Any]", loaded) if isinstance(loaded, dict) else {}
    if record.get(CONFIRMATION_MARKER) != CONFIRMATION_VERSION:
        raise ConfirmationError(
            f"{record_path.name} is not a confirmation record this version reads"
        )
    confirmed = cast("dict[str, Any]", record.get("confirmed_csv") or {})
    if str(confirmed.get("sha256") or "") != hashlib.sha256(data).hexdigest():
        raise ConfirmationError("the confirmed selection was changed after confirmation")
    counts = cast("dict[str, Any]", record.get("counts") or {})
    return {
        "roles": [str(r) for r in cast("list[object]", record.get("role_labels") or [])],
        "rule_version": record.get("rule_version"),
        "overrides": len(cast("list[object]", record.get("overrides") or [])),
        "excluded": len(cast("list[object]", record.get("excluded") or [])),
        "subject_sessions_confirmed": counts.get("subject_sessions_confirmed"),
        "series_confirmed": counts.get("series_confirmed"),
    }
