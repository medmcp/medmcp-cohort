"""What this stack writes, read back by the MedMCP core's own readers (medmcp#179).

- The ``dataset_index`` declaration in the image label is one the core keeps,
  names tools this server registers, and points at the summary ``index_dataset``
  writes; the summary's ``description`` is what the core quotes.
- A record written by ``confirm_selection`` passes the core's confirmation check
  (marker, SHA-256 of the confirmed CSV) and gives the role labels; an edited CSV
  is refused.

Every test runs against ``tests/core_contract.py`` (the core's readers at
``CORE_COMMIT``) and, when ``MEDMCP_CORE_SRC`` names a core checkout's ``src``
folder, against the real core as well::

    MEDMCP_CORE_SRC=/path/to/medmcp/src uv run pytest tests/test_core_contract.py
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import pandas as pd
import pytest

from medmcp_cohort.engine.dataset_index import INDEX_COLUMNS, INDEX_DIRNAME, SUMMARY_FILENAME
from medmcp_cohort.engine.flow import build_flow
from medmcp_cohort.server import mcp
from medmcp_cohort.tools.dataset import index_dataset, select_series
from medmcp_cohort.tools.review import confirm_selection, review_selection
from tests import core_contract
from tests.dataset_fixtures import bids_tree
from tests.test_review import series

ROOT = Path(__file__).resolve().parents[1]


class Core(NamedTuple):
    """The three readers, from the mirror or from the real core."""

    parse_dataset_index: Callable[[object], dict[str, Any] | None]
    quoted_description: Callable[[Path, dict[str, Any]], str | None]
    check_confirmation: Callable[[Path, bytes], dict[str, Any]]
    error: type[Exception]


def _mirror() -> Core:
    def quoted(folder: Path, decl: dict[str, Any]) -> str | None:
        return core_contract.summary_description(folder / str(decl["summary"]))

    return Core(
        core_contract.parse_dataset_index,
        quoted,
        core_contract.check_confirmation,
        core_contract.ConfirmationError,
    )


def _real_core(src: str) -> Core:
    if src not in sys.path:
        sys.path.insert(0, src)
    note: ModuleType = importlib.import_module("medmcp.workspace_note")
    plan: ModuleType = importlib.import_module("medmcp.batchplan")

    def parse(raw: object) -> dict[str, Any] | None:
        index = note.parse_dataset_index("medmcp-cohort", raw)
        return None if index is None else index.manifest()

    def quoted(folder: Path, decl: dict[str, Any]) -> str | None:
        index = note.parse_dataset_index("medmcp-cohort", decl)
        line = note.describe_dataset(folder, [index])
        found = re.search(r"already has a table of its scans \((.*)\)\. For any", line or "")
        return None if found is None else found.group(1)

    def check(manifest: Path, data: bytes) -> dict[str, Any]:
        return plan.check_confirmation(manifest, data).summary()

    return Core(parse, quoted, check, plan.ConfirmationError)


_CORE_SRC = os.environ.get("MEDMCP_CORE_SRC", "")


@pytest.fixture(
    params=[
        "mirror",
        pytest.param(
            "core",
            marks=pytest.mark.skipif(not _CORE_SRC, reason="MEDMCP_CORE_SRC not set"),
        ),
    ]
)
def core(request: pytest.FixtureRequest) -> Core:
    """The core's readers: the mirror, and the real core when MEDMCP_CORE_SRC is set."""
    return _mirror() if request.param == "mirror" else _real_core(_CORE_SRC)


def _label() -> dict[str, Any]:
    """The ``org.medmcp.stack`` label of the Dockerfile."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    found = re.search(r"^LABEL org\.medmcp\.stack='(.*)'$", text, re.MULTILINE)
    assert found is not None
    return json.loads(found.group(1))


def test_label_declares_the_dataset_index_the_core_keeps(core: Core) -> None:
    """The declaration survives the core's parser unchanged and names real tools."""
    label = _label()
    declared = label["dataset_index"]
    kept = core.parse_dataset_index(declared)
    assert kept is not None
    assert kept == declared
    assert kept["summary"] == f"{INDEX_DIRNAME}/{SUMMARY_FILENAME}"
    registered = {tool.name for tool in asyncio.run(mcp.list_tools())}
    assert {kept["build"], *kept["query"]} <= registered
    assert kept["build"] == "index_dataset"


def test_the_core_quotes_the_summary_description(tmp_path: Path, core: Core) -> None:
    """index_dataset writes the summary where the label says; the core quotes it whole."""
    root = bids_tree(tmp_path / "bids")
    result = index_dataset(root)
    declared = _label()["dataset_index"]
    assert (root / declared["summary"]).resolve() == Path(result["summary_path"])
    quoted = core.quoted_description(root, declared)
    assert quoted is not None
    assert quoted == result["description"]
    assert quoted.startswith("3 subjects, 5 sessions, 9 series;")


def _confirmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """select_series → review_selection → confirm_selection on a small index."""
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    rows = [
        series("P01", number=3, description="T1 SE", contrast="no"),
        series("P01", number=8, description="T1 SE repeat", contrast="no"),
        series("P01", number=5, description="FLAIR", sequence="FLAIR"),
        series("P02", number=3, description="T1", contrast="no"),
        series("P03", number=3, description="T1", contrast="no"),
        series("P03", number=5, description="FLAIR", sequence="FLAIR"),
    ]
    index = index_dir / "series_index.csv"
    pd.DataFrame(rows, columns=pd.Index(INDEX_COLUMNS)).to_csv(index, index=False)
    selected = select_series(
        index, {"sequence": ["T1", "FLAIR"]}, output_dir=tmp_path / "work", name="sel"
    )
    reviewed = review_selection(Path(selected["selection_path"]), ["T1", "FLAIR"])
    monkeypatch.setattr("medmcp_cohort.engine.review.MIN_REVIEW_AGE_S", 0.0)
    return dict(
        confirm_selection(
            Path(reviewed["review_csv_path"]),
            user_reply="yes, take series 8 for P01",
            overrides=[{"subject_id": "P01", "role": "T1", "series": "8"}],
        )
    )


def test_a_confirmation_record_passes_the_core_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, core: Core
) -> None:
    """Marker, hash and role labels are what the core reads; an edit is refused."""
    confirmed = _confirmed(tmp_path, monkeypatch)
    csv_path = Path(confirmed["confirmed_path"])
    assert Path(confirmed["provenance_path"]) == csv_path.with_suffix(".json")
    summary = core.check_confirmation(csv_path, csv_path.read_bytes())
    assert summary["roles"] == confirmed["roles"] == ["T1", "FLAIR"]
    assert summary["subject_sessions_confirmed"] == 2
    assert summary["series_confirmed"] == 4
    assert summary["excluded"] == 1
    assert summary["rule_version"]
    with pytest.raises(core.error, match="changed after confirmation"):
        core.check_confirmation(csv_path, csv_path.read_bytes() + b"x\n")


def test_old_records_still_read_and_new_ones_keep_the_old_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """flow_diagram reads a pre-#179 record (no marker, core_role_labels only)."""
    confirmed = _confirmed(tmp_path, monkeypatch)
    record_path = Path(confirmed["provenance_path"])
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record[core_contract.CONFIRMATION_MARKER] == core_contract.CONFIRMATION_VERSION
    assert record["role_labels"] == record["core_role_labels"] == ["T1", "FLAIR"]
    assert record["kind"] == "medmcp-cohort confirm_selection"
    old = {
        k: v for k, v in record.items() if k not in ("role_labels", "medmcp_selection_confirmation")
    }
    record_path.write_text(json.dumps(old), encoding="utf-8")
    flow = build_flow([{"kind": "confirmed", "path": str(record_path)}])
    assert flow.steps[-1].label == "one series per role confirmed (T1, FLAIR)"
    with pytest.raises(core_contract.ConfirmationError, match="not a confirmation record"):
        core_contract.check_confirmation(
            Path(confirmed["confirmed_path"]), Path(confirmed["confirmed_path"]).read_bytes()
        )
