"""Every output path a tool is given must lie inside the workspace."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from medmcp_cohort._outputs import detect_workspace_mount
from medmcp_cohort.tools.batch import plan_batch
from medmcp_cohort.tools.cohort import define_cohort
from medmcp_cohort.tools.compare import compare_groups
from medmcp_cohort.tools.dataset import (
    check_dataset,
    index_dataset,
    query_index,
    select_series,
    summarize_dataset,
)
from medmcp_cohort.tools.export import export_cohort
from medmcp_cohort.tools.flow import flow_diagram
from medmcp_cohort.tools.imaging import extract_lesion_volume
from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.merge import merge_biomarkers
from medmcp_cohort.tools.plots import plot
from medmcp_cohort.tools.review import review_selection
from medmcp_cohort.tools.screen import correlate_many
from medmcp_cohort.tools.transform import transform_table
from medmcp_cohort.tools.workspace import check_output_inside

# (tool, the output argument, the other arguments). The check runs before any
# input is read, so the inputs need not exist.
_IN = "/ws/in"
#: Replaced by a folder inside the test workspace.
_INSIDE = "<inside>"
CALLS: list[tuple[Callable[..., Any], str, dict[str, Any]]] = [
    (plan_batch, "output_dir", {"cohort_path": _IN, "scans_dir": _IN, "inputs": {"t1": "*"}}),
    (
        plan_batch,
        "output_root",
        {"cohort_path": _IN, "scans_dir": _IN, "inputs": {"t1": "*"}, "output_dir": _INSIDE},
    ),
    (define_cohort, "output_dir", {"anndata_path": _IN, "filters": []}),
    (compare_groups, "output_dir", {"anndata_path": _IN, "value": "a", "group": "b"}),
    (index_dataset, "output_dir", {"dataset_dir": _IN}),
    (summarize_dataset, "output_dir", {"index_path": _IN}),
    (select_series, "output_dir", {"index_path": _IN, "criteria": {}}),
    (query_index, "output_dir", {"index_path": _IN}),
    (check_dataset, "output_dir", {"index_path": _IN}),
    (export_cohort, "output_dir", {"cohort_path": _IN}),
    (flow_diagram, "output_dir", {"sources": []}),
    (extract_lesion_volume, "output_dir", {"masks_dir": _IN, "mask_glob": "*"}),
    (ingest_table, "output_dir", {"table_path": _IN}),
    (
        merge_biomarkers,
        "output_dir",
        {"cohort_path": _IN, "biomarker_table": _IN, "id_column": "id"},
    ),
    (plot, "output_dir", {"anndata_path": _IN, "kind": "scatter", "x": "a"}),
    (review_selection, "output_dir", {"manifest_path": _IN, "roles": ["T1"]}),
    (correlate_many, "output_dir", {"anndata_path": _IN, "outcome": "a", "variables": ["b"]}),
    (transform_table, "output_path", {"inputs": _IN, "steps": []}),
]


@pytest.mark.parametrize(
    ("tool", "argument", "others"), CALLS, ids=[f"{t.__name__}-{a}" for t, a, _ in CALLS]
)
def test_output_outside_the_workspace_is_refused(
    tool: Callable[..., Any],
    argument: str,
    others: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An output_dir / output_path outside the workspace fails before anything runs."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(workspace))
    outside = tmp_path / "elsewhere" / ("out.csv" if argument == "output_path" else "out")
    others = {k: workspace / "x" if v == _INSIDE else v for k, v in others.items()}
    with pytest.raises(ValueError, match=f"{argument} .* is outside the workspace"):
        tool(**others, **{argument: outside})
    assert not outside.exists()


def test_paths_inside_or_left_out_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inside the workspace, a default (None), and no known workspace all pass."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    check_output_inside(tmp_path / "a" / "b.csv", "output_path")
    check_output_inside(None, "output_dir")
    with pytest.raises(ValueError, match="outside the workspace"):
        check_output_inside(tmp_path / ".." / "escape", "output_dir")
    monkeypatch.delenv("MEDMCP_WORKSPACE")
    check_output_inside("/anywhere/out", "output_dir")


def test_workspace_mount_is_the_one_bind_mount(tmp_path: Path) -> None:
    """In a container, the workspace is the single non-system directory mount."""
    workspace = tmp_path / "ws"
    (workspace / "drive").mkdir(parents=True)
    rows = [
        "1 0 0:1 / / rw - overlay overlay rw",
        "2 1 0:2 / /proc rw - proc proc rw",
        "3 1 0:3 / /app/cache rw - ext4 /dev/sda1 rw",
        f"4 1 0:4 / {workspace} rw - ext4 /dev/sdb1 rw",
        f"5 4 0:5 / {workspace}/drive ro - ext4 /dev/sdc1 ro",
    ]
    info = tmp_path / "mountinfo"
    info.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert detect_workspace_mount(info) == workspace
    info.write_text("\n".join(rows[:3]) + "\n", encoding="utf-8")
    assert detect_workspace_mount(info) is None


def test_explicit_output_in_a_data_folder_is_written_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Next to the input, or inside an indexed dataset: written as asked, and said."""
    workspace = tmp_path / "ws"
    data = workspace / "data"
    data.mkdir(parents=True)
    table = data / "base.csv"
    table.write_text("id,age\n1,40\n2,50\n", encoding="utf-8")
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(workspace))

    beside = transform_table([str(table)], output_path=data / "derived.csv")
    assert (data / "derived.csv").is_file()
    assert "written into a data folder (next to the input base.csv)" in str(beside.get("notice"))
    assert "data folder" in beside["_render"]

    dataset = workspace / "bids"
    (dataset / ".medmcp").mkdir(parents=True)
    (dataset / ".medmcp" / "series_index.csv").write_text("subject_id\n", encoding="utf-8")
    inside = ingest_table(table, output_dir=dataset / "derivatives")
    assert Path(inside["anndata_path"]).parent == dataset / "derivatives"
    assert "inside the indexed dataset" in str(inside.get("notice"))

    cohort = ingest_table(table)
    assert not cohort.get("notice")
    filtered = define_cohort(Path(cohort["anndata_path"]), filters=[])
    assert Path(filtered["anndata_path"]).parent == workspace / "results" / "medmcp" / "cohort"
    assert not filtered.get("notice")
    elsewhere = define_cohort(
        Path(cohort["anndata_path"]), filters=[], output_dir=workspace / "mine"
    )
    assert not elsewhere.get("notice")


def test_data_folder_warning_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Input folders count, the stack's own .medmcp folders and other folders do not."""
    from medmcp_cohort.tools.workspace import data_folder_warning

    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    masks = tmp_path / "masks"
    (masks / "sub-1").mkdir(parents=True)
    assert "inside the input folder" in data_folder_warning(masks / "sub-1", [masks])
    assert data_folder_warning(masks / ".medmcp", [masks]) == ""
    assert data_folder_warning(tmp_path / "results", [masks]) == ""
    assert data_folder_warning(None, [masks]) == ""
