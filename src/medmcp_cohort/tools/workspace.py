"""Keep what the tools write inside the workspace.

A stack container gets one bind mount from the core, the workspace
(``-v <ws>:<ws>``), and no environment; a host-native install inherits
``MEDMCP_WORKSPACE`` from the core instead. An output outside the workspace is
written into the container's own filesystem and lost when the call ends (or,
host-native, lands anywhere on the machine), so every output path a tool is
given must lie inside it. The workspace is found as MedMCP's file convention
finds it (``_outputs``), but a bind mount counts only inside a container: on a
development machine without ``MEDMCP_WORKSPACE`` nothing is refused.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from medmcp_cohort import _outputs

#: Docker creates this file in every container; outside one, mounts are the host's.
_CONTAINER_MARKER = Path("/.dockerenv")


def _container_workspace() -> Path | None:
    """The workspace mount when running in a container, else None."""
    return _outputs.detect_workspace_mount() if _CONTAINER_MARKER.exists() else None


def workspace_root() -> Path | None:
    """The workspace: ``MEDMCP_WORKSPACE`` if set, else the container's bind mount.

    None outside a container without ``MEDMCP_WORKSPACE`` (a development
    install): nothing is enforced then.
    """
    env = os.environ.get("MEDMCP_WORKSPACE", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return _container_workspace()


def check_output_inside(path: str | Path | None, what: str) -> None:
    """Refuse an output path outside the workspace.

    Args:
        path: The path as given in the tool call; None (the tool's default
            output place) is not checked.
        what: The argument name, for the message (``"output_dir"``).

    Raises:
        ValueError: The path lies outside the workspace.
    """
    if path is None or not str(path).strip():
        return
    workspace = workspace_root()
    if workspace is None:
        return
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_relative_to(workspace):
        raise ValueError(
            f"{what} {str(path)!r} is outside the workspace {workspace}: nothing can be "
            "written there. Give a folder inside the workspace (e.g. "
            f"{_outputs.results_root(workspace) / 'cohort'}), or leave the argument out "
            "where it is optional."
        )


#: A dataset's series index, the mark of a data folder (as in ``engine.dataset_index``;
#: repeated here so this module stays free of pandas).
_INDEX_MARKER = Path(_outputs.DATASET_DIR) / "series_index.csv"
#: What a result says when an explicit output lands in a data folder.
DATA_FOLDER_WARNING = (
    "{path} was written into a data folder ({why}); later work may mistake it for "
    "source data. Leave the output argument out next time: results then go to "
    "<workspace>/results/medmcp/cohort/."
)


def data_folder_warning(output: str | Path | None, inputs: Sequence[str | Path]) -> str:
    """A warning when an explicitly given output folder is a data folder, else ``""``.

    A data folder is the folder of an input file, an input folder or a folder
    inside it, or a folder inside an indexed dataset (one with
    ``.medmcp/series_index.csv``). The stack's own ``.medmcp`` folders, the
    results folders and the workspace root do not count. The output is written
    as asked; this only says so. A left-out output (None) gets no warning.

    Args:
        output: The output folder the tool wrote to, as the caller gave it.
        inputs: The input files and folders of the call.
    """
    if output is None or not str(output).strip():
        return ""
    target = Path(output).expanduser().resolve()
    if _outputs.DATASET_DIR in target.parts or _outputs.STATE_DIR in target.parts:
        return ""
    for item in inputs:
        source = Path(item).expanduser().resolve()
        if source.is_file() and target == source.parent:
            return DATA_FOLDER_WARNING.format(path=target, why=f"next to the input {source.name}")
        if source.is_dir() and target.is_relative_to(source):
            return DATA_FOLDER_WARNING.format(path=target, why=f"inside the input folder {source}")
    workspace = workspace_root()
    for folder in (target, *target.parents):
        if workspace is not None and folder == workspace:
            break
        if (folder / _INDEX_MARKER).is_file():
            return DATA_FOLDER_WARNING.format(
                path=target, why=f"inside the indexed dataset {folder}"
            )
    return ""
