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
