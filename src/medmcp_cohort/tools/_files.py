"""Where this stack's tools write, following MedMCP's file convention (``_outputs``).

The dataset index and everything written next to it (summaries, selections,
reviews, findings) stay in the data folder's ``.medmcp/``, as the convention
says. Everything else these tools write (cohorts, tables, figures, exports) goes
to ``<workspace>/results/medmcp/cohort/`` unless the caller names a folder, and
every file gets a ``.json`` sidecar.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

from medmcp_cohort import _outputs
from medmcp_cohort.engine.derivatives import CONVENTION_KEY

#: This stack's name in ``results/medmcp/<stack>/`` and in sidecars.
STACK = "cohort"

log = logging.getLogger(__name__)


def output_path(
    what: str, ext: str, *, output_dir: str | Path | None = None, filename: str | None = None
) -> Path:
    """``results/medmcp/cohort/<what><ext>`` (or in *output_dir*), its folder created.

    Every result of this stack is a group's (a cohort, a table over many
    subjects), so it goes into the results folder directly, never under a case's
    folders: the source's name is part of *what* instead (``clinical_filtered``).
    """
    return _outputs.result_path(STACK, what, ext, output_dir=output_dir, filename=filename)


def output_folder(name: str, *, output_dir: str | Path | None = None) -> Path:
    """*output_dir* as given, else ``results/medmcp/cohort/<name>/``; created."""
    if output_dir is not None and str(output_dir).strip():
        folder = Path(output_dir).expanduser()
    else:
        folder = _outputs.results_dir(STACK) / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def stem(path: str | Path) -> str:
    """A file's name without its extension (``clinical`` for ``clinical.csv.gz``)."""
    return _outputs.split_extension(Path(path).name)[0]


def _foreign(path: Path) -> bool:
    """Whether *path* exists and is not a MedMCP sidecar (a user's own JSON)."""
    if not path.exists():
        return False
    try:
        loaded: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return True
    return not (isinstance(loaded, dict) and CONVENTION_KEY in loaded)


def sidecar(
    path: Path,
    *,
    tool: str,
    sources: Sequence[str | Path],
    parameters: Mapping[str, object] | None = None,
    extra: Mapping[str, object] | None = None,
) -> str | None:
    """Write the ``.json`` sidecar of *path*; its path, or None when that would clobber a file.

    The sidecar of ``X.csv`` is ``X.json``. Where that is one of the inputs
    (``clinical.json`` transformed to ``clinical.csv`` in its own folder) or a
    JSON file MedMCP did not write, it is left alone and no sidecar is written:
    a sidecar never replaces data.
    """
    target = _outputs.sidecar_path(path)
    resolved = target.resolve()
    if any(Path(source).resolve() == resolved for source in sources) or _foreign(target):
        log.warning("not writing the sidecar %s: a file of that name is not a sidecar", target)
        return None
    written = _outputs.write_sidecar(
        path,
        stack=STACK,
        tool=tool,
        sources=[str(Path(source).resolve()) for source in sources],
        parameters=parameters,
        extra=extra,
    )
    return str(written.resolve())
