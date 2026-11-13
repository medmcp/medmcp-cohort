"""The MCP server must import without pulling in the heavy analysis stack.

The core launches every registered stack as a container and does a full MCP
handshake just to enumerate its tools, so whatever ``medmcp_cohort.server``
imports is paid on every session start. ehrapy alone costs ~3.5s (and drags in
holoviews/panel/bokeh, which a stdio server never renders); before this was
made lazy the cohort handshake took ~9.8s against ~2s for every other stack.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from medmcp_cohort import engine

# Imported by the engine submodules, never needed to describe a tool's schema.
HEAVY = (
    "ehrapy",
    "anndata",
    "pandas",
    "statsmodels",
    "holoviews",
    "panel",
    "bokeh",
    "pydicom",
    "nibabel",
    "numpy",
)


def test_importing_server_does_not_load_the_analysis_stack() -> None:
    """A fresh interpreter importing the server loads no heavy dependency.

    Run in a subprocess: an in-process check would pass or fail depending on what
    earlier tests in the same session had already imported.
    """
    code = (
        "import sys; import medmcp_cohort.server; "
        f"print(','.join(m for m in {HEAVY!r} if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "", f"server import pulled in heavy modules: {out}"


def test_engine_exports_match_all() -> None:
    """The lazy export map and ``__all__`` cannot drift apart."""
    exports = engine._EXPORTS  # pyright: ignore[reportPrivateUsage]  # the sync is the point
    assert sorted(exports) == sorted(engine.__all__)


def test_every_export_resolves() -> None:
    """Each advertised name really is importable from its mapped submodule.

    Without this, a typo in the export map degrades from an ImportError at startup
    into an AttributeError raised only when that one tool is finally called.
    """
    for name in engine.__all__:
        assert getattr(engine, name) is not None


def test_unknown_attribute_raises_attribute_error() -> None:
    """An unmapped name behaves like any other missing module attribute."""
    with pytest.raises(AttributeError, match="does_not_exist"):
        getattr(engine, "does_not_exist")  # noqa: B009  # the lookup itself is the test
