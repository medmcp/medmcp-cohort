"""Shared test setup."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def no_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests write to tmp_path: no workspace is enforced unless a test sets one."""
    monkeypatch.delenv("MEDMCP_WORKSPACE", raising=False)
    monkeypatch.setattr("medmcp_cohort.tools.workspace._container_workspace", lambda: None)
