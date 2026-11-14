"""Where the index gets a corpus variant wrong today: ``(variant, aspect) -> reason``.

Each entry becomes a strict ``xfail`` in ``tests/test_layout_corpus.py``: when a
fix makes the aspect pass, the test turns into an XPASS failure and the entry
must be deleted here. A new variant the index gets wrong is added with the
reason and the code it lies in; the full analysis is in
``medmcp-design/research/layout-robustness.md``. Empty since the corpus gaps
were fixed (branch ``fix/layout-gaps``).
"""

from __future__ import annotations

from typing import Final

KNOWN_GAPS: Final[dict[tuple[str, str], str]] = {}
