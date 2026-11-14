"""Layout-robustness corpus: every data layout clinicians bring, truth known by construction.

One test per variant and aspect (see :mod:`tests.layouts.evaluate`). Variants
whose aspect the index gets wrong today are strict xfails listed in
:mod:`tests.layouts.known_gaps`; ``python -m tests.layouts.report`` prints the
same comparison as a markdown table.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.layouts.corpus import VARIANTS
from tests.layouts.evaluate import Outcome, Run, Variant, compare, run_variant
from tests.layouts.known_gaps import KNOWN_GAPS

_RUNS: dict[str, tuple[Run, dict[str, Outcome]]] = {}


def _params() -> list[object]:
    params: list[object] = []
    for variant in VARIANTS:
        for aspect in variant.aspects():
            marks: list[pytest.MarkDecorator] = []
            reason = KNOWN_GAPS.get((variant.id, aspect))
            if reason is not None:
                marks.append(pytest.mark.xfail(reason=reason, strict=True))
            if variant.slow:
                marks.append(pytest.mark.slow)
            params.append(pytest.param(variant, aspect, marks=marks, id=f"{variant.id}-{aspect}"))
    return params


def _outcomes(variant: Variant, base: Path) -> dict[str, Outcome]:
    """Build, index and compare *variant* once per test session."""
    if variant.id not in _RUNS:
        run = run_variant(variant, base)
        _RUNS[variant.id] = (run, compare(run))
    return _RUNS[variant.id][1]


@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One folder for all corpus variants of this session."""
    return tmp_path_factory.mktemp("layout_corpus")


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(("variant", "aspect"), _params())
def test_layout(variant: Variant, aspect: str, corpus_dir: Path) -> None:
    """The index gets this aspect of this layout right."""
    if variant.non_root and os.geteuid() == 0:
        pytest.skip("root reads chmod-000 files")
    outcome = _outcomes(variant, corpus_dir)[aspect]
    assert outcome.ok, (
        f"{variant.title}\n  expected: {outcome.expected}\n  actual:   {outcome.actual}"
    )


def test_known_gaps_name_real_variants() -> None:
    """Every known gap refers to an existing variant and one of its aspects."""
    aspects = {variant.id: set(variant.aspects()) for variant in VARIANTS}
    stale = [key for key in KNOWN_GAPS if key[1] not in aspects.get(key[0], set())]
    assert not stale


def test_corpus_is_deterministic(tmp_path: Path) -> None:
    """Building a variant twice writes byte-identical files."""
    variant = next(v for v in VARIANTS if v.id == "dicom_flat_dump")
    trees: list[dict[str, bytes]] = []
    for name in ("a", "b"):
        run_variant(variant, tmp_path / name)
        root = tmp_path / name / "data" / variant.id
        trees.append(
            {
                str(path.relative_to(root)): path.read_bytes()
                for path in sorted(root.rglob("*"))
                if path.is_file()
            }
        )
    assert trees[0] == trees[1]
