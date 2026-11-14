"""Print the corpus comparison as markdown: ``uv run python -m tests.layouts.report``.

One table per layout family (variant -> expected -> actual -> result), then the
failing aspects with their expected and actual values, crashes first. Pass
``--fast`` to leave out slow variants.
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path

from tests.layouts.corpus import GROUPS, VARIANTS
from tests.layouts.evaluate import Outcome, compare, run_variant
from tests.layouts.known_gaps import KNOWN_GAPS


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _counts(outcomes: dict[str, Outcome], side: str) -> str:
    parts: list[str] = []
    for aspect in ("subjects", "sessions", "series"):
        outcome = outcomes[aspect]
        text = outcome.expected if side == "expected" else outcome.actual.split(":")[0]
        parts.append(text)
    dates = outcomes["dates"]
    if side == "expected":
        parts.append(dates.expected)
    return " / ".join(parts)


def main(argv: list[str]) -> int:
    """Run every variant and print the markdown report."""
    fast = "--fast" in argv
    warnings.simplefilter("ignore")
    lines: list[str] = []
    failures: list[tuple[str, str, str, Outcome, bool]] = []
    n_evaluated = 0
    with tempfile.TemporaryDirectory(prefix="layout-corpus-") as work:
        for group in GROUPS:
            lines += [
                f"### {group}",
                "",
                "| Variant | Layout | Expected (subjects / visits / series / dates) "
                "| Actual (index) | Result |",
                "|---|---|---|---|---|",
            ]
            for variant in (v for v in VARIANTS if v.group == group):
                if fast and variant.slow:
                    continue
                outcomes = compare(run_variant(variant, Path(work)))
                failed = [a for a in variant.aspects() if not outcomes[a].ok]
                n_evaluated += len(variant.aspects())
                crashed = not outcomes["crash"].ok
                result = (
                    "**CRASH**"
                    if crashed
                    else "pass"
                    if not failed
                    else "FAIL: " + ", ".join(failed)
                )
                lines.append(
                    f"| `{variant.id}` | {_cell(variant.title)} | "
                    f"{_cell(_counts(outcomes, 'expected'))} | "
                    f"{_cell(_counts(outcomes, 'actual'))} | {result} |"
                )
                for aspect in failed:
                    known = (variant.id, aspect) in KNOWN_GAPS
                    failures.append((group, variant.id, aspect, outcomes[aspect], known))
            lines.append("")
    lines += ["### Failing aspects", ""]
    lines += [
        "| Variant | Aspect | Expected | Actual | Listed in known_gaps |",
        "|---|---|---|---|---|",
    ]
    failures.sort(key=lambda item: (item[2] != "crash", item[0]))
    for _, variant_id, aspect, outcome, known in failures:
        lines.append(
            f"| `{variant_id}` | {aspect} | {_cell(outcome.expected)} | "
            f"{_cell(outcome.actual)} | {'yes' if known else '**no**'} |"
        )
    lines += ["", f"{len(failures)} failing aspects, {n_evaluated - len(failures)} passing."]
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
