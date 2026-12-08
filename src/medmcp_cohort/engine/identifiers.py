"""Data-driven subject/session identifier resolution.

Different datasets spell the same subject differently — clinical ``1`` vs imaging
``Patient-1`` vs ``1-Flair.nii``; ``sub-001_ses-02`` (BIDS); ``BraTS20_Training_001``.
Rather than make the caller declare the convention (which just hardcodes one
dataset's quirks), :func:`resolve_id_mapping` *infers* the correspondence: it
tries a bank of extraction strategies and keeps the one that yields a clean,
collision-free 1:1 match between the two id sets. The data decides which strategy
is correct, because only the right extraction produces a complete bijection.

If no strategy yields a clean match, nothing is guessed: the result reports the
ambiguity (and an explicit ``normalizer`` callable is accepted as an escape hatch).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

Normalizer = Callable[[str], str | None]


def _casefold(text: str) -> str | None:
    """Whitespace-trimmed, case-folded id (exact match for identical spellings)."""
    return text.strip().casefold() or None


def _alnum(text: str) -> str | None:
    """Lowercased alphanumeric core, separators removed."""
    return re.sub(r"[^0-9a-z]+", "", text.strip().casefold()) or None


def _first_int(text: str) -> str | None:
    """Value of the first digit run (drops leading zeros)."""
    runs = re.findall(r"\d+", text)
    return str(int(runs[0])) if runs else None


def _longest_int(text: str) -> str | None:
    """Value of the longest digit run (ties resolved to the earliest)."""
    runs = re.findall(r"\d+", text)
    return str(int(max(runs, key=len))) if runs else None


def _last_int(text: str) -> str | None:
    """Value of the last digit run."""
    runs = re.findall(r"\d+", text)
    return str(int(runs[-1])) if runs else None


# Ordered by preference: exact-ish spellings first, then digit heuristics. Ties in
# match count are broken toward earlier (less aggressive) strategies.
_STRATEGIES: tuple[tuple[str, Normalizer], ...] = (
    ("casefold", _casefold),
    ("alnum", _alnum),
    ("longest_int", _longest_int),
    ("first_int", _first_int),
    ("last_int", _last_int),
)


@dataclass(frozen=True)
class IdMatch:
    """Result of resolving two id sets to a shared key.

    Attributes:
        strategy: Name of the winning extraction strategy.
        mapping: ``left_raw -> right_raw`` for confidently matched ids.
        unmatched_left: Left ids with no clean counterpart.
        unmatched_right: Right ids with no clean counterpart.
        ambiguous: True if some ids collapsed to a shared key on either side and
            were therefore left unmatched rather than guessed.
        coverage: Fraction of left ids that were matched (0.0 to 1.0).
    """

    strategy: str
    mapping: dict[str, str]
    unmatched_left: list[str] = field(default_factory=list)
    unmatched_right: list[str] = field(default_factory=list)
    ambiguous: bool = False
    coverage: float = 0.0


def _evaluate(
    name: str,
    fn: Normalizer,
    left: list[str],
    right: list[str],
    right_fn: Normalizer | None = None,
) -> IdMatch:
    """Score one strategy: match ids whose key is unique on both sides.

    *right_fn* keys the right ids when they need another rule than the left.
    """
    left_key = {raw: fn(raw) for raw in left}
    right_key = {raw: (right_fn or fn)(raw) for raw in right}
    left_counts = Counter(k for k in left_key.values() if k is not None)
    right_counts = Counter(k for k in right_key.values() if k is not None)
    right_by_key = {
        k: raw for raw, k in right_key.items() if k is not None and right_counts[k] == 1
    }

    mapping: dict[str, str] = {}
    unmatched_left: list[str] = []
    for raw, key in left_key.items():
        if key is not None and left_counts[key] == 1 and key in right_by_key:
            mapping[raw] = right_by_key[key]
        else:
            unmatched_left.append(raw)
    matched_right = set(mapping.values())
    unmatched_right = [raw for raw in right if raw not in matched_right]

    shared = set(left_counts) & set(right_counts)
    ambiguous = any(left_counts[k] > 1 or right_counts[k] > 1 for k in shared)
    coverage = len(mapping) / len(left) if left else 0.0
    return IdMatch(name, mapping, unmatched_left, unmatched_right, ambiguous, coverage)


def _pattern_key(pattern: str) -> Normalizer:
    """The id part a regex extracts, as written (no int normalisation)."""
    compiled = re.compile(pattern)

    def key(text: str) -> str | None:
        match = compiled.search(text)
        if match is None:
            return None
        if "subject" in match.groupdict():
            found = match.group("subject")
        else:
            found = match.group(match.lastindex) if match.lastindex else match.group(0)
        return None if found is None else found.strip() or None

    return key


def _raw_key(text: str) -> str | None:
    return text.strip() or None


def _as_integer(fn: Normalizer) -> Normalizer:
    def key(text: str) -> str | None:
        found = fn(text)
        return None if found is None else str(int(found))

    return key


def _explicit_match(pattern: str, left: list[str], right: list[str]) -> IdMatch:
    r"""Match two id sets with a user-supplied regex.

    The regex is applied to each side; a side where it matches no id at all
    (e.g. clinical ids ``1``, ``2`` against ``patient(\d+)``) is taken as
    written. When every key on both sides is all digits, the keys are compared as
    integers (``01`` == ``1``) and the strategy says so; otherwise as strings.
    """
    extract = _pattern_key(pattern)
    fns: list[Normalizer] = []
    notes: list[str] = []
    for side, ids in (("left", left), ("right", right)):
        if ids and all(extract(raw) is None for raw in ids):
            fns.append(_raw_key)
            notes.append(f"pattern matched no {side} id; {side} ids as written")
        else:
            fns.append(extract)
    keys = [k for fn, ids in zip(fns, (left, right), strict=True) for k in map(fn, ids)]
    present = [k for k in keys if k is not None]
    if present and all(k.isdigit() for k in present):
        fns = [_as_integer(fn) for fn in fns]
        notes.append("ids compared as integers")
    name = "explicit" + (f" ({'; '.join(notes)})" if notes else "")
    return _evaluate(name, fns[0], left, right, right_fn=fns[1])


def pattern_normalizer(pattern: str) -> Normalizer:
    r"""Build a normalizer from a regex (the user/LLM's explicit override).

    Applied to each id source independently. The key is the named ``subject``
    group if present, else the last numbered group, else the whole match;
    purely numeric keys are int-normalised so ``001`` and ``1`` reconcile.

    Args:
        pattern: A regex, e.g. ``r"sub-(?P<subject>\\d+)"``.

    Returns:
        A ``str -> key`` normalizer usable as the ``normalizer`` override.
    """
    compiled = re.compile(pattern)

    def normalize(text: str) -> str | None:
        match = compiled.search(text)
        if match is None:
            return None
        if "subject" in match.groupdict():
            key = match.group("subject")
        else:
            key = match.group(match.lastindex) if match.lastindex else match.group(0)
        return str(int(key)) if key is not None and key.isdigit() else key

    return normalize


# Common longitudinal session tokens, used when no explicit pattern is given. The
# capture is alphanumeric-only so it stops at the next separator (``study2_FLAIR``
# -> ``2``, not ``2_FLAIR``).
_DEFAULT_SESSION = re.compile(
    r"(?i)(?:ses|study|run|visit|timepoint|tp)[-_]?(?P<session>[a-z0-9]+)"
)


def parse_session(text: str, *, pattern: str | None = None) -> str | None:
    """Extract a session/timepoint key from a string, or None if absent.

    Args:
        text: The raw identifier or path (e.g. ``"study2_FLAIR.nii.gz"``,
            ``"sub-01_ses-02"``).
        pattern: Optional regex override with a named ``session`` group. If
            omitted, common tokens (``ses``, ``study``, ``run``, ``visit``,
            ``timepoint``, ``tp``) are tried.

    Returns:
        The session key (int-normalised when purely numeric), or None.
    """
    compiled = re.compile(pattern) if pattern is not None else _DEFAULT_SESSION
    match = compiled.search(text)
    if match is None:
        return None
    groups = match.groupdict()
    key = groups["session"] if "session" in groups else match.group(match.lastindex or 0)
    if key is None:
        return None
    return str(int(key)) if key.isdigit() else key


def resolve_id_mapping(
    left_ids: Iterable[object],
    right_ids: Iterable[object],
    *,
    normalizer: Normalizer | None = None,
    pattern: str | None = None,
) -> IdMatch:
    """Infer the correspondence between two id sets without declaring a convention.

    Args:
        left_ids: Identifiers from one source (e.g. the clinical table).
        right_ids: Identifiers from the other (e.g. imaging folders/files).
        normalizer: Optional explicit ``str -> key`` override used instead of the
            inferred strategies (escape hatch when auto-resolution is ambiguous).
        pattern: Optional regex override; convenience for ``normalizer`` when the
            user supplies a convention after being asked (see
            :func:`pattern_normalizer`).

    Returns:
        An :class:`IdMatch`. The winning strategy maximises confident matches;
        ties favour the earlier (less aggressive) strategy.
    """
    left = [str(x) for x in left_ids]
    right = [str(x) for x in right_ids]

    if normalizer is None and pattern is not None:
        return _explicit_match(pattern, left, right)
    if normalizer is not None:
        return _evaluate("explicit", normalizer, left, right)

    best: IdMatch | None = None
    best_rank: tuple[int, bool, int] = (-1, False, 0)
    for index, (name, fn) in enumerate(_STRATEGIES):
        candidate = _evaluate(name, fn, left, right)
        # Prefer more matches; on a tie prefer the ambiguity-revealing strategy
        # (so a pure-collision case is flagged, not masked by an inert strategy);
        # then the earlier, less aggressive strategy.
        rank = (len(candidate.mapping), candidate.ambiguous, -index)
        if rank > best_rank:
            best, best_rank = candidate, rank
    assert best is not None  # _STRATEGIES is non-empty
    return best
