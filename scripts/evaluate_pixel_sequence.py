r"""Calibrate the BiomedCLIP sequence hint (T1 / T2 / FLAIR) on open brain MR data.

``pixel_second_opinion`` names a sequence from the pixels only when the header
says ``unknown`` or is unsure, and only above a probability threshold. This
script measures how often such a hint is right, on series whose sequence *is*
known (BIDS suffixes, file names, reliable series descriptions), to choose that
threshold. It is a reproducibility artifact, not a unit test.

Two steps::

    # 1. index each dataset (index_dataset, output into a scratch folder), then
    #    score a sample of its series with the shipped model code (needs the
    #    `pixels` extra; CPU only):
    uv run --extra pixels python scripts/evaluate_pixel_sequence.py score \
        --out scratch/eval scratch/idx/upenn-gbm scratch/idx/open_ms_data ...

    # 2. metrics (scikit-learn and statsmodels, not dependencies of the stack):
    uv run --with scikit-learn --with statsmodels \
        python scripts/evaluate_pixel_sequence.py report --out scratch/eval

Labels: the index's ``sequence`` where ``sequence_confidence`` is ``high``, MR
only, no localizers, masks or derived series (ADC maps excepted, as distractors).
T1 with and without contrast both count as T1. DWI, ADC, PD, STIR, SWI, BOLD and
perfusion series are "other": a T1/T2/FLAIR hint on them is a false hint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HINT = ("T1", "T2", "FLAIR")
OTHER = ("DWI", "ADC", "PD", "STIR", "SWI", "bold", "perfusion", "T2star")
NONE = "none"
SEED = 20261114
#: Below this share of right hints a single dataset rules a threshold out.
DATASET_FLOOR = 0.9
#: A dataset is judged alone from this many hints on.
MIN_DATASET_HINTS = 5


def _sample(index_csv: Path, per_class: int, derived: bool = False) -> pd.DataFrame:
    """Up to *per_class* series per gold class, spread over subjects.

    With *derived*, only derived T1/T2/FLAIR (processed copies such as UPenn-GBM's
    skull-stripped CaPTk images), scored as a dataset of their own.
    """
    frame = pd.read_csv(index_csv, dtype=str, keep_default_na=False)
    keep = frame[
        (frame["modality"].isin(["MR", ""]))
        & (frame["object_kind"] == "image")
        & (frame["is_localizer"].str.lower() != "true")
        & (frame["sequence_confidence"] == "high")
        & frame["sequence"].isin([*HINT, *OTHER])
    ].copy()
    is_derived = keep["is_derived"].str.lower() == "true"
    if derived:
        keep = keep[is_derived & keep["sequence"].isin(HINT)].copy()
    else:
        keep = keep[~is_derived | (keep["sequence"] == "ADC")].copy()
    keep["gold"] = keep["sequence"].where(keep["sequence"].isin(HINT), "other")
    picked: list[pd.DataFrame] = []
    rng = np.random.default_rng(SEED)
    for _, group in keep.groupby("gold"):
        shuffled = group.iloc[rng.permutation(len(group))]
        # One series per subject first, then the rest, until per_class.
        first = shuffled.drop_duplicates("subject_id")
        rest = shuffled.drop(first.index)
        picked.append(pd.concat([first, rest]).head(per_class))
    out = pd.concat(picked) if picked else keep.head(0)
    out["eval_dataset"] = index_csv.parent.name + (" (derived)" if derived else "")
    return out


def score(index_dirs: list[Path], out: Path, per_class: int, derived: bool = False) -> None:
    """Sample, render and score every series; write ``scores.csv`` (``scores_derived.csv``)."""
    from medmcp_cohort.engine.pixels import (
        CONFIDENT,
        SEQUENCE_PROMPTS,
        RegionClassifier,
        series_thumbnails,
        to_rgb,
    )

    out.mkdir(parents=True, exist_ok=True)
    sample = pd.concat([_sample(d / "series_index.csv", per_class, derived) for d in index_dirs])
    print(f"{len(sample)} series from {sample['eval_dataset'].nunique()} datasets", flush=True)
    clf = RegionClassifier()
    records: list[dict[str, Any]] = []
    for n, row in enumerate(sample.to_dict("records"), 1):
        arrays = series_thumbnails(row["path"], row["input_kind"], row["series_uid"])
        record: dict[str, Any] = {
            k: row[k] for k in ("eval_dataset", "subject_id", "session_id", "path", "input_kind")
        }
        record.update(sequence=row["sequence"], gold=row["gold"], body_part=row["body_part"])
        if not arrays:
            record["status"] = "unreadable"
            records.append(record)
            continue
        images = [to_rgb(a, "MR") for a in arrays]
        (region,) = clf.classify([images], ["MR"])
        (probs,) = clf.sequence_probabilities([images])
        record.update(
            status="ok",
            pixel_region=region.region,
            pixel_region_p=region.probability,
            head_by_pixels=region.region == "head" and region.probability >= CONFIDENT,
            **{f"p_{k}": probs[k] for k in SEQUENCE_PROMPTS},
        )
        records.append(record)
        if n % 50 == 0:
            print(f"{n}/{len(sample)}", flush=True)
            pd.DataFrame(records).to_csv(
                out / ("scores_derived.csv" if derived else "scores.csv"), index=False
            )
    pd.DataFrame(records).to_csv(
        out / ("scores_derived.csv" if derived else "scores.csv"), index=False
    )


def _predict(frame: pd.DataFrame, threshold: float, variant: str) -> pd.Series:
    """The hint per series: a HINT class at or above *threshold*, else ``none``."""
    hint_cols = [f"p_{k}" for k in HINT]
    if variant == "3-class":
        probs = frame[hint_cols].div(frame[hint_cols].sum(axis=1), axis=0)
    else:
        probs = frame[[c for c in frame.columns if c.startswith("p_")]]
    top = probs.idxmax(axis=1).str.removeprefix("p_")
    best = probs.max(axis=1)
    return top.where(top.isin(HINT) & (best >= threshold), NONE)


def _metrics(gold: pd.Series, pred: pd.Series) -> dict[str, float]:
    from sklearn.metrics import precision_score, recall_score

    return {
        "precision": float(
            precision_score(gold, pred, labels=list(HINT), average="micro", zero_division=0)
        ),
        "coverage": float(
            recall_score(gold, pred, labels=list(HINT), average="micro", zero_division=0)
        ),
        "other_without_hint": float(
            recall_score(gold, pred, labels=[NONE], average="micro", zero_division=0)
        ),
    }


def _hint_counts(gold: pd.Series, pred: pd.Series) -> tuple[int, int]:
    """(right hints, all hints) from scikit-learn's confusion matrix."""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(gold, pred, labels=[*HINT, NONE])
    return int(np.trace(cm[:3, :3])), int(cm[:, :3].sum())


def _acceptable(
    frame: pd.DataFrame, gold: pd.Series, t: float, variant: str, target: float
) -> bool:
    """Wilson lower bound of precision >= *target*, every dataset >= *DATASET_FLOOR*.

    Datasets with fewer than *MIN_DATASET_HINTS* hints at *t* are not judged alone.
    """
    from statsmodels.stats.proportion import proportion_confint

    pred = _predict(frame, t, variant)
    right, n = _hint_counts(gold, pred)
    if n == 0:
        return True  # no hint, no wrong hint
    if proportion_confint(right, n, alpha=0.05, method="wilson")[0] < target:
        return False
    for _, group in frame.groupby("eval_dataset"):
        right, n = _hint_counts(gold[group.index], pred[group.index])
        if n >= MIN_DATASET_HINTS and right < DATASET_FLOOR * n:
            return False
    return True


def _choose(frame: pd.DataFrame, gold: pd.Series, variant: str, target: float) -> float | None:
    """Lowest :func:`_acceptable` threshold above which precision never drops below *target*."""
    grid = np.round(np.arange(0.30, 1.0, 0.01), 2)
    holds = []
    for t in grid:
        right, n = _hint_counts(gold, _predict(frame, float(t), variant))
        holds.append(n == 0 or right >= target * n)
    for i, t in enumerate(grid):
        if all(holds[i:]) and _acceptable(frame, gold, float(t), variant, target):
            return float(t)
    return None


def report(out: Path, target: float) -> None:
    """Accuracy against threshold, the chosen threshold, and a held-out check."""
    from sklearn.metrics import classification_report, confusion_matrix
    from statsmodels.stats.proportion import proportion_confint

    scores = pd.concat(
        [pd.read_csv(p, keep_default_na=False) for p in sorted(out.glob("scores*.csv"))]
    )
    ok = scores[scores["status"] == "ok"].reset_index(drop=True)
    for col in [c for c in ok.columns if c.startswith("p_")] + ["pixel_region_p"]:
        ok[col] = ok[col].astype(float)
    ok["head_by_pixels"] = ok["head_by_pixels"].astype(str) == "True"
    gold = ok["gold"].replace("other", NONE)
    result: dict[str, Any] = {
        "n_scored": len(ok),
        "n_unreadable": int((scores["status"] != "ok").sum()),
        "gold_counts": {str(k): int(v) for k, v in ok["gold"].value_counts().items()},
        "per_dataset": {
            str(d): {str(k): int(v) for k, v in g["gold"].value_counts().items()}
            for d, g in ok.groupby("eval_dataset")
        },
        "head_by_pixels": int(ok["head_by_pixels"].sum()),
        "variants": {},
    }
    lines: list[str] = []
    for variant in ("7-class", "3-class"):
        curve = []
        for t in np.round(np.arange(0.30, 1.0, 0.05), 2):
            m = _metrics(gold, _predict(ok, float(t), variant))
            curve.append({"threshold": float(t), **{k: round(v, 4) for k, v in m.items()}})
        chosen = _choose(ok, gold, variant, target)
        entry: dict[str, Any] = {"curve": curve, "chosen_threshold": chosen}
        if chosen is not None:
            pred = _predict(ok, chosen, variant)
            labels = [*HINT, NONE]
            cm = confusion_matrix(gold, pred, labels=labels)
            entry["confusion_labels"] = labels
            entry["confusion_matrix"] = cm.tolist()
            entry["metrics"] = _metrics(gold, pred)
            n_hints = int(cm[:, :3].sum())
            n_right = int(np.trace(cm[:3, :3]))
            low, high = proportion_confint(n_right, n_hints, alpha=0.05, method="wilson")
            entry["hints"] = {"n": n_hints, "right": n_right, "wilson95": [low, high]}
            entry["report"] = classification_report(
                gold, pred, labels=list(HINT), zero_division=0, output_dict=True
            )
            # Raw "argmax" confusion including the other classes, for the record.
            top = ok[[c for c in ok.columns if c.startswith("p_")]].idxmax(axis=1)
            entry["argmax_by_sequence"] = pd.crosstab(
                ok["sequence"], top.str.removeprefix("p_")
            ).to_dict()
            # Pixel-gated subset: what runs when the header gives no region.
            gated = ok["head_by_pixels"]
            entry["metrics_head_by_pixels"] = _metrics(gold[gated], pred[gated])
            # Held out: choose on all other datasets, measure on this one.
            held: dict[str, Any] = {}
            for name in sorted(ok["eval_dataset"].unique()):
                mask = ok["eval_dataset"] == name
                t = _choose(ok[~mask], gold[~mask], variant, target)
                if t is None:
                    continue
                p = _predict(ok[mask], t, variant)
                held[name] = {"threshold": t, **_metrics(gold[mask], p)}
            entry["leave_one_dataset_out"] = held
            hp = _predict(ok, chosen, variant)
            per_ds = {}
            for name, g in ok.groupby("eval_dataset"):
                per_ds[str(name)] = _metrics(gold[g.index], hp[g.index])
            entry["per_dataset_at_chosen"] = per_ds
        result["variants"][variant] = entry
        lines.append(f"{variant}: chosen threshold {chosen}")
    (out / "report.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print("\n".join(lines))
    print(f"written {out / 'report.json'}")


def main(argv: list[str]) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--per-class", type=int, default=40)
    s.add_argument("--derived", action="store_true", help="derived T1/T2/FLAIR only")
    s.add_argument("index_dirs", type=Path, nargs="+")
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--target", type=float, default=0.95)
    args = parser.parse_args(argv)
    if args.cmd == "score":
        score(args.index_dirs, args.out, args.per_class, args.derived)
    else:
        report(args.out, args.target)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
