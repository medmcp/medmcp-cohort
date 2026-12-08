"""Joins whose column names clash with earlier joins, and day-first dates."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from medmcp_cohort.engine.date_match import parse_dates
from medmcp_cohort.tools.transform import transform_table


def _tables(tmp_path: Path) -> tuple[Path, Path]:
    """Events that already carry Patient and Patient_joined; therapy starts day-first."""
    events = tmp_path / "events.csv"
    pd.DataFrame(
        {
            "subject": ["S1", "S2", "S3"],
            "baseline_date": ["2014-06-08", "2014-12-05", "2015-01-10"],
            "Patient": ["S1", "S2", "S3"],
            "Patient_joined": ["S1", "S2", "S3"],
        }
    ).to_csv(events, index=False)
    therapy = tmp_path / "therapy.csv"
    # S1 started before baseline, S2 after it (no match), S3 has none.
    pd.DataFrame({"Patient": ["S1", "S2"], "Start": ["06.05.2012", "30.11.2015"]}).to_csv(
        therapy, index=False
    )
    return events, therapy


def test_as_of_join_after_earlier_joins_then_is_null(tmp_path: Path) -> None:
    """The rehearsal call: a 'before' join with left_on/right_on, then is_null on it."""
    events, therapy = _tables(tmp_path)
    result = transform_table(
        [str(events)],
        output_path=tmp_path / "out.csv",
        steps=[
            {
                "op": "join",
                "direction": "before",
                "left_date": "baseline_date",
                "left_on": "subject",
                "right_date": "Start",
                "right_on": "Patient",
                "table": str(therapy),
            },
            {
                "op": "derive",
                "column": "treated",
                "expression": "if_else(is_null(`Start`), 0, 1)",
            },
        ],
    )
    out = pd.read_csv(result["output_path"])
    assert out.columns.is_unique
    assert "Patient_joined_2" in out.columns
    assert out["treated"].tolist() == [1, 0, 0]
    assert out["Start"].tolist()[0] == "2012-05-06"
    assert out["Start_days"].tolist()[0] == -763.0


def test_plain_join_numbers_a_clashing_suffix(tmp_path: Path) -> None:
    """A key join adds Patient_joined_2 next to an existing Patient_joined."""
    events, therapy = _tables(tmp_path)
    result = transform_table(
        [str(events)],
        output_path=tmp_path / "plain.csv",
        steps=[{"op": "join", "left_on": "subject", "right_on": "Patient", "table": str(therapy)}],
    )
    out = pd.read_csv(result["output_path"])
    assert out.columns.is_unique
    assert out["Patient_joined_2"].tolist()[:2] == ["S1", "S2"]


def test_on_with_differently_named_keys_suggests_left_on_right_on(tmp_path: Path) -> None:
    """'on' naming a column only one table has points to left_on / right_on."""
    events, therapy = _tables(tmp_path)
    with pytest.raises(ValueError, match=r"give left_on .* and right_on"):
        transform_table(
            [str(events)],
            output_path=tmp_path / "bad.csv",
            steps=[{"op": "join", "on": "subject", "table": str(therapy)}],
        )


def test_day_month_order_is_read_for_the_whole_column() -> None:
    """Dots are day-first; a number above 12 decides; an ambiguous slash asks."""
    dotted = parse_dates(pd.Series(["06.05.2012", "30.11.2013", ""]))
    assert dotted.dt.strftime("%Y-%m-%d").tolist()[:2] == ["2012-05-06", "2013-11-30"]
    assert pd.isna(dotted.iloc[2])
    us = parse_dates(pd.Series(["05/30/2013", "06/05/2012"]))
    assert us.dt.strftime("%Y-%m-%d").tolist() == ["2013-05-30", "2012-06-05"]
    with pytest.raises(ValueError, match="date_format"):
        parse_dates(pd.Series(["01/02/2020"]))
    with pytest.raises(ValueError, match="mix day-first and month-first"):
        parse_dates(pd.Series(["30/01/2020", "01/30/2020"]))
    iso = parse_dates(pd.Series(["2020-01-02"]))
    assert iso.dt.strftime("%Y-%m-%d").tolist() == ["2020-01-02"]
