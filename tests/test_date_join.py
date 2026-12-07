"""Date-window join (transform_table join with a date): hand-checked synthetic cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from medmcp_cohort.engine.date_match import match_by_date, time_axis
from medmcp_cohort.engine.transform import apply_steps
from medmcp_cohort.tools.transform import transform_table


def _vals(series: Any) -> list[Any]:
    """Values with every kind of missing as None."""
    return [None if pd.isna(v) else v for v in series.tolist()]


def _csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


SCANS = pd.DataFrame(
    {
        "sid": ["a", "a", "b", "c", "d"],
        "scan": ["2020-01-10", "2020-06-01", "2020-03-01", "2020-01-01", None],
    }
)
VISITS = [
    {"sid": "a", "visit": "2020-01-01", "edss": 1.0},
    {"sid": "a", "visit": "2020-01-19", "edss": 2.0},
    {"sid": "a", "visit": "2020-05-20", "edss": 3.0},
    {"sid": "b", "visit": "2020-02-20", "edss": 4.0},
    {"sid": "b", "visit": "2020-03-10", "edss": 5.0},
    {"sid": "c", "visit": "2021-01-01", "edss": 6.0},
]


def _join(tmp_path: Path, **step: Any) -> tuple[pd.DataFrame, list[str]]:
    table = _csv(tmp_path / "visits.csv", VISITS)
    spec = {"op": "join", "table": str(table), "on": "sid", "left_date": "scan"}
    spec |= {"right_date": "visit", "within_days": 30} | step
    run = apply_steps(SCANS, [spec])
    return run.frame, run.warnings


class TestDirections:
    """Nearest, last before, first after: matched date and signed distance."""

    def test_nearest_tie_goes_to_the_earlier_date(self, tmp_path: Path) -> None:
        """2020-01-10 is 9 days after 01-01 and 9 before 01-19: the earlier one wins."""
        frame, notes = _join(tmp_path, direction="nearest")
        assert _vals(frame["visit"]) == ["2020-01-01", "2020-05-20", "2020-03-10", None, None]
        assert list(frame["visit_days"].iloc[:3]) == [-9.0, -12.0, 9.0]
        assert list(frame["edss"].iloc[:3]) == [1.0, 3.0, 5.0]
        joined = " ".join(notes)
        assert "3 of 5 row(s) matched the nearest 'visit'" in joined
        assert "1 row(s) found no 'visit' within 30 days" in joined
        assert "1 row(s) of this table have no readable 'scan'" in joined
        assert "1 row(s) were as far from an earlier as from a later 'visit'" in joined

    def test_before_takes_the_last_visit_at_or_before(self, tmp_path: Path) -> None:
        """Subject b, scan on 2020-03-01: 2020-02-20 is 10 days before (2020 is a leap year)."""
        frame, _ = _join(tmp_path, direction="before")
        assert list(frame["visit"].iloc[:3]) == ["2020-01-01", "2020-05-20", "2020-02-20"]
        assert list(frame["visit_days"].iloc[:3]) == [-9.0, -12.0, -10.0]

    def test_after_takes_the_first_visit_at_or_after(self, tmp_path: Path) -> None:
        """Nothing within 30 days after a's June scan."""
        frame, notes = _join(tmp_path, direction="after")
        assert _vals(frame["visit"])[:3] == ["2020-01-19", None, "2020-03-10"]
        assert frame["visit_days"].tolist()[0] == 9.0
        assert "2 row(s) found no 'visit' within 30 days" in " ".join(notes)

    def test_window_edges_are_inclusive(self) -> None:
        """Exactly 30 days away matches within 30; 31 days does not."""
        left = pd.DataFrame({"k": ["x", "y"], "t": ["2021-01-31", "2021-02-01"]})
        right = pd.DataFrame({"k": ["x", "y"], "u": ["2021-01-01", "2021-01-01"]})
        got = match_by_date(
            left, right, left_on=["k"], right_on=["k"], left_date="t", right_date="u", within=30
        )
        assert got.frame["u_days"].tolist()[0] == -30.0
        assert pd.isna(got.frame["u_days"].tolist()[1])
        assert got.n_matched == 1

    def test_same_day_false_skips_an_exact_match(self) -> None:
        """E.g. a visit strictly before the scan."""
        left = pd.DataFrame({"k": ["x"], "t": ["2021-01-10"]})
        right = pd.DataFrame({"k": ["x", "x"], "u": ["2021-01-05", "2021-01-10"]})
        kw: dict[str, Any] = {"left_on": ["k"], "right_on": ["k"], "left_date": "t"}
        kw |= {"right_date": "u", "direction": "before"}
        assert match_by_date(left, right, **kw).frame["u"].tolist() == ["2021-01-10"]
        strict = match_by_date(left, right, same_day=False, **kw)
        assert strict.frame["u"].tolist() == ["2021-01-05"]

    def test_no_window_matches_any_distance(self) -> None:
        """within=None: the nearest one, however far."""
        left = pd.DataFrame({"k": ["x"], "t": ["2021-01-01"]})
        right = pd.DataFrame({"k": ["x"], "u": ["2025-01-01"]})
        got = match_by_date(
            left, right, left_on=["k"], right_on=["k"], left_date="t", right_date="u"
        )
        assert got.frame["u_days"].tolist() == [1461.0]


class TestShapes:
    """Keys, clashing names, repeats, number axes."""

    def test_keys_are_compared_as_text(self) -> None:
        """Subject 7 matches "7"; another subject's visit never matches."""
        left = pd.DataFrame({"k": [7, 8], "t": ["2021-01-01", "2021-01-01"]})
        right = pd.DataFrame({"id": ["7", "9"], "u": ["2021-01-02", "2021-01-01"]})
        got = match_by_date(
            left, right, left_on=["k"], right_on=["id"], left_date="t", right_date="u", within=5
        )
        assert _vals(got.frame["u"]) == ["2021-01-02", None]
        assert _vals(got.frame["id"]) == ["7", None]

    def test_same_date_name_gets_the_suffix(self, tmp_path: Path) -> None:
        """Both tables call it date: the matched one is date_joined."""
        left = pd.DataFrame({"sid": ["a"], "date": ["2020-01-10"]})
        table = _csv(tmp_path / "v.csv", [{"sid": "a", "date": "2020-01-12", "edss": 2}])
        step = {"op": "join", "table": str(table), "on": "sid", "date": "date"}
        frame = apply_steps(left, [step | {"within_days": 7}]).frame
        assert frame.columns.tolist() == ["sid", "date", "date_joined", "edss", "date_days"]
        assert frame["date_days"].tolist() == [2.0]

    def test_repeated_key_and_date_takes_the_first_in_file_order(self) -> None:
        """Two visits on one day: the first row is used, and that is said."""
        left = pd.DataFrame({"k": ["x"], "t": ["2021-01-01"]})
        right = pd.DataFrame({"k": ["x", "x"], "u": ["2021-01-01"] * 2, "v": [1, 2]})
        got = match_by_date(
            left, right, left_on=["k"], right_on=["k"], left_date="t", right_date="u"
        )
        assert got.frame["v"].tolist() == [1]
        assert any("repeat a key" in n for n in got.notes)

    def test_week_numbers_match_in_their_own_unit(self) -> None:
        """A number axis (weeks since surgery) is matched as numbers."""
        left = pd.DataFrame({"p": ["P1", "P1"], "week": [44, 60]})
        right = pd.DataFrame({"p": ["P1", "P1"], "wk": [43, 52]})
        got = match_by_date(
            left, right, left_on=["p"], right_on=["p"], left_date="week", right_date="wk", within=2
        )
        assert got.axis == "number"
        assert got.frame["wk"].tolist()[0] == 43 and pd.isna(got.frame["wk"].tolist()[1])
        assert got.frame["wk_offset"].tolist()[0] == -1.0

    def test_eight_digit_numbers_are_dates(self) -> None:
        """20200301 is a date, so the distance is in days, not in units."""
        series, axis = time_axis(pd.Series([20200301, 20200228]))
        assert axis == "date"
        assert (series.iloc[0] - series.iloc[1]).days == 2

    def test_date_format(self) -> None:
        """Day-first dates with date_format."""
        left = pd.DataFrame({"k": ["x"], "t": ["03.02.2020"]})
        right = pd.DataFrame({"k": ["x"], "u": ["01.02.2020"]})
        got = match_by_date(
            left,
            right,
            left_on=["k"],
            right_on=["k"],
            left_date="t",
            right_date="u",
            date_format="%d.%m.%Y",
        )
        assert got.frame["u"].tolist() == ["2020-02-01"] and got.frame["u_days"].tolist() == [-2.0]

    def test_dates_against_numbers_is_an_error(self) -> None:
        """One column dates, the other numbers."""
        left = pd.DataFrame({"k": ["x"], "t": ["2020-01-01"]})
        right = pd.DataFrame({"k": ["x"], "u": [3]})
        with pytest.raises(ValueError, match="pass axis"):
            match_by_date(left, right, left_on=["k"], right_on=["k"], left_date="t", right_date="u")


class TestExclusionPattern:
    """An event within N days before a date, e.g. corticosteroids before the scan."""

    def test_steroid_within_30_days_before_the_scan(self, tmp_path: Path) -> None:
        """Join the last steroid date before each scan within 30 days, then keep is_null."""
        scans = pd.DataFrame(
            {"sid": ["a", "b", "c", "d"], "scan": ["2020-03-01"] * 4},
        )
        steroids = _csv(
            tmp_path / "steroids.csv",
            [
                {"sid": "a", "given": "2020-02-15"},  # 15 days before: excluded
                {"sid": "b", "given": "2020-01-01"},  # 60 days before: kept
                {"sid": "c", "given": "2020-03-05"},  # after the scan: kept
                {"sid": "d", "given": "2020-01-31"},  # exactly 30 days before: excluded
            ],
        )
        run = apply_steps(
            scans,
            [
                {
                    "op": "join",
                    "table": str(steroids),
                    "on": "sid",
                    "left_date": "scan",
                    "right_date": "given",
                    "direction": "before",
                    "within_days": 30,
                },
                {"op": "filter", "where": {"column": "given_days", "op": "is_null"}},
            ],
        )
        assert run.frame["sid"].tolist() == ["b", "c"]
        assert run.steps[1]["rows_before"] == 4 and run.steps[1]["rows_after"] == 2


class TestStep:
    """The join step's options and refusals."""

    def test_inner_drops_unmatched_rows(self, tmp_path: Path) -> None:
        """how=inner keeps only matched rows."""
        frame, notes = _join(tmp_path, how="inner")
        assert len(frame) == 3
        assert "and were dropped" in " ".join(notes)

    def test_columns_and_distance_column(self, tmp_path: Path) -> None:
        """The columns option keeps some of the other table; distance_column names the distance."""
        frame, _ = _join(tmp_path, columns=["edss"], distance_column="gap")
        assert frame.columns.tolist() == ["sid", "scan", "visit", "edss", "gap"]

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            ({"reduce": "first"}, "leave out reduce"),
            ({"how": "outer"}, "how must be left or inner"),
            ({"direction": "closest"}, "direction must be one of"),
            ({"within_days": -1}, "within must be"),
        ],
    )
    def test_refusals(self, tmp_path: Path, extra: dict[str, Any], message: str) -> None:
        """Malformed date joins name the problem."""
        with pytest.raises(ValueError, match=message):
            _join(tmp_path, **extra)

    def test_through_the_tool(self, tmp_path: Path) -> None:
        """transform_table writes the matched date and distance; the log has the notes."""
        scans = _csv(tmp_path / "scans.csv", SCANS.to_dict("records"))
        visits = _csv(tmp_path / "visits.csv", VISITS)
        result = transform_table(
            [str(scans)],
            tmp_path / "out.csv",
            steps=[
                {
                    "op": "join",
                    "table": str(visits),
                    "on": "sid",
                    "left_date": "scan",
                    "right_date": "visit",
                    "within_days": 30,
                }
            ],
        )
        written = pd.read_csv(result["output_path"])
        assert written["visit_days"].tolist()[:3] == [-9.0, -12.0, 9.0]
        assert any("3 of 5 row(s) matched" in n for n in result["steps"][0]["notes"])

    def test_default_output_follows_the_file_convention(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Left out, the joined table goes to results/medmcp/cohort with a sidecar."""
        workspace = (tmp_path / "ws").resolve()
        data = workspace / "data"
        data.mkdir(parents=True)
        monkeypatch.setenv("MEDMCP_WORKSPACE", str(workspace))
        scans = _csv(data / "scans.csv", SCANS.to_dict("records"))
        visits = _csv(data / "visits.csv", VISITS)
        step = {
            "op": "join",
            "table": str(visits),
            "on": "sid",
            "left_date": "scan",
            "right_date": "visit",
            "within_days": 30,
        }
        result = transform_table([str(scans)], steps=[step])
        results = workspace / "results" / "medmcp" / "cohort"
        assert Path(result["output_path"]) == results / "scans_transformed.csv"
        assert result["sidecar_path"] == str(results / "scans_transformed.json")
        record = json.loads((results / "scans_transformed.json").read_text(encoding="utf-8"))
        assert record["Sources"] == [str(scans), str(visits)]
        assert record["Parameters"]["steps"] == [step]
        assert sorted(p.name for p in data.iterdir()) == ["scans.csv", "visits.csv"]
