"""transform_table expressions: what agents write, and the exact fix when it is refused."""

from __future__ import annotations

import pandas as pd
import pytest

from medmcp_cohort.engine.transform import apply_steps, condition_mask, evaluate, parse_expression


def _derive(frame: pd.DataFrame, expression: str) -> pd.Series:
    return evaluate(parse_expression(expression, frame.columns), frame)[0]


@pytest.fixture
def frame() -> pd.DataFrame:
    """Text columns as a clinical export holds them."""
    return pd.DataFrame(
        {
            "Patient": ["7", "12", None],
            "EDSS": ["1,5", "6,0", None],
            "Geschlecht": ["w", "m", "x"],
            "event_days": [None, 300.0, 12.0],
            "visit": ["09.06.2014", "01.02.2016", "15.03.2015"],
            "baseline": ["2014-06-08", "2016-03-01", "2015-01-01"],
        }
    )


def test_null_true_false_literals(frame: pd.DataFrame) -> None:
    """Bare null / true / false (any case) are values."""
    flag = _derive(frame, "if_else(is_null(`event_days`), false, true)")
    assert flag.tolist() == [False, True, True]
    sex = _derive(frame, "if_else(Geschlecht == 'w', 0, if_else(Geschlecht == 'm', 1, NULL))")
    assert sex.tolist()[:2] == [0, 1] and pd.isna(sex.iloc[2])
    assert _derive(frame, "coalesce(event_days, null)").isna().tolist() == [True, False, False]
    assert _derive(frame, "TRUE and not False").tolist() == [True, True, True]


def test_a_column_named_like_a_literal_stays_a_column() -> None:
    """A table with a column called 'true' keeps reading the column."""
    table = pd.DataFrame({"true": [1, 2]})
    assert _derive(table, "true + 1").tolist() == [2, 3]


def test_replace_lpad_and_extract_without_group(frame: pd.DataFrame) -> None:
    """Functions replace and lpad; extract without a group takes the whole match."""
    assert _derive(frame, "number(replace(EDSS, ',', '.'))").tolist()[:2] == [1.5, 6.0]
    padded = _derive(frame, "concat('patient', lpad(extract(Patient, '\\d+'), 2, '0'))")
    assert padded.tolist()[:2] == ["patient07", "patient12"]
    with pytest.raises(ValueError, match="one character"):
        _derive(frame, "lpad(Patient, 3, '00')")


def test_contains_is_a_case_sensitive_substring_test(frame: pd.DataFrame) -> None:
    """contains(text, part): plain text, case-sensitive, false on an empty value."""
    table = pd.DataFrame({"dx": ["RRMS", "SPMS (a.k.a. rrms)", None], "code": ["RR", "SP", "RR"]})
    assert _derive(table, "contains(dx, 'RRMS')").tolist() == [True, False, False]
    assert _derive(table, "contains(lower(dx), 'rrms')").tolist() == [True, True, False]
    assert _derive(table, "contains(dx, '.')").tolist() == [False, True, False]
    assert _derive(table, "contains(dx, code)").tolist() == [True, True, False]
    assert _derive(table, "if_else(contains(dx, 'SP'), 1, 0)").tolist() == [0, 1, 0]
    assert _derive(table, "not contains(dx, 'MS')").tolist() == [False, False, True]
    with pytest.raises(ValueError, match=r"there is no function includes\(\); use contains"):
        _derive(table, "includes(dx, 'MS')")


def test_text_of_a_number_column_pads(frame: pd.DataFrame) -> None:
    """text() of a number() column is text: whole numbers read 7, not 7.0, and lpad works."""
    padded = _derive(frame, "concat('MS', lpad(text(number(extract(Patient, '\\d+'))), 3, '0'))")
    assert padded.tolist()[:2] == ["MS007", "MS012"]
    assert _derive(pd.DataFrame({"v": [1.5, None]}), "text(v)").tolist()[0] == "1.5"


def test_decimal_comma_numbers(frame: pd.DataFrame) -> None:
    """number('1,5') is 1.5; '1,234' (maybe thousands) stays unread."""
    assert _derive(frame, "number(EDSS) >= 6").tolist() == [False, True, False]
    assert pd.isna(_derive(pd.DataFrame({"v": ["1,234"]}), "number(v)").iloc[0])


def test_dates_compare_as_dates(frame: pd.DataFrame) -> None:
    """Two parsed dates compare with < <= > >= ==, also day-first against ISO."""
    out = _derive(frame, "parse_date(visit) > parse_date(baseline)")
    assert out.tolist() == [True, False, True]
    assert _derive(frame, "parse_date(baseline) == parse_date('2014-06-08')").tolist()[0]


def test_filter_compares_two_date_columns_and_a_date(frame: pd.DataFrame) -> None:
    """value_column compares two columns; a date value works on a date column."""
    later = condition_mask(frame, {"column": "visit", "op": ">", "value_column": "baseline"})
    assert later.tolist() == [True, False, True]
    after = condition_mask(frame, {"column": "baseline", "op": ">=", "value": "2015-01-01"})
    assert after.tolist() == [False, True, True]
    with pytest.raises(ValueError, match='"value_column": "baseline" instead of "value"'):
        condition_mask(frame, {"column": "visit", "op": ">", "value": "baseline"})


@pytest.mark.parametrize(
    ("expression", "fix"),
    [
        ("`event_days` is not null", "use not is_null(x) instead of 'x is not null'"),
        ("event_days IS NULL", "use is_null(x) instead of 'x is null'"),
        ("Geschlecht = 'w'", "use == instead of ="),
        ("Geschlecht <> 'w'", "use != instead of <>"),
        ("Geschlecht == 'w' && EDSS == '1'", "use and instead of &&"),
        ("Geschlecht == 'w' || EDSS == '1'", "use or instead of ||"),
        ("!is_null(EDSS)", "use not x instead of !x"),
        ("CASE WHEN EDSS == '1' THEN 1 END", "instead of CASE WHEN"),
        ("if(EDSS == '1', 1, 0)", "use if_else(test, yes, no) instead of if(...)"),
        ("1 if EDSS == '1' else 0", "use if_else(test, yes, no)"),
        ("Geschlecht in ('w', 'm')", "use (x == 'a') or (x == 'b')"),
        ("isnull(EDSS)", "there is no function isnull(); use is_null(x)"),
        ("datediff(visit, baseline)", "use days_between(start, end)"),
        ("trim(EDSS)", "use strip(x)"),
        ("EDSS.replace(',', '.')", "functions are called by name"),
        ("(EDSS == '1') & (Geschlecht == 'w')", "use and / or instead of & / |"),
    ],
)
def test_refusals_name_the_fix(frame: pd.DataFrame, expression: str, fix: str) -> None:
    """Every refused spelling says what to write instead."""
    with pytest.raises(ValueError) as caught:
        parse_expression(expression, frame.columns)
    assert fix in str(caught.value)


def test_quoted_text_is_not_taken_for_an_operator(frame: pd.DataFrame) -> None:
    """'=' or '!' inside a string literal is text."""
    assert _derive(frame, "concat(Geschlecht, '=!')").tolist()[0] == "w=!"


def test_aggregate_min_max_of_dates_stays_dates() -> None:
    """The min / max of a day-first date column are dates, not nanoseconds or empty."""
    visits = pd.DataFrame(
        {"Patient": ["A", "A", "B"], "Datum": ["09.06.2014", "20.10.2025", "16.03.2016"]}
    )
    run = apply_steps(
        visits,
        [
            {
                "op": "aggregate",
                "by": "Patient",
                "values": {
                    "first": {"func": "min", "column": "Datum"},
                    "last": {"func": "max", "column": "Datum"},
                },
            }
        ],
    )
    out = run.frame.set_index("Patient")
    assert pd.Timestamp(out.loc["A", "first"]) == pd.Timestamp("2014-06-09")
    assert pd.Timestamp(out.loc["A", "last"]) == pd.Timestamp("2025-10-20")
