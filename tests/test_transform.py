"""transform_table: readers, every step, and the edge cases, on synthetic tables only."""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from medmcp_cohort.engine.transform import (
    apply_steps,
    evaluate,
    parse_expression,
    read_inputs,
    read_one,
)
from medmcp_cohort.tools.transform import transform_table


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


# ── readers ─────────────────────────────────────────────────────────────────────


class TestReaders:
    """Every reader, by suffix."""

    def test_key_value_files_one_row_each_with_their_folder(self, tmp_path: Path) -> None:
        """Info.cfg-style files stack into one row per file; the folder names the subject."""
        for pid, group in (("patient001", "DCM"), ("patient002", "NOR")):
            _write(
                tmp_path / pid / "Info.cfg",
                f"ED: 1\nES: 12\nGroup: {group}\n# note\nHeight = 170.5\n",
            )
        frame, records, warnings = read_inputs(str(tmp_path / "*" / "Info.cfg"))
        assert list(frame["source_folder"]) == ["patient001", "patient002"]
        assert list(frame["Group"]) == ["DCM", "NOR"]
        assert list(frame["Height"]) == ["170.5", "170.5"]
        assert len(records) == 2 and all(len(r["sha256"]) == 64 for r in records)
        assert not warnings

    def test_json_list_object_and_nested_record_list(self, tmp_path: Path) -> None:
        """Json list object and nested record list."""
        listed = _write(tmp_path / "a.json", json.dumps([{"id": 1, "x": {"y": 2}}, {"id": 2}]))
        frame, how = read_one(listed)
        assert list(frame.columns) == ["id", "x.y"] and "list of records" in how
        keyed = _write(tmp_path / "b.json", json.dumps({"c1": {"age": 50}, "c2": {"age": 60}}))
        frame, how = read_one(keyed)
        assert list(frame["key"]) == ["c1", "c2"] and "object of records" in how
        nested = _write(
            tmp_path / "c.json",
            json.dumps({"name": "ds", "training": [{"image": "a"}, {"image": "b"}]}),
        )
        frame, how = read_one(nested)
        assert list(frame["image"]) == ["a", "b"] and "training" in how
        frame, _ = read_one(nested, record_path="training")
        assert len(frame) == 2
        with pytest.raises(ValueError, match="no key"):
            read_one(nested, record_path="validation")

    def test_json_lines(self, tmp_path: Path) -> None:
        """Json lines."""
        path = _write(tmp_path / "a.jsonl", '{"id": 1}\n\n{"id": 2, "z": 3}\n')
        frame, _ = read_one(path)
        assert list(frame["id"]) == [1, 2]

    def test_gzipped_tsv_with_comment_lines(self, tmp_path: Path) -> None:
        """A MAF: '#' header lines skipped, '#' inside a value kept, gzip read."""
        body = (
            "#version 2.4\n#another\n"
            "Hugo_Symbol\tTumor_Sample_Barcode\tNote\nIDH1\tTCGA-02-0001-01A\tx#y\n"
        )
        path = tmp_path / "s1.maf.gz"
        path.write_bytes(gzip.compress(body.encode()))
        frame, how = read_one(path)
        assert list(frame["Hugo_Symbol"]) == ["IDH1"] and frame["Note"].iloc[0] == "x#y"
        assert "2 leading" in how

    def test_csv_with_semicolons_and_decimal_commas(self, tmp_path: Path) -> None:
        """Csv with semicolons and decimal commas."""
        path = _write(tmp_path / "a.csv", "id;vol\na;1,5\nb;2,25\n")
        frame, _ = read_one(path)
        assert list(frame["vol"]) == [1.5, 2.25]

    def test_mixed_schemas_are_stacked_and_reported(self, tmp_path: Path) -> None:
        """Mixed schemas are stacked and reported."""
        _write(tmp_path / "a.csv", "id,x\n1,2\n")
        _write(tmp_path / "b.csv", "id,y\n3,4\n")
        frame, _, warnings = read_inputs(str(tmp_path / "*.csv"))
        assert len(frame) == 2 and {"x", "y"} <= set(frame.columns)
        assert warnings and "x" in warnings[0] and "y" in warnings[0]

    def test_glob_without_match_and_missing_file(self, tmp_path: Path) -> None:
        """Glob without match and missing file."""
        with pytest.raises(FileNotFoundError, match="matches no file"):
            read_inputs(str(tmp_path / "*.csv"))
        with pytest.raises(FileNotFoundError, match="not found"):
            read_inputs(str(tmp_path / "nope.csv"))

    def test_unknown_format(self, tmp_path: Path) -> None:
        """Unknown format."""
        path = _write(tmp_path / "a.csv", "a\n1\n")
        with pytest.raises(ValueError, match="not one of"):
            read_one(path, fmt="parquet")


# ── expressions ─────────────────────────────────────────────────────────────────


class TestDerive:
    """The derive expression parser and evaluator."""

    def test_arithmetic_and_division_by_zero(self) -> None:
        """Arithmetic and division by zero."""
        frame = _frame([{"a": 10, "b": 5}, {"a": 3, "b": 0}, {"a": None, "b": 1}])
        value, zero = evaluate(parse_expression("(a - b) / b", frame.columns), frame)
        assert value.iloc[0] == 1.0 and pd.isna(value.iloc[1]) and pd.isna(value.iloc[2])
        assert zero == 1

    def test_backticked_names_and_string_functions(self) -> None:
        """Backticked names and string functions."""
        frame = _frame([{"Tumor_Sample_Barcode": "TCGA-02-0001-01A-01D", "cases.age": "61"}])
        cols = frame.columns
        assert (
            evaluate(parse_expression("substr(Tumor_Sample_Barcode, 0, 12)", cols), frame)[0].iloc[
                0
            ]
            == "TCGA-02-0001"
        )
        assert (
            evaluate(parse_expression('split(Tumor_Sample_Barcode, "-", 1)', cols), frame)[0].iloc[
                0
            ]
            == "02"
        )
        assert (
            evaluate(
                parse_expression('extract(Tumor_Sample_Barcode, "^(TCGA-..-....)")', cols), frame
            )[0].iloc[0]
            == "TCGA-02-0001"
        )
        assert evaluate(parse_expression("number(`cases.age`) + 1", cols), frame)[0].iloc[0] == 62.0
        assert (
            evaluate(parse_expression('concat(lower("A"), "_", upper("b"))', cols), frame)[0].iloc[
                0
            ]
            == "a_B"
        )

    def test_numeric_functions(self) -> None:
        """Numeric functions."""
        frame = _frame([{"a": 4.0, "b": -1.0}])
        cols = frame.columns
        assert evaluate(parse_expression("sqrt(a) + abs(b)", cols), frame)[0].iloc[0] == 3.0
        assert pd.isna(evaluate(parse_expression("log(b)", cols), frame)[0].iloc[0])
        assert evaluate(parse_expression("max(a, b) - min(a, b)", cols), frame)[0].iloc[0] == 5.0
        assert evaluate(parse_expression("round(a / 3, 2)", cols), frame)[0].iloc[0] == 1.33

    @pytest.mark.parametrize(
        "text",
        [
            "__import__('os').system('true')",
            "a.__class__",
            "a ** 2",
            "a if a else b",
            "[a]",
            "lambda: 1",
            "a < b < 3",
            "open('x')",
            "round(a, digits=2)",
        ],
    )
    def test_anything_else_is_refused(self, text: str) -> None:
        """Anything else is refused."""
        with pytest.raises(ValueError):
            parse_expression(text, ["a", "b"])

    def test_comparisons_logic_and_if_else(self) -> None:
        """Numbers compare as numbers, text as text; missing never compares true."""
        frame = _frame(
            [
                {"grade": "4", "frame": "01", "ED": 1, "sub": "ccRCC"},
                {"grade": "2", "frame": "12", "ED": 1, "sub": "chRCC"},
                {"grade": None, "frame": "01", "ED": 1, "sub": None},
            ]
        )
        cols = frame.columns
        high = evaluate(parse_expression("number(grade) >= 3", cols), frame)[0]
        assert list(high) == [True, False, False]
        phase = evaluate(parse_expression('if_else(number(frame) == ED, "ED", "ES")', cols), frame)[
            0
        ]
        assert list(phase) == ["ED", "ES", "ED"]
        both = evaluate(
            parse_expression('(sub == "ccRCC") and not (number(grade) < 3)', cols), frame
        )[0]
        assert list(both) == [True, False, False]
        either = evaluate(parse_expression('is_null(sub) or sub != "ccRCC"', cols), frame)[0]
        assert list(either) == [False, True, True]

    def test_unknown_column_names_the_known_ones(self) -> None:
        """Unknown column names the known ones."""
        with pytest.raises(ValueError, match=r"unknown column\(s\) \['c'\].*a, b"):
            parse_expression("a + c", ["a", "b"])


# ── steps ───────────────────────────────────────────────────────────────────────


LONG = _frame(
    [
        {"case": "c1", "frame": "ED", "label": 3, "mm3": 150.0},
        {"case": "c1", "frame": "ES", "label": 3, "mm3": 60.0},
        {"case": "c2", "frame": "ED", "label": 3, "mm3": 0.0},
        {"case": "c2", "frame": "ES", "label": 3, "mm3": 0.0},
    ]
)


class TestSteps:
    """Each step on small frames."""

    def test_filter_ops(self) -> None:
        """Filter ops."""
        frame = _frame([{"g": "A", "v": 1}, {"g": "B", "v": 5}, {"g": None, "v": None}])

        def keep(where: Any) -> list[Any]:
            return list(apply_steps(frame, [{"op": "filter", "where": where}]).frame["g"])

        assert keep({"column": "g", "op": "==", "value": "A"}) == ["A"]
        assert keep({"column": "v", "op": ">", "value": 2}) == ["B"]
        assert keep({"column": "v", "op": "between", "value": [0, 1]}) == ["A"]
        assert keep({"column": "g", "op": "in", "value": ["A", "B"]}) == ["A", "B"]
        assert keep({"column": "g", "op": "not_in", "value": ["A"]}) == ["B"]
        assert keep({"column": "g", "op": "contains", "value": "B"}) == ["B"]
        assert len(keep({"column": "g", "op": "is_null"})) == 1
        assert keep(
            [{"column": "g", "op": "not_null"}, {"column": "v", "op": "<=", "value": 1}]
        ) == ["A"]
        assert keep({"column": "g", "op": "!=", "value": "A"}) == ["B"]

    def test_filter_errors(self) -> None:
        """Filter errors."""
        frame = _frame([{"g": "A"}])
        with pytest.raises(ValueError, match="step 1 \\(filter\\): unknown column"):
            apply_steps(frame, [{"op": "filter", "where": {"column": "x", "op": "==", "value": 1}}])
        with pytest.raises(ValueError, match="compares numbers"):
            apply_steps(
                frame, [{"op": "filter", "where": {"column": "g", "op": ">", "value": "A"}}]
            )
        with pytest.raises(ValueError, match="not one of"):
            apply_steps(frame, [{"op": "filter", "where": {"column": "g", "op": "~=", "value": 1}}])

    def test_pivot_then_derive_ratio_with_zero_counted(self) -> None:
        """Pivot then derive ratio with zero counted."""
        run = apply_steps(
            LONG,
            [
                {"op": "pivot", "index": "case", "columns": ["frame", "label"], "values": "mm3"},
                {"op": "derive", "column": "EF", "expression": "(ED_3 - ES_3) / ED_3"},
            ],
        )
        assert list(run.frame.columns) == ["case", "ED_3", "ES_3", "EF"]
        assert run.frame["EF"].iloc[0] == pytest.approx(0.6) and pd.isna(run.frame["EF"].iloc[1])
        assert any("division" in n for n in run.steps[1]["notes"])

    def test_pivot_with_two_index_columns_invents_no_rows(self) -> None:
        """One row per case even when a second index column (the group) rides along."""
        frame = LONG.assign(group=["A", "A", "B", "B"])
        run = apply_steps(
            frame,
            [{"op": "pivot", "index": ["case", "group"], "columns": "frame", "values": "mm3"}],
        )
        assert run.frame.to_dict(orient="records") == [
            {"case": "c1", "group": "A", "ED": 150.0, "ES": 60.0},
            {"case": "c2", "group": "B", "ED": 0.0, "ES": 0.0},
        ]

    def test_pivot_with_two_value_columns(self) -> None:
        """Several values: the value name leads each new column."""
        frame = LONG.assign(voxels=[1, 2, 3, 4])
        run = apply_steps(
            frame,
            [{"op": "pivot", "index": "case", "columns": "frame", "values": ["mm3", "voxels"]}],
        )
        assert list(run.frame.columns) == ["case", "mm3_ED", "mm3_ES", "voxels_ED", "voxels_ES"]

    def test_pivot_collision_needs_an_aggregate(self) -> None:
        """Pivot collision needs an aggregate."""
        dup = pd.concat([LONG, LONG.iloc[[0]]], ignore_index=True)
        with pytest.raises(ValueError, match="share the same"):
            apply_steps(
                dup, [{"op": "pivot", "index": "case", "columns": "frame", "values": "mm3"}]
            )
        run = apply_steps(
            dup,
            [
                {
                    "op": "pivot",
                    "index": "case",
                    "columns": "frame",
                    "values": "mm3",
                    "aggregate": "mean",
                }
            ],
        )
        assert run.frame.loc[0, "ED"] == 150.0 and run.steps[0]["notes"]

    def test_aggregate_any_count_and_column_funcs(self) -> None:
        """Aggregate any count and column funcs."""
        maf = _frame(
            [
                {"patient": "p1", "gene": "IDH1", "vaf": 0.4},
                {"patient": "p1", "gene": "TP53", "vaf": 0.2},
                {"patient": "p2", "gene": "TP53", "vaf": 0.5},
                {"patient": "p2", "gene": "TP53", "vaf": 0.1},
            ]
        )
        run = apply_steps(
            maf,
            [
                {
                    "op": "aggregate",
                    "by": "patient",
                    "values": {
                        "IDH1_mut": {
                            "func": "any",
                            "where": {"column": "gene", "op": "==", "value": "IDH1"},
                        },
                        "TP53_n": {
                            "func": "count",
                            "where": {"column": "gene", "op": "==", "value": "TP53"},
                        },
                        "max_vaf": {"func": "max", "column": "vaf"},
                        "genes": {"func": "nunique", "column": "gene"},
                    },
                }
            ],
        )
        out = run.frame.set_index("patient")
        assert out.loc["p1", "IDH1_mut"] and not out.loc["p2", "IDH1_mut"]
        assert list(out["TP53_n"]) == [1, 2] and list(out["max_vaf"]) == [0.4, 0.5]
        assert list(out["genes"]) == [2, 1] and list(out["n_rows"]) == [2, 2]

    def test_aggregate_errors(self) -> None:
        """Aggregate errors."""
        with pytest.raises(ValueError, match="needs a column"):
            apply_steps(
                LONG, [{"op": "aggregate", "by": "case", "values": {"x": {"func": "mean"}}}]
            )
        with pytest.raises(ValueError, match="must map"):
            apply_steps(LONG, [{"op": "aggregate", "by": "case"}])

    def test_join_reports_duplicates_and_unmatched(self, tmp_path: Path) -> None:
        """Join reports duplicates and unmatched."""
        clinical = _write(tmp_path / "clin.csv", "case_id,age\nc1,50\nc1,51\nc9,70\n")
        run = apply_steps(
            _frame([{"case": "c1"}, {"case": "c2"}]),
            [{"op": "join", "table": str(clinical), "left_on": "case", "right_on": "case_id"}],
        )
        notes = " ".join(run.steps[0]["notes"])
        assert len(run.frame) == 3 and "repeated key" in notes and "no match" in notes
        assert run.inputs and run.inputs[0]["role"] == "join (step 1)"

    def test_join_reduce_first_last_and_aggregate(self, tmp_path: Path) -> None:
        """Reduce cuts the other table to one row per key in the same step."""
        clinical = _write(tmp_path / "clin.csv", "case_id,age,visit\nc1,50,1\nc1,51,2\nc2,60,1\n")
        left = _frame([{"case": "c1"}, {"case": "c2"}])
        join = {"op": "join", "table": str(clinical), "left_on": "case", "right_on": "case_id"}
        first = apply_steps(left, [{**join, "reduce": "first"}])
        assert list(first.frame["age"]) == [50, 60]
        notes = " ".join(first.steps[0]["notes"])
        assert "reduced from 3 to 2" in notes and "repeated key" not in notes
        last = apply_steps(left, [{**join, "reduce": "last"}])
        assert list(last.frame["age"]) == [51, 60]
        agg = apply_steps(
            left,
            [
                {
                    **join,
                    "reduce": {
                        "n_visits": {"func": "count"},
                        "age": {"func": "max", "column": "age"},
                    },
                }
            ],
        )
        assert list(agg.frame["n_visits"]) == [2, 1] and list(agg.frame["age"]) == [51, 60]
        assert "visit" not in agg.frame.columns

    def test_join_reduce_rejects_an_unknown_spec(self, tmp_path: Path) -> None:
        """A reduce that is neither first/last nor aggregates is refused, naming the choices."""
        other = _write(tmp_path / "o.csv", "id,v\n1,a\n")
        with pytest.raises(ValueError, match=r"join\.reduce"):
            apply_steps(
                _frame([{"id": "1"}]),
                [{"op": "join", "table": str(other), "on": "id", "reduce": "median"}],
            )

    def test_join_matches_numbers_and_text_ids(self, tmp_path: Path) -> None:
        """Join matches numbers and text ids."""
        other = _write(tmp_path / "o.csv", "id,v\n1,a\n2,b\n")
        run = apply_steps(
            _frame([{"id": "1"}, {"id": "2"}]),
            [{"op": "join", "table": str(other), "on": "id", "how": "inner"}],
        )
        assert list(run.frame["v"]) == ["a", "b"] and list(run.frame.columns) == ["id", "v"]

    def test_select_drop_rename_sort_distinct_concat(self, tmp_path: Path) -> None:
        """Select drop rename sort distinct concat."""
        more = _write(tmp_path / "m.csv", "case,frame,label,mm3\nc3,ED,3,10\n")
        run = apply_steps(
            LONG,
            [
                {"op": "concat", "tables": [str(more)]},
                {"op": "distinct", "columns": ["case"]},
                {"op": "sort", "by": "case", "ascending": False},
                {"op": "rename", "columns": {"mm3": "volume"}},
                {"op": "drop", "columns": ["label"]},
                {"op": "select", "columns": ["case", "volume"]},
            ],
        )
        assert list(run.frame["case"]) == ["c3", "c2", "c1"] and list(run.frame.columns) == [
            "case",
            "volume",
        ]

    def test_unknown_op_and_malformed_step(self) -> None:
        """Unknown op and malformed step."""
        with pytest.raises(ValueError, match="step 1: op 'explode'"):
            apply_steps(LONG, [{"op": "explode"}])
        with pytest.raises(ValueError, match="step 2 \\(derive\\)"):
            apply_steps(LONG, [{"op": "sort", "by": "case"}, {"op": "derive", "column": "x"}])


# ── the tool ────────────────────────────────────────────────────────────────────


class TestTool:
    """The MCP tool: output, log, refusals."""

    def test_writes_csv_and_log_and_refuses_overwrite(self, tmp_path: Path) -> None:
        """Writes csv and log and refuses overwrite."""
        src = _write(tmp_path / "in.csv", "a,b\n1,2\n3,0\n")
        out = tmp_path / "out" / "r.csv"
        result = transform_table(
            [str(src)], out, steps=[{"op": "derive", "column": "q", "expression": "a / b"}]
        )
        assert result["rows"] == 2 and Path(result["log_path"]).name == "r.transform.json"
        log = json.loads(Path(result["log_path"]).read_text())
        assert log["inputs"][0]["role"] == "input" and len(log["inputs"][0]["sha256"]) == 64
        assert log["steps"][0]["spec"]["expression"] == "a / b"
        assert any("division" in t for t in result["tell_the_user"])
        with pytest.raises(FileExistsError):
            transform_table([str(src)], out)
        assert transform_table([str(src)], out, overwrite=True)["rows"] == 2

    def test_output_must_be_csv_and_not_an_input(self, tmp_path: Path) -> None:
        """Output must be csv and not an input."""
        src = _write(tmp_path / "in.csv", "a\n1\n")
        with pytest.raises(ValueError, match=r"\.csv"):
            transform_table([str(src)], tmp_path / "out.xlsx")
        with pytest.raises(ValueError, match="one of the inputs"):
            transform_table([str(src)], src, overwrite=True)

    def test_empty_result_is_said(self, tmp_path: Path) -> None:
        """Empty result is said."""
        src = _write(tmp_path / "in.csv", "a\n1\n")
        result = transform_table(
            [str(src)],
            tmp_path / "o.csv",
            steps=[{"op": "filter", "where": {"column": "a", "op": ">", "value": 5}}],
        )
        assert result["rows"] == 0 and any("no rows" in t for t in result["tell_the_user"])


# ── dates, join steps, source paths ─────────────────────────────────────────────


class TestDatesJoinStepsSources:
    """Date arithmetic, steps on the joined table, absolute source paths."""

    def test_days_between_add_days_year_and_parse_formats(self) -> None:
        """Dates in two formats; unreadable dates stay empty."""
        frame = _frame(
            [
                {"a": "2020-01-01", "b": "20200111"},
                {"a": "2020-03-01", "b": "20200229"},
                {"a": "not a date", "b": "20200101"},
            ]
        )
        days, _ = evaluate(
            parse_expression("days_between(a, parse_date(b, '%Y%m%d'))", frame.columns), frame
        )
        assert days.iloc[0] == 10 and days.iloc[1] == -1 and pd.isna(days.iloc[2])
        year, _ = evaluate(parse_expression("year(add_days(a, 366))", frame.columns), frame)
        assert year.iloc[0] == 2021 and pd.isna(year.iloc[2])
        years, _ = evaluate(
            parse_expression("days_between(a, '2021-01-01') / 365.25", frame.columns), frame
        )
        assert round(float(years.iloc[0]), 3) == round(366 / 365.25, 3)

    def test_join_steps_derive_the_key_on_the_other_table(self, tmp_path: Path) -> None:
        """A manifest naming the patient inside a code joins in one call."""
        manifest = _write(
            tmp_path / "manifest.tsv",
            "file_name\tcases\nf1.tsv\tP-001;S-1\nf2.tsv\tP-002;S-9\n",
        )
        frame = _frame([{"file": "f1.tsv", "amp": 1}, {"file": "f2.tsv", "amp": 0}])
        step = {
            "op": "join",
            "table": str(manifest),
            "left_on": "file",
            "right_on": "file_name",
            "steps": [
                {"op": "derive", "column": "patient", "expression": "split(cases, ';', 0)"},
                {"op": "select", "columns": ["file_name", "patient"]},
            ],
        }
        run = apply_steps(frame, [step])
        assert list(run.frame["patient"]) == ["P-001", "P-002"]
        assert run.steps[0]["rows_after"] == 2

    def test_join_steps_reject_a_nested_join_and_name_the_step(self, tmp_path: Path) -> None:
        """A join inside join.steps is refused with the step number."""
        other = _write(tmp_path / "o.csv", "id,x\n1,2\n")
        step = {"op": "join", "table": str(other), "on": "id", "steps": [{"op": "join"}]}
        with pytest.raises(ValueError, match=r"step 1 \(join\).*cannot contain another join"):
            apply_steps(_frame([{"id": 1}]), [step])

    def test_source_file_is_absolute_and_source_name_is_the_file(self, tmp_path: Path) -> None:
        """Rows keep the absolute path and the file name of the file they came from."""
        for pid in ("p1", "p2"):
            _write(tmp_path / "deep" / pid / "Info.cfg", "ED: 1\n")
        frame, _, _ = read_inputs(str(tmp_path / "deep" / "*" / "Info.cfg"))
        assert list(frame["source_file"]) == [
            str((tmp_path / "deep" / p / "Info.cfg").resolve()) for p in ("p1", "p2")
        ]
        assert list(frame["source_name"]) == ["Info.cfg", "Info.cfg"]


def test_a_missing_column_names_the_step_that_removed_it() -> None:
    """A step needing a column an earlier step dropped names that step."""
    frame = _frame([{"a": 1, "b": 2, "source_folder": "p1"}])
    steps: list[Mapping[str, Any]] = [
        {"op": "select", "columns": ["a", "b"]},
        {"op": "rename", "columns": {"source_folder": "subject"}},
    ]
    with pytest.raises(ValueError, match=r"'source_folder' was removed by step 1 \(select\)"):
        apply_steps(frame, steps)
