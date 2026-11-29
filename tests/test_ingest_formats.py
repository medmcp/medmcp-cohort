"""ingest_table reads every format transform_table reads (synthetic tables only)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import anndata as ad
import pytest

from medmcp_cohort.tools.ingest import IngestResult, ingest_table


def _obs(result: IngestResult) -> ad.AnnData:
    return ad.read_h5ad(result["anndata_path"])


def test_json_list_of_records(tmp_path: Path) -> None:
    """A JSON list of records: one subject per record."""
    src = tmp_path / "meta.json"
    src.write_text(json.dumps([{"id": "a", "age": 40}, {"id": "b", "age": 52}]))
    res = ingest_table(src, tmp_path / "w", index_col="id")
    assert res["n_subjects"] == 2 and "age" in res["numeric_features"]


def test_json_object_with_record_path(tmp_path: Path) -> None:
    """Records under a key (an MSD-style dataset.json) need record_path."""
    src = tmp_path / "dataset.json"
    src.write_text(json.dumps({"name": "x", "training": [{"case": "c1"}, {"case": "c2"}]}))
    res = ingest_table(src, tmp_path / "w", index_col="case", record_path="training")
    assert res["n_subjects"] == 2


def test_json_lines_and_gzip(tmp_path: Path) -> None:
    """JSON Lines, gzipped."""
    src = tmp_path / "rows.jsonl.gz"
    src.write_bytes(gzip.compress(b'{"id": "a", "x": 1}\n{"id": "b", "x": 2}\n'))
    res = ingest_table(src, tmp_path / "w", index_col="id")
    assert res["n_subjects"] == 2 and res["numeric_features"] == ["x"]


def test_key_value_file(tmp_path: Path) -> None:
    """A Key: value file is one record."""
    src = tmp_path / "Info.cfg"
    src.write_text("Group: NOR\nHeight: 180.0\nWeight: 75.0\n")
    res = ingest_table(src, tmp_path / "w")
    assert res["n_subjects"] == 1 and set(res["numeric_features"]) == {"Height", "Weight"}


def test_commented_tsv(tmp_path: Path) -> None:
    """A MAF-style table: leading '#' lines are skipped."""
    src = tmp_path / "sample.maf.gz"
    src.write_bytes(gzip.compress(b"#version 2.4\n#x\nHugo_Symbol\tPos\nTP53\t7\nIDH1\t2\n"))
    adata = _obs(ingest_table(src, tmp_path / "w"))
    assert adata.n_obs == 2 and "Hugo_Symbol" in adata.obs.columns


def test_one_column_csv(tmp_path: Path) -> None:
    """A one-column CSV keeps its header and every row (the delimiter sniffer misread it)."""
    src = tmp_path / "ids.csv"
    src.write_text("subject\ns1\ns2\ns3\n")
    adata = _obs(ingest_table(src, tmp_path / "w"))
    assert adata.n_obs == 3 and list(adata.obs.columns) == ["subject"]


def test_semicolon_csv_with_decimal_commas_still_reads(tmp_path: Path) -> None:
    """European CSVs still go through the existing reader (';' and decimal commas)."""
    src = tmp_path / "eu.csv"
    src.write_text("id;age;score\na;40;1,5\nb;52;2,25\n")
    res = ingest_table(src, tmp_path / "w", index_col="id")
    adata = _obs(res)
    scores = adata.to_df()["score"]
    assert res["n_subjects"] == 2 and float(scores.sum()) == pytest.approx(3.75)


def test_missing_file(tmp_path: Path) -> None:
    """A missing file says so."""
    with pytest.raises(FileNotFoundError):
        ingest_table(tmp_path / "nope.json", tmp_path / "w")


def test_missing_tokens_do_not_keep_a_number_column_as_text(tmp_path: Path) -> None:
    """GDC writes a missing value as '--; such a column is still numeric."""
    src = tmp_path / "clinical.tsv"
    src.write_text("case\tage\tsite\nA\t60\tbrain\nB\t'--\tbrain\nC\t71\t'--\n")
    res = ingest_table(src, tmp_path / "w", index_col="case")
    assert res["numeric_features"] == ["age"] and "site" in res["categorical_features"]
