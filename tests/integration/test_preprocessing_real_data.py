import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

pytestmark = pytest.mark.real_data


def test_seed_42_preprocessing_is_training_only_and_reconciled(tmp_path, monkeypatch):
    from freshmind.data.acquisition import sha256
    from freshmind.preprocessing.pipeline import preprocess
    from freshmind.preprocessing.schema import DAILY_SCHEMA, HOURLY_SCHEMA

    root = Path(__file__).resolve().parents[2]
    source = (
        root
        / "data"
        / "raw"
        / "freshretailnet-50k"
        / "01a4be637d72261d180f14a96c3c1aec8c0c1e1e"
        / "train.parquet"
    )
    before = sha256(source)
    opened = []
    original = Path.open

    def guarded(path, *args, **kwargs):
        if path.suffix == ".parquet":
            assert path.name != "eval.parquet"
            opened.append(path.name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    result = preprocess(
        root,
        scope="sample",
        cutoff="2024-05-08",
        batch_size=1000,
        output_dir=tmp_path,
    )
    output = Path(result["artifact_directory"])
    daily = pq.ParquetFile(output / "daily.parquet")
    hourly = pq.ParquetFile(output / "hourly.parquet")
    quarantine = pq.ParquetFile(output / "quarantine.parquet")
    manifest = json.loads(
        (output / "preprocessing-manifest.json").read_text(encoding="utf-8")
    )

    assert daily.schema_arrow.equals(DAILY_SCHEMA, check_metadata=True)
    assert hourly.schema_arrow.equals(HOURLY_SCHEMA, check_metadata=True)
    assert daily.metadata.num_rows == 4200
    assert hourly.metadata.num_rows == 67200
    assert quarantine.metadata.num_rows == 0
    assert result["input_rows"] == result["accepted_rows"] + result["rejected_rows"]
    assert result["sales_reconciliation"]["window_sales_match"]
    assert result["sales_reconciliation"]["daily_hourly_rows_match"]
    assert manifest["source_sha256"] == before
    assert sha256(source) == before
    assert opened and "eval.parquet" not in opened
    assert all(Path(path).name != "eval.parquet" for path in opened)
    assert sys.version_info[:2] == (3, 11)
