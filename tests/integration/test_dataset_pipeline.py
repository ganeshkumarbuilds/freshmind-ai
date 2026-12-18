"""Run explicitly with -m real_data after validating the genuine pinned release."""

import json
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from freshmind.data.acquisition import settings, sha256
from freshmind.data.schema import check_schema

pytestmark = pytest.mark.real_data


def test_real_release_and_projected_split():
    config = settings(Path("configs/dataset.toml"))
    revision = config["revision"]
    root = Path(config["raw_root"]) / revision
    interim = Path(config["interim_root"]) / revision
    result = json.loads((interim / "dataset-manifest.json").read_text())
    assert result["revision"] == revision
    for name, spec in config["files"].items():
        path = root / Path(spec["path"]).name
        assert sha256(path) == spec["sha256"] == result["files"][name]["sha256"]
        with pq.ParquetFile(path) as file:
            check_schema(file.schema_arrow)
            assert file.metadata.num_rows == spec["rows"]
    assert result["train"]["end"] < result["eval_metadata"]["start"]
    assert result["split"]["suitable"] and result["split"]["overlapping_keys"] == 0
    assert result["train"]["rows"] == config["files"]["train"]["rows"]


def test_real_sample_membership_and_dates():
    config = settings(Path("configs/dataset.toml"))
    interim = Path(config["interim_root"]) / config["revision"]
    membership = json.loads((interim / "membership.json").read_text())
    sample = interim / membership["file"]
    assert membership["source_sha256"] == config["files"]["train"]["sha256"]
    assert sha256(sample) == membership["sha256"]
    data = pq.read_table(sample)
    assert data.num_rows == membership["rows"]
    keys = set(
        zip(data["store_id"].to_pylist(), data["product_id"].to_pylist(), strict=True)
    )
    assert keys == set(map(tuple, membership["series"]))
    assert len(keys) == config["sample_count"]
    assert (pc.min(data["dt"]).as_py(), pc.max(data["dt"]).as_py()) == (
        membership["start"],
        membership["end"],
    )
    assert (
        data.select(["store_id", "product_id", "dt"])
        .group_by(["store_id", "product_id", "dt"])
        .aggregate([])
        .num_rows
        == data.num_rows
    )
    for name in ("hours_sale", "hours_stock_status"):
        assert pc.all(pc.equal(pc.list_value_length(data[name]), 24)).as_py()
