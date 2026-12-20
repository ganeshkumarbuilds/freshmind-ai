import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from freshmind.data.acquisition import sha256

pytestmark = pytest.mark.real_data


def test_sample_run_reproduces_training_only_artifacts(monkeypatch):
    from freshmind.forecasting.ml_pipeline import build

    root = Path(__file__).resolve().parents[2]
    opened = []
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path.name != "eval.parquet"
        opened.append(path.name)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    artifact = build(root, "sample")
    manifest = json.loads((artifact / "manifest.json").read_bytes())

    assert manifest["status"] == "complete"
    assert manifest["scope"] == "sample"
    assert manifest["dataset_revision"] == "01a4be637d72261d180f14a96c3c1aec8c0c1e1e"
    assert max(fold["validation_end"] for fold in manifest["folds"]) == "2024-05-29"
    assert manifest["output_rows"] == {
        "inference_features": 100,
        "inference_predictions": 800,
        "labels": 6200,
        "predictions": 16800,
        "predictors": 6200,
        "scoring_metadata": 6200,
    }
    assert all(
        sha256(artifact / name) == digest
        for name, digest in manifest["physical"].items()
    )

    labels = pq.read_table(artifact / "labels.parquet", columns=["target_date"])
    assert pd.to_datetime(labels["target_date"].to_pandas()).max() <= pd.Timestamp(
        "2024-05-29"
    )
    inference = pd.read_parquet(artifact / "inference_predictions.parquet")
    assert inference["target_date"].eq(pd.Timestamp("2024-05-30")).all()
    assert inference["prediction"].ge(0).all()
    assert opened and "eval.parquet" not in opened
