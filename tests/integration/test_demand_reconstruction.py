"""Explicit training-prefix integration checks against published Phase 9 artifacts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from freshmind.features.history import KEY, SALE
from freshmind.reconstruction.loading import DATES, verify_artifact

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/processed/reconstruction-v1"
FULL = BASE / "development-2f3e5fabb1-94e951c371"
SAMPLE = BASE / "sample-2f3e5fabb1-94e951c371"
FORECAST = BASE / "forecast-development-features-development-2f3e5fabb1-94e951c371"


@pytest.mark.real_data
def test_sample_full_and_original_labels():
    assert verify_artifact(FULL)["rows"]["hourly_rows"] == 50_400_000
    verify_artifact(SAMPLE)
    replay = ROOT / "data/processed/ml-v1/development-causal-replay-v1"
    verify_artifact(replay)
    with (
        pq.ParquetFile(FULL / "daily.parquet") as full,
        pq.ParquetFile(SAMPLE / "daily.parquet") as sample,
        pq.ParquetFile(replay / "labels.parquet") as original,
    ):
        for i, day in enumerate(DATES):
            observed = full.read_row_group(i).to_pandas()
            subset = sample.read_row_group(i).to_pandas()
            assert observed.local_date.eq(day).all()
            selected = observed.merge(subset[KEY], on=KEY, validate="one_to_one")
            pd.testing.assert_frame_equal(selected, subset)
            if i:
                labels = original.read_row_group(i - 1).to_pandas()
                assert labels[KEY].equals(observed[KEY])
                np.testing.assert_allclose(
                    labels[SALE], observed[SALE], rtol=1e-12, atol=1e-12
                )


@pytest.mark.real_data
def test_full_forecast_contract():
    evaluation = FORECAST / "evaluation"
    record = verify_artifact(evaluation)
    assert (
        record["validation_rows"] == 3_150_000 and record["inference_rows"] == 150_000
    )
    inference = pd.read_parquet(evaluation / "may30_predictions.parquet")
    assert not inference.duplicated([*KEY, "target_date", "experiment"]).any()
    assert inference.target_date.eq(pd.Timestamp("2024-05-30")).all()
    assert inference.training_cutoff.eq(pd.Timestamp("2024-05-29")).all()
    assert inference.history_cutoff.eq(pd.Timestamp("2024-05-29")).all()
    assert SALE not in inference and "reconstructed_demand" not in inference
    assert np.isfinite(inference.prediction).all() and (inference.prediction >= 0).all()
    assert inference.groupby("experiment").size().to_dict() == {
        "A": 50000,
        "B": 50000,
        "C": 50000,
    }
    for experiment in "BC":
        assert (
            verify_artifact(FORECAST / f"fold-0-{experiment}")["training_rows"]
            == 3_100_000
        )
    report = pd.read_csv(evaluation / "metrics.csv")
    rows = report.query("fold == 'pooled' and cohort == 'all'")
    assert rows.targets.eq(1_050_000).all() and rows.coverage_pct.eq(100).all()
    assert rows.set_index("experiment").loc["A", "wape"] == pytest.approx(35.4420354936)
