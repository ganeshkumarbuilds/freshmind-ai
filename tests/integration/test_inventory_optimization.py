from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from freshmind.features.history import KEY, SALE
from freshmind.reconstruction.loading import verify_artifact


@pytest.mark.real_data
def test_calibrated_full_population_and_simulation_integrity():
    root = Path(__file__).resolve().parents[2] / "data/processed/inventory-v1"
    calibration = root / "calibration"
    m = verify_artifact(calibration)
    assert (
        m["prediction_rows"] == 700000
        and m["label_rows"] == 350000
        and m["inference_rows"] == 100000
    )
    assert m["calibration_dates"] == [
        str(d.date()) for d in pd.date_range("2024-05-30", "2024-06-05")
    ]
    assert max(m["may30_parity"].values()) <= 1e-6
    predictions = pd.read_parquet(calibration / "predictions.parquet")
    labels = pd.read_parquet(calibration / "labels.parquet")
    assert predictions.history_cutoff.eq(
        predictions.target_date - pd.Timedelta(days=1)
    ).all()
    assert (
        labels.target_date.max() == pd.Timestamp("2024-06-05")
        and SALE not in predictions
    )
    assert not predictions.duplicated([*KEY, "target_date", "model"]).any()
    assert not labels.duplicated([*KEY, "target_date"]).any()
    assert predictions.groupby(["target_date", "model"]).size().eq(50000).all()
    final = root / "final"
    assert verify_artifact(final)["rows"] == 100000
    recommendations = pd.read_parquet(final / "recommendations.parquet")
    assert (
        recommendations.target_date.eq(pd.Timestamp("2024-06-06")).all()
        and recommendations.history_cutoff.eq(pd.Timestamp("2024-06-05")).all()
    )
    assert (
        recommendations.groupby("model").size().eq(50000).all()
        and not recommendations.duplicated([*KEY, "target_date", "model"]).any()
    )
    assert SALE not in recommendations and recommendations.recommended_order.ge(0).all()
    for level in (80, 90, 95):
        assert (
            recommendations[f"lower_{level}"] <= recommendations.prediction
        ).all() and (
            recommendations.prediction <= recommendations[f"upper_{level}"]
        ).all()
    quantiles = recommendations[
        [f"quantile_{q}" for q in (10, 25, 50, 75, 90, 95)]
    ].to_numpy()
    assert (np.diff(quantiles, axis=1) >= 0).all()
    np.testing.assert_allclose(
        recommendations.available_inventory,
        recommendations.inventory_position + recommendations.recommended_order,
    )
    for scope, size in [("sample", 100), ("development", 50000)]:
        sim = root / f"simulation-{scope}"
        assert verify_artifact(sim)["series_count"] == size
        scores = pd.read_csv(sim / "metrics.csv")
        np.testing.assert_allclose(
            scores.fulfilled + scores.shortage, scores.demand, rtol=1e-12, atol=1e-8
        )
        np.testing.assert_allclose(
            scores.shortage_cost + scores.surplus_cost,
            scores.total_cost,
            rtol=1e-12,
            atol=1e-8,
        )
        full = scores.query("cohort=='all' and world=='observed_sales_window'")
        assert full.targets.eq(size * 14).all()
