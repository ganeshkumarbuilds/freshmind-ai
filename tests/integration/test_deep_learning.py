from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from freshmind.reconstruction.loading import verify_artifact


@pytest.mark.real_data
def test_verified_training_panel_and_neural_outputs():
    pytest.importorskip("torch")
    from freshmind.deep_learning.pipeline import load_panel
    from freshmind.deep_learning.sequences import batch, fit_scale

    root = Path(__file__).resolve().parents[2]
    panel, flags, members, digest = load_panel(root)
    assert panel.shape == (2, 63, 50000) and flags.shape == (63, 50000)
    assert (panel[1] >= panel[0]).all() and len(members) == 50000
    indices = np.array([0, 1, 2])
    scale = fit_scale(panel[0], 41, indices)
    x, calendar = batch(panel[0], np.full(3, 63), indices, scale)
    assert x.shape == (3, 28, 2) and calendar.shape == (3, 4)
    output = root / "data/processed/deep-learning-v1"
    result = verify_artifact(output / "evaluation")
    assert result["validation_rows"] == 2100000 and result["inference_rows"] == 100000
    forecast = pd.read_parquet(output / "evaluation/may30_predictions.parquet")
    assert forecast.target_date.eq(pd.Timestamp("2024-05-30")).all()
    assert forecast.history_cutoff.eq(pd.Timestamp("2024-05-29")).all()
    assert forecast.source_sha256.eq(digest).all()
    assert forecast.groupby("experiment").size().to_dict() == {
        "DL-A": 50000,
        "DL-B": 50000,
    }
    assert np.isfinite(forecast.prediction).all() and (forecast.prediction >= 0).all()
    assert not forecast.duplicated(
        ["store_id", "product_id", "target_date", "experiment"]
    ).any()
