import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor

from freshmind.features.registry import registry
from freshmind.forecasting.inference import (
    ModelBundle,
    load_bundle,
    predict_batch,
    save_bundle,
)
from freshmind.forecasting.memory_efficient_preprocessing import BoundedLinearModel
from freshmind.forecasting.ml_models import (
    MODEL_NAMES,
    candidate_parameters,
    feature_sets,
    make_estimator,
)
from freshmind.forecasting.ml_pipeline import load_configuration
from freshmind.preprocessing.loading import REVISION

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "model,params",
    [
        ("linear_regression", {"fit_intercept": True, "positive": False}),
        *[("ridge", {"alpha": a}) for a in (0.1, 1.0, 10.0)],
    ],
)
def test_factory_uses_bounded_linear_solver(model, params):
    estimator = make_estimator(model, params)
    assert isinstance(estimator, BoundedLinearModel)
    x = np.array([[1.0, np.nan], [2.0, 4.0], [3.0, 4.0], [4.0, 4.0]], dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    estimator.fit(x, y)
    expected = 2.5 + (x[:, 0] - 2.5) * (4 / (4 + params.get("alpha", 0)))
    np.testing.assert_allclose(estimator.predict(x), expected, rtol=1e-6, atol=1e-6)


def test_frozen_feature_sets_are_exact_registry_order():
    config, _ = load_configuration(ROOT)
    features = feature_sets(config)

    assert features["A"] == tuple(
        name for name, definition in registry().items() if definition["family"] == "A"
    )
    assert features["B"] == tuple(registry())
    assert len(features["A"]) == 18
    assert len(features["B"]) == 57
    assert not set(features["B"]).intersection({"store_id", "product_id"})


def test_candidate_budgets_are_bounded_and_models_are_registered():
    config, _ = load_configuration(ROOT)
    expected_counts = {
        "linear_regression": 1,
        "ridge": 3,
        "random_forest": 2,
        "hist_gradient_boosting": 2,
    }

    assert set(MODEL_NAMES) == set(expected_counts)
    assert {
        name: len(candidate_parameters(name, config)) for name in MODEL_NAMES
    } == expected_counts
    assert all(
        candidate["early_stopping"] is False
        for candidate in candidate_parameters("hist_gradient_boosting", config)
    )


def test_linear_preprocessing_is_fold_local_and_preserves_empty_columns():
    estimator = make_estimator("ridge", {"alpha": 1.0})
    train = np.array([[1.0, np.nan], [3.0, np.nan], [5.0, np.nan]])
    estimator.fit(train, np.array([1.0, 3.0, 5.0]))

    imputer = estimator.imputer_
    scaler = estimator.scaler_
    np.testing.assert_array_equal(imputer.statistics_, [3.0, 0.0])
    np.testing.assert_array_equal(scaler.mean_, [3.0, 0.0])
    assert isinstance(estimator, BoundedLinearModel)


def test_histogram_boosting_uses_native_missing_values():
    config, _ = load_configuration(ROOT)
    parameters = candidate_parameters("hist_gradient_boosting", config)[0]
    estimator = make_estimator("hist_gradient_boosting", parameters)

    assert isinstance(estimator, HistGradientBoostingRegressor)
    assert estimator.early_stopping is False


def test_forest_uses_bounded_imputer():
    from freshmind.forecasting.memory_efficient_preprocessing import ExactMedianImputer

    config, _ = load_configuration(ROOT)
    model = make_estimator(
        "random_forest", candidate_parameters("random_forest", config)[0]
    )
    assert isinstance(model.named_steps["imputer"], ExactMedianImputer)


def test_model_bundle_roundtrip_clipping_and_strict_schema(tmp_path):
    features = ("lag", "missing")
    estimator = make_estimator(
        "linear_regression", {"fit_intercept": True, "positive": False}
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 1.0]])
    estimator.fit(x, np.array([-1.0, 0.0, 1.0, 2.0]))
    artifact = tmp_path / "model.joblib"
    save_bundle(
        estimator,
        artifact,
        {
            "scope": "sample",
            "feature_names": list(features),
            "feature_schema_version": "1.0",
            "dataset_revision": REVISION,
        },
    )
    bundle = load_bundle(artifact, features, expected_scope="sample")
    frame = pd.DataFrame({"lag": [-2.0, 2.0], "missing": [0.0, 1.0]})
    prediction, clipped = predict_batch(bundle, frame)

    assert prediction.shape == (2,)
    assert (prediction >= 0).all()
    assert clipped.dtype == bool
    assert int(clipped.sum()) > 0
    with pytest.raises(ValueError, match="names or order"):
        predict_batch(bundle, frame[["missing", "lag"]])
    with pytest.raises(ValueError, match="names or order"):
        predict_batch(bundle, frame.assign(unregistered=1))
    with pytest.raises(ValueError, match="scope"):
        load_bundle(artifact, features, expected_scope="development")


def test_model_bundle_rejects_corrupted_artifact_before_deserialization(tmp_path):
    artifact = tmp_path / "model.joblib"
    estimator = make_estimator("ridge", {"alpha": 1.0})
    estimator.fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    save_bundle(
        estimator,
        artifact,
        {
            "scope": "sample",
            "feature_names": ["lag"],
            "feature_schema_version": "1.0",
            "dataset_revision": REVISION,
        },
    )
    metadata = json.loads(artifact.with_suffix(".json").read_text())
    artifact.write_bytes(b"corrupted")

    assert metadata["artifact_sha256"]
    with pytest.raises(ValueError, match="corrupted"):
        load_bundle(artifact, ["lag"])


class _FixedEstimator:
    def predict(self, matrix):
        return np.array([-1.0, 2.0])[: len(matrix)]


def test_prediction_rejects_infinite_predictors_and_nonfinite_model_output():
    bundle = ModelBundle(_FixedEstimator(), {"feature_names": ["lag"]})
    with pytest.raises(ValueError, match="infinite"):
        predict_batch(bundle, pd.DataFrame({"lag": [np.inf]}))

    class InvalidEstimator:
        def predict(self, matrix):
            return np.full(len(matrix), np.nan)

    invalid = ModelBundle(InvalidEstimator(), {"feature_names": ["lag"]})
    with pytest.raises(ValueError, match="invalid predictions"):
        predict_batch(invalid, pd.DataFrame({"lag": [1.0]}))


def test_prediction_rejects_nonnumeric_predictors():
    bundle = ModelBundle(_FixedEstimator(), {"feature_names": ["lag"]})

    with pytest.raises(ValueError, match="must be numeric"):
        predict_batch(bundle, pd.DataFrame({"lag": ["not numeric"]}))


def test_prediction_batches_preserve_order_and_clipping():
    class Identity:
        def predict(self, matrix):
            assert len(matrix) <= 2
            return matrix[:, 0]

    bundle = ModelBundle(Identity(), {"feature_names": ["lag"]})
    prediction, clipped = predict_batch(
        bundle, pd.DataFrame({"lag": [-2, 1, -1, 3, 0]}), batch_size=2
    )
    np.testing.assert_array_equal(prediction, [0, 1, 0, 3, 0])
    np.testing.assert_array_equal(clipped, [True, False, True, False, False])
