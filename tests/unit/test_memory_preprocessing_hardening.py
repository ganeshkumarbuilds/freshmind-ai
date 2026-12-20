"""Focused validation and error-path coverage for bounded preprocessing."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from freshmind.forecasting import memory_efficient_preprocessing as mep
from freshmind.forecasting.linear_solvers import (
    fit_ols_bounded,
    fit_ridge_bounded,
    streaming_residual_sum_squares,
)
from freshmind.forecasting.memory_efficient_preprocessing import (
    BoundedLinearModel,
    ExactMedianImputer,
    StreamingStandardScaler,
    batch_mean_variance,
    estimate_bounded_pipeline_memory,
    make_bounded_linear_model,
    merge_statistics,
    preflight_bounded_pipeline,
    save_linear_model_bundle,
    temporary_memmap_matrix,
)


def test_linear_solver_validation_and_transform_error_paths():
    with pytest.raises(ValueError, match="non-empty"):
        fit_ols_bounded(np.empty((0, 2)), np.empty(0))
    with pytest.raises(ValueError, match="real numeric"):
        fit_ols_bounded(np.ones((3, 2), dtype=complex), np.ones(3))
    with pytest.raises(ValueError, match="real numeric"):
        fit_ols_bounded(np.ones((3, 2), dtype=object), np.ones(3))
    with pytest.raises(ValueError, match="1D"):
        fit_ols_bounded(np.ones((3, 2)), np.ones((3, 1)))
    with pytest.raises(ValueError, match="real numeric"):
        fit_ols_bounded(np.ones((3, 2)), np.ones(3, dtype=complex))
    with pytest.raises(ValueError, match="alpha"):
        fit_ridge_bounded(np.ones((3, 2)), np.ones(3), alpha="bad")
    with pytest.raises(ValueError, match="fit_intercept"):
        fit_ols_bounded(np.ones((3, 2)), np.ones(3), fit_intercept="yes")
    with pytest.raises(ValueError, match="transform"):
        fit_ols_bounded(np.ones((3, 2)), np.ones(3), transform="not-callable")

    x = np.arange(12, dtype=float).reshape(4, 3)

    def raise_value(_):
        raise ValueError("inside value")

    with pytest.raises(ValueError, match="inside value"):
        fit_ols_bounded(x, np.ones(4), transform=raise_value)

    def raise_runtime(_):
        raise RuntimeError("inside runtime")

    with pytest.raises(ValueError, match="Preprocessing block transform failed"):
        fit_ols_bounded(x, np.ones(4), transform=raise_runtime)
    with pytest.raises(ValueError, match="unexpected shape"):
        fit_ols_bounded(x, np.ones(4), transform=lambda block: block[:, :2])
    with pytest.raises(ValueError, match="real numeric"):
        fit_ols_bounded(
            x,
            np.ones(4),
            transform=lambda block: np.full(block.shape, "x", dtype=object),
        )
    with pytest.raises(ValueError, match="real numeric"):
        fit_ols_bounded(
            x, np.ones(4), transform=lambda block: np.ones(block.shape, dtype=complex)
        )
    with pytest.raises(ValueError, match="non-finite"):
        fit_ols_bounded(
            x,
            np.ones(4),
            transform=lambda block: np.where(block == 0, np.nan, block),
        )

    with pytest.raises(ValueError, match="Coefficient"):
        streaming_residual_sum_squares(x, np.ones(4), np.array([np.nan, 1.0, 1.0]), 0.0)
    with pytest.raises(ValueError, match="Intercept"):
        streaming_residual_sum_squares(x, np.ones(4), np.ones(3), np.nan)
    with pytest.raises(ValueError, match="Design matrix contains non-finite"):
        streaming_residual_sum_squares(
            np.array([[1.0, np.nan], [2.0, 3.0]]), np.ones(2), np.ones(2), 0.0
        )
    with pytest.raises(ValueError, match="Target vector contains non-finite"):
        streaming_residual_sum_squares(
            np.ones((2, 2)), np.array([1.0, np.nan]), np.ones(2), 0.0
        )
    # block_rows=1 exercises padded QR factor accumulation.
    solution = fit_ols_bounded(x, np.arange(4, dtype=float), block_rows=1)
    assert solution.rank_ == 2
    assert np.isfinite(solution.coef_).all()


def test_imputer_and_scaler_validation_edge_paths(tmp_path):
    imputer = ExactMedianImputer()
    with pytest.raises(AttributeError, match="not fitted"):
        imputer.transform(np.ones((2, 2)))
    with pytest.raises(ValueError, match="non-empty"):
        ExactMedianImputer().fit(np.empty((0, 2)))
    with pytest.raises(ValueError, match="unique"):
        ExactMedianImputer().fit(pd.DataFrame(np.ones((2, 2)), columns=["a", "a"]))
    fitted = ExactMedianImputer().fit(
        pd.DataFrame(np.array([[1.0, 2.0], [3.0, 4.0]]), columns=["a", "b"])
    )
    with pytest.raises(ValueError, match="output must be"):
        fitted.transform(np.ones((2, 2)), output=[1, 2, 3, 4])
    with pytest.raises(ValueError, match="output dtype"):
        fitted.transform(np.ones((2, 2)), output=np.empty((2, 2), dtype=np.int64))

    with pytest.raises(ValueError, match="2D"):
        batch_mean_variance(np.ones(3))
    count, mean, m2 = batch_mean_variance(np.empty((0, 3)))
    assert count == 0 and mean.shape == (3,) and m2.shape == (3,)
    with pytest.raises(ValueError, match="shapes"):
        merge_statistics(1, np.ones(2), np.ones(2), 1, np.ones(3), np.ones(3))
    with pytest.raises(ValueError, match="non-negative"):
        merge_statistics(-1, np.ones(2), np.ones(2), 1, np.ones(2), np.ones(2))
    merged = merge_statistics(2, np.ones(2), np.ones(2), 0, np.zeros(2), np.zeros(2))
    assert merged[0] == 2

    with pytest.raises(ValueError, match="booleans"):
        StreamingStandardScaler(with_mean=1)
    with pytest.raises(AttributeError, match="not fitted"):
        StreamingStandardScaler().transform(np.ones((2, 2)))
    broken = StreamingStandardScaler()
    broken.scale_ = None
    broken.mean_ = None
    with pytest.raises(AttributeError, match="not fitted"):
        broken._check_fitted()

    frame = pd.DataFrame(np.ones((3, 2)), columns=["a", "b"])
    scaler = StreamingStandardScaler().fit(frame)
    with pytest.raises(ValueError, match="feature names"):
        scaler.transform(frame[["b", "a"]])
    with pytest.raises(ValueError, match="unexpected number of columns"):
        scaler.partial_fit(np.ones((2, 3)))
    with pytest.raises(ValueError, match="feature names"):
        scaler.partial_fit(pd.DataFrame(np.ones((2, 2)), columns=["b", "a"]))
    with pytest.raises(TypeError, match="imputer"):
        StreamingStandardScaler().fit_from_raw(np.ones((2, 2)), object())
    raw_imputer = ExactMedianImputer().fit(frame)
    raw_scaler = StreamingStandardScaler().fit_from_raw(np.ones((3, 2)), raw_imputer)
    assert list(raw_scaler.feature_names_in_) == ["a", "b"]

    no_mean = StreamingStandardScaler(with_mean=False).fit(
        np.array([[1.0, 2.0], [3.0, 4.0]])
    )
    assert no_mean.mean_ is None
    assert np.allclose(no_mean.transform(np.array([[1.0, 2.0]])), [[1.0, 2.0]])
    no_std = StreamingStandardScaler(with_std=False).fit(
        np.array([[1.0, 2.0], [3.0, 4.0]])
    )
    assert no_std.var_ is None and no_std.scale_ is None
    assert np.allclose(no_std.transform(np.array([[3.0, 4.0]])), [[1.0, 1.0]])

    output = np.empty((2, 2), dtype=np.float32)
    result = StreamingStandardScaler().fit_transform(
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), output=output
    )
    assert result is output
    with pytest.raises(ValueError, match="output dtype"):
        StreamingStandardScaler().fit(np.array([[1.0, 2.0], [3.0, 4.0]])).transform(
            np.array([[1.0, 2.0]], dtype=np.float32),
            output=np.empty((1, 2), dtype=np.int64),
        )


def test_temporary_memmap_cleanup_when_creation_fails(tmp_path, monkeypatch):
    def broken_memmap(*args, **kwargs):
        raise RuntimeError("map failed")

    monkeypatch.setattr(mep.np, "memmap", broken_memmap)
    with pytest.raises(RuntimeError, match="map failed"):
        with temporary_memmap_matrix((2, 2), directory=tmp_path):
            pass
    assert list(tmp_path.iterdir()) == []


def test_memory_estimate_flag_validation_and_memmap_residency():
    with pytest.raises(ValueError, match="include_input"):
        estimate_bounded_pipeline_memory(10, 2, include_input="yes")
    with pytest.raises(ValueError, match="include_output"):
        estimate_bounded_pipeline_memory(10, 2, include_output=1)
    with pytest.raises(ValueError, match="input_is_memmap"):
        estimate_bounded_pipeline_memory(10, 2, input_is_memmap=1)
    with pytest.raises(ValueError, match="output_is_memmap"):
        estimate_bounded_pipeline_memory(10, 2, output_is_memmap=1)
    with pytest.raises(ValueError, match="include_serialization"):
        estimate_bounded_pipeline_memory(10, 2, include_serialization=None)
    with pytest.raises(ValueError, match="safety_fraction"):
        estimate_bounded_pipeline_memory(10, 2, safety_fraction=1.0)
    estimate = estimate_bounded_pipeline_memory(
        10, 2, include_output=True, output_is_memmap=True
    )
    assert estimate["components"]["live_output_bytes"] == 0
    assert estimate["components"]["memmap_page_residency_bytes"] == 10 * 2 * 4
    with pytest.raises(TypeError, match="MemorySnapshot"):
        preflight_bounded_pipeline(object(), 10, 2)


def test_bounded_linear_model_validation_and_io_paths(tmp_path):
    with pytest.raises(ValueError, match="fit_intercept"):
        BoundedLinearModel("ridge", alpha=1.0, fit_intercept=1)
    with pytest.raises(ValueError, match="positive"):
        BoundedLinearModel("ridge", alpha=1.0, positive=1)
    with pytest.raises(ValueError, match="feature_names"):
        BoundedLinearModel("ridge", alpha=1.0, feature_names=[])
    with pytest.raises(ValueError, match="unique"):
        BoundedLinearModel("ridge", alpha=1.0, feature_names=["a", "a"])
    with pytest.raises(ValueError, match="strings"):
        BoundedLinearModel("ridge", alpha=1.0, feature_names=[1])
    unfitted = BoundedLinearModel("ridge", alpha=1.0)
    with pytest.raises(AttributeError, match="not fitted"):
        unfitted.predict(np.ones((2, 2)))
    with pytest.raises(AttributeError, match="not fitted"):
        unfitted.transform(np.ones((2, 2)))
    with pytest.raises(ValueError, match="dictionary"):
        make_bounded_linear_model("ridge", [("alpha", 1.0)])
    with pytest.raises(ValueError, match="Unsupported linear_regression"):
        make_bounded_linear_model("linear_regression", {"bad": 1})
    with pytest.raises(ValueError, match="Unsupported ridge"):
        make_bounded_linear_model("ridge", {"alpha": 1.0, "bad": 1})
    with pytest.raises(ValueError, match="alpha"):
        make_bounded_linear_model("ridge", {})
    with pytest.raises(ValueError, match="alpha"):
        BoundedLinearModel("ridge", alpha=None)

    x = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]], dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    model = make_bounded_linear_model(
        "ridge", {"alpha": 1.0, "fit_intercept": True}, feature_names=["a", "b"]
    ).fit(x, y)
    output = np.empty_like(x)
    assert model.transform(x, output=output) is output
    with pytest.raises(ValueError, match="Predictors must be numeric"):
        model.predict(pd.DataFrame({"a": ["x", "y", "z"], "b": [1.0, 2.0, 3.0]}))
    with pytest.raises(ValueError, match="dtype"):
        model.predict(np.ones((2, 2), dtype=np.int64))
    with pytest.raises(ValueError, match="shape or columns"):
        model.predict(np.ones((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="names or order"):
        model.predict(pd.DataFrame(x, columns=["b", "a"]))

    # Bundle metadata validation.
    valid_metadata = {
        "scope": "sample",
        "feature_names": ["a", "b"],
        "feature_schema_version": "1.0",
        "dataset_revision": "01a4be637d72261d180f14a96c3c1aec8c0c1e1e",
        "training_cutoff": "2024-05-08",
        "configuration_sha256": "b" * 64,
        "python": "3.11-test",
        "model": "ridge",
    }
    with pytest.raises(ValueError, match="fitted"):
        save_linear_model_bundle(unfitted, tmp_path / "bad.joblib", valid_metadata)
    with pytest.raises(ValueError, match="dictionary"):
        save_linear_model_bundle(model, tmp_path / "bad.joblib", [])
    nameless = make_bounded_linear_model("ridge", {"alpha": 1.0}).fit(x, y)
    with pytest.raises(ValueError, match="feature_names"):
        save_linear_model_bundle(nameless, tmp_path / "bad.joblib", valid_metadata)
    with pytest.raises(ValueError, match="model"):
        save_linear_model_bundle(
            model,
            tmp_path / "bad.joblib",
            {**valid_metadata, "model": "linear_regression"},
        )
    # A named model can be persisted and reloaded through the trusted helper.
    metadata_path = save_linear_model_bundle(
        model, tmp_path / "model.joblib", valid_metadata
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["preprocessing_statistics"]["median_statistics_sha256"]
    assert metadata["software"]["python"]


def test_model_feature_names_mismatch_and_dataframe_fit_schema():
    x = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 7.0]], dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    estimator = make_bounded_linear_model(
        "linear_regression",
        {"fit_intercept": True, "positive": False},
        feature_names=["a", "b"],
    )
    with pytest.raises(ValueError, match="feature_names"):
        estimator.fit(pd.DataFrame(x, columns=["b", "a"]), y)
    fitted = estimator.fit(pd.DataFrame(x, columns=["a", "b"]), y)
    assert list(fitted.feature_names_in_) == ["a", "b"]
    # Reordered DataFrame columns are still rejected after fitting.
    other = make_bounded_linear_model("ridge", {"alpha": 1.0}, feature_names=["a", "b"])
    with pytest.raises(ValueError, match="names or order"):
        other.fit(pd.DataFrame(x, columns=["b", "a"]), y)
