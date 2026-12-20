"""RED/GREEN tests for memory-efficient preprocessing and bundle helpers."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from freshmind.forecasting.inference import load_bundle, predict_batch
from freshmind.forecasting.memory_diagnostics import MemorySnapshot
from freshmind.forecasting.memory_efficient_preprocessing import (
    BoundedLinearModel,
    ExactMedianImputer,
    StreamingStandardScaler,
    estimate_bounded_pipeline_memory,
    make_bounded_linear_model,
    preflight_bounded_pipeline,
    save_linear_model_bundle,
    temporary_memmap_matrix,
)
from freshmind.forecasting.resource_monitor import BudgetExceededError
from freshmind.preprocessing.loading import REVISION

# Justified dtype-aware tolerances defined before numerical comparison runs.
FLOAT32_STATS = {"rtol": 1e-6, "atol": 1e-6}
FLOAT32_TRANSFORM = {"rtol": 1e-5, "atol": 1e-5}
FLOAT64_STATS = {"rtol": 1e-12, "atol": 1e-12}
FLOAT64_TRANSFORM = {"rtol": 1e-11, "atol": 1e-11}
FLOAT32_PREDICTION = {"rtol": 1e-4, "atol": 1e-4}
FLOAT64_PREDICTION = {"rtol": 1e-8, "atol": 1e-8}
FLOAT64_OBJECTIVE = {"rtol": 1e-8, "atol": 1e-8}


def _approx(value, tolerance):
    return pytest.approx(value, rel=tolerance["rtol"], abs=tolerance["atol"])


def _random_with_missing(seed=2026, rows=137, cols=6):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, cols)).astype(np.float32)
    x[rng.random((rows, cols)) < 0.18] = np.nan
    x[:, 0] = 0.0
    x[:, 1] = 4.25
    x[:20, 2] = np.nan
    x[:10, 3] = np.nan
    return x


def _snapshot(*, tree_rss=200_000_000, available=4_000_000_000, complete=True):
    import time

    return MemorySnapshot(
        rss_bytes=tree_rss,
        tree_rss_bytes=tree_rss,
        available_bytes=available,
        peak_wset_bytes=tree_rss,
        child_count=0 if complete else 1,
        timestamp=time.monotonic(),
        inaccessible_children=0 if complete else 1,
        accounting_complete=complete,
    )


def test_exact_median_imputer_matches_simple_imputer_for_odd_even_and_empty_columns():
    rng = np.random.default_rng(21)
    x = rng.normal(size=(31, 5)).astype(np.float32)
    x[0:4, 0] = np.nan  # 27 nonmissing, odd
    x[0:3, 1] = np.nan  # 28 nonmissing, even
    x[:, 2] = np.nan  # all-missing
    x[:, 3] = -7.5  # constant
    x[:, 4] = 0.0
    x[5, 4] = np.nan  # genuine zero median preserved
    reference = SimpleImputer(strategy="median", keep_empty_features=True)
    expected = reference.fit_transform(x)

    imputer = ExactMedianImputer(batch_size=6)
    produced = imputer.fit_transform(x)

    np.testing.assert_allclose(
        imputer.statistics_, reference.statistics_, **FLOAT32_STATS
    )
    assert imputer.statistics_.shape == (5,)
    assert imputer.statistics_[2] == 0.0
    assert imputer.statistics_[3] == -7.5
    assert imputer.statistics_[4] == 0.0
    assert imputer.statistics_[0] == pytest.approx(np.nanmedian(x[:, 0]), rel=1e-6)
    np.testing.assert_allclose(produced, expected, **FLOAT32_TRANSFORM)
    assert produced.dtype == np.float32
    assert not np.isnan(produced).any()


def test_exact_median_imputer_fold_local_temporal_invariance_and_batch_invariance():
    train = _random_with_missing(seed=22, rows=90, cols=5)
    future = train.copy()
    future[:, 0] = 1_000_000.0

    baseline = ExactMedianImputer(batch_size=7).fit(train)
    for batch_size in (1, 2, 17, 90):
        candidate = ExactMedianImputer(batch_size=batch_size).fit(train)
        np.testing.assert_array_equal(candidate.statistics_, baseline.statistics_)
        np.testing.assert_array_equal(
            candidate.transform(future, batch_size=batch_size),
            baseline.transform(future, batch_size=7),
        )
        # Fit source was not modified in place.
        np.testing.assert_array_equal(
            train, _random_with_missing(seed=22, rows=90, cols=5)
        )

    train_preview = train[:45].copy()
    early = ExactMedianImputer().fit(train_preview)
    leaked = ExactMedianImputer().fit(np.vstack([train_preview, future[:45]]))
    assert not np.array_equal(early.statistics_, leaked.statistics_)
    # Transform uses only the fold-local fitted statistics.
    query = train_preview[:1].copy()
    query[:] = np.nan
    np.testing.assert_array_equal(early.transform(query), early.statistics_[None, :])
    np.testing.assert_array_equal(early.transform(future[:45])[:, 0], future[:45, 0])


def test_exact_median_imputer_nonfinite_and_shape_validation():
    imputer = ExactMedianImputer()
    with pytest.raises(ValueError, match="2D|two-dimensional"):
        imputer.fit(np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="infinite|non-finite"):
        imputer.fit(
            np.array([[1.0, np.inf], [2.0, 3.0]])
            * np.array([[1.0, np.inf], [1.0, 1.0]])
        )
    with pytest.raises(ValueError, match="infinite|non-finite"):
        imputer.fit(np.array([[1.0, 2.0], [3.0, 4.0]]) * np.array([[1.0, np.inf]]))
    fitted = ExactMedianImputer().fit(np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValueError, match="infinite|non-finite"):
        fitted.transform(np.array([[1.0, np.inf], [2.0, 3.0]]))
    with pytest.raises(ValueError, match="shape|columns"):
        fitted.transform(np.ones((2, 3)))
    with pytest.raises(ValueError, match="dtype|numeric|floating"):
        ExactMedianImputer().fit(np.array([[1, 2], [3, 4]], dtype=np.int64))
    with pytest.raises(ValueError, match="keep_empty_features"):
        ExactMedianImputer(keep_empty_features=False).fit(np.array([[1.0], [2.0]]))


def test_exact_median_imputer_memmap_input_output_and_feature_names(tmp_path):
    x = _random_with_missing(seed=23, rows=40, cols=4)
    source_path = tmp_path / "source.bin"
    source = np.memmap(source_path, mode="w+", dtype=np.float32, shape=x.shape)
    source[:] = x
    source.flush()
    source._mmap.close()
    read_only = np.memmap(source_path, mode="r", dtype=np.float32, shape=x.shape)
    before = np.array(read_only)

    imputer = ExactMedianImputer(batch_size=5)
    expected = imputer.fit_transform(x)
    output_path = tmp_path / "output.bin"
    output = np.memmap(output_path, mode="w+", dtype=np.float32, shape=x.shape)
    returned = imputer.transform(read_only, output=output, batch_size=3)
    returned.flush()
    assert returned is output
    np.testing.assert_array_equal(np.array(output), expected)
    np.testing.assert_array_equal(np.array(read_only), before)

    frame = pd.DataFrame(x, columns=["a", "b", "c", "d"])
    named = ExactMedianImputer().fit(frame)
    assert list(named.feature_names_in_) == ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="names|order|columns"):
        named.transform(frame[["b", "a", "c", "d"]])
    with pytest.raises(ValueError, match="shape|columns"):
        named.transform(frame.to_numpy()[:, :3])

    with pytest.raises(ValueError, match="output|dtype|shape"):
        imputer.transform(x, output=np.empty((5, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="read-only|writeable|writable"):
        target = np.empty(x.shape, dtype=np.float32)
        target.flags.writeable = False
        imputer.transform(x, output=target)


def test_streaming_scaler_matches_standard_scaler_and_uses_imputed_distribution():
    raw = _random_with_missing(seed=24, rows=120, cols=6)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputed = imputer.fit_transform(raw)
    reference = StandardScaler().fit(imputed)
    expected = reference.transform(imputed)

    ours_imputer = ExactMedianImputer()
    imputed_ours = ours_imputer.fit_transform(raw)
    scaler = StreamingStandardScaler(batch_size=13)
    scaler.fit(imputed_ours, batch_size=11)
    transformed = scaler.transform(imputed_ours, batch_size=9)

    np.testing.assert_allclose(scaler.mean_, reference.mean_, **FLOAT64_STATS)
    np.testing.assert_allclose(scaler.var_, reference.var_, **FLOAT64_STATS)
    np.testing.assert_allclose(scaler.scale_, reference.scale_, **FLOAT64_STATS)
    np.testing.assert_allclose(transformed, expected, **FLOAT32_TRANSFORM)
    assert transformed.dtype == np.float32

    # A column with many NaNs: variance after imputation must reflect filled values.
    original_nonmissing = imputed_ours[:, 2][~np.isnan(raw[:, 2])]
    naive_variance = np.var(original_nonmissing)
    assert not np.isclose(scaler.var_[2], naive_variance, rtol=1e-3)

    from_raw = StreamingStandardScaler(batch_size=7)
    from_raw.fit_from_raw(raw, ours_imputer, batch_size=5)
    np.testing.assert_allclose(from_raw.mean_, reference.mean_, **FLOAT64_STATS)
    np.testing.assert_allclose(from_raw.var_, reference.var_, **FLOAT64_STATS)
    np.testing.assert_allclose(from_raw.scale_, reference.scale_, **FLOAT64_STATS)


def test_streaming_scaler_partial_fit_merge_constant_and_near_constant():
    rng = np.random.default_rng(25)
    x = rng.normal(size=(73, 3)).astype(np.float64)
    x[:, 0] = 5.0
    x[:, 1] = 1.0 + 1e-9 * np.arange(73)

    batched = StreamingStandardScaler()
    for start in range(0, len(x), 17):
        batched.partial_fit(x[start : start + 17])
    full = StreamingStandardScaler().fit(x)
    np.testing.assert_allclose(batched.mean_, full.mean_, **FLOAT64_STATS)
    np.testing.assert_allclose(batched.var_, full.var_, **FLOAT64_STATS)
    np.testing.assert_allclose(batched.scale_, full.scale_, **FLOAT64_STATS)
    assert batched.n_samples_seen_ == 73
    assert full.scale_[0] == 1.0
    assert np.all(np.isfinite(full.transform(x)))
    assert np.var(full.transform(x)[:, 0]) == 0.0
    assert full.scale_[1] > 0

    # Merge helper handles empty side and matches direct stats.
    from freshmind.forecasting.memory_efficient_preprocessing import (
        batch_mean_variance,
        merge_statistics,
    )

    ca, ma, va = batch_mean_variance(x[:20])
    cb, mb, vb = batch_mean_variance(x[20:])
    count, mean, m2 = merge_statistics(ca, ma, va, cb, mb, vb)
    assert count == 73
    np.testing.assert_allclose(mean, x.mean(axis=0), **FLOAT64_STATS)
    np.testing.assert_allclose(m2 / count, x.var(axis=0), **FLOAT64_STATS)
    c0, m0, v0 = merge_statistics(0, np.zeros(3), 0.0, ca, ma, va)
    assert c0 == ca
    np.testing.assert_array_equal(m0, ma)
    np.testing.assert_array_equal(v0, va)


def test_streaming_scaler_rejects_nonfinite_and_wrong_shape_and_memmap_io(tmp_path):
    scaler = StreamingStandardScaler().fit(np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValueError, match="infinite|non-finite"):
        StreamingStandardScaler().fit(np.array([[1.0, np.inf], [3.0, 4.0]]))
    with pytest.raises(ValueError, match="infinite|non-finite"):
        StreamingStandardScaler().partial_fit(np.array([[1.0, np.nan]]))
    with pytest.raises(ValueError, match="shape|columns"):
        scaler.transform(np.ones((2, 3)))
    with pytest.raises(ValueError, match="infinite|non-finite"):
        scaler.transform(np.array([[1.0, np.nan]]))

    source = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 8.0]], dtype=np.float32)
    mm_in = np.memmap(
        tmp_path / "in.bin", mode="w+", dtype=np.float32, shape=source.shape
    )
    mm_in[:] = source
    mm_in.flush()
    mm_out = np.memmap(
        tmp_path / "out.bin", mode="w+", dtype=np.float32, shape=source.shape
    )
    fitted = StreamingStandardScaler().fit(mm_in)
    result = fitted.transform(mm_in, output=mm_out, batch_size=2)
    result.flush()
    assert result is mm_out
    np.testing.assert_allclose(
        np.array(mm_out), StandardScaler().fit_transform(source), **FLOAT32_TRANSFORM
    )
    with pytest.raises(ValueError, match="output|dtype|shape"):
        fitted.transform(source, output=np.empty((2, 2), dtype=np.float32))
    with pytest.raises(
        ValueError, match="dtype|floating|numeric|read-only|writeable|writable"
    ):
        target = np.empty(source.shape, dtype=np.float32)
        target.flags.writeable = False
        fitted.transform(source, output=target)


def test_bounded_linear_model_matches_sklearn_pipeline_ols_and_ridge(tmp_path):
    rng = np.random.default_rng(26)
    x = rng.normal(size=(140, 5)).astype(np.float32)
    x[rng.random(x.shape) < 0.1] = np.nan
    x[0, 0] = 0.0
    y = (
        2.0
        + np.nansum(x, axis=1) * 0.25
        + rng.normal(scale=0.05, size=140).astype(np.float32)
    )

    old_ols = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("model", LinearRegression(fit_intercept=True, positive=False)),
        ]
    ).fit(x, y)
    old_ridge = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]
    ).fit(x, y)

    new_ols = make_bounded_linear_model(
        "linear_regression",
        {"fit_intercept": True, "positive": False},
        feature_names=[f"f{i}" for i in range(5)],
        batch_size=17,
        solver_block_rows=13,
    )
    assert isinstance(new_ols, BoundedLinearModel)
    new_ols.fit(pd.DataFrame(x, columns=list(new_ols.feature_names)), y)
    new_ridge = make_bounded_linear_model("ridge", {"alpha": 1.0})
    new_ridge.fit(x, y)

    np.testing.assert_allclose(
        new_ols.median_statistics_,
        old_ols.named_steps["imputer"].statistics_,
        **FLOAT32_STATS,
    )
    np.testing.assert_allclose(
        new_ols.scaler_mean_, old_ols.named_steps["scaler"].mean_, **FLOAT64_STATS
    )
    np.testing.assert_allclose(
        new_ols.scaler_var_, old_ols.named_steps["scaler"].var_, **FLOAT64_STATS
    )
    np.testing.assert_allclose(
        new_ols.coef_, old_ols.named_steps["model"].coef_, **FLOAT32_PREDICTION
    )
    assert new_ols.intercept_ == _approx(
        old_ols.named_steps["model"].intercept_, FLOAT32_PREDICTION
    )
    old_pred = old_ols.predict(x)
    new_pred = new_ols.predict(x)
    np.testing.assert_allclose(new_pred, old_pred, **FLOAT32_PREDICTION)
    np.testing.assert_array_equal(new_ols.predict(x) < 0, old_pred < 0)

    np.testing.assert_allclose(
        new_ridge.coef_, old_ridge.named_steps["model"].coef_, **FLOAT32_PREDICTION
    )
    assert new_ridge.intercept_ == _approx(
        old_ridge.named_steps["model"].intercept_, FLOAT32_PREDICTION
    )
    np.testing.assert_allclose(
        new_ridge.predict(x), old_ridge.predict(x), **FLOAT32_PREDICTION
    )
    residual = y.astype(float) - new_ridge.predict(x)
    objective = float(residual @ residual + 1.0 * np.sum(new_ridge.coef_**2))
    assert new_ridge.objective_ == _approx(objective, FLOAT64_OBJECTIVE)
    assert new_ridge.residual_sum_squares_ == _approx(
        float(residual @ residual), FLOAT64_OBJECTIVE
    )

    # Batch-wise transform matches dense sklearn preprocessing.
    transformed = new_ols.transform(x, batch_size=11)
    expected_transformed = old_ols.named_steps["scaler"].transform(
        old_ols.named_steps["imputer"].transform(x)
    )
    np.testing.assert_allclose(transformed, expected_transformed, **FLOAT32_TRANSFORM)
    assert transformed.dtype == np.float32
    assert transformed.shape == x.shape


def test_bounded_linear_model_ridge_alphas_rank_deficiency_and_ill_conditioning():
    rng = np.random.default_rng(27)
    base = rng.normal(size=(100, 2))
    x = np.column_stack([base[:, 0], base[:, 0], np.full(100, 2.0), base[:, 1]])
    y = 1.0 + base[:, 0] - 0.5 * base[:, 1] + rng.normal(scale=0.1, size=100)

    for alpha in (0.1, 1.0, 10.0):
        old = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=alpha)),
            ]
        ).fit(x, y)
        new = make_bounded_linear_model("ridge", {"alpha": alpha}, solver_block_rows=19)
        new.fit(x, y)
        old_prediction = old.predict(x)
        np.testing.assert_allclose(new.predict(x), old_prediction, rtol=1e-7, atol=1e-7)
        residual = y - new.predict(x)
        objective = float(residual @ residual + alpha * np.sum(new.coef_**2))
        assert new.objective_ == _approx(objective, FLOAT64_OBJECTIVE)
        assert np.isfinite(new.coef_).all()
        assert new.coef_[0] == pytest.approx(new.coef_[1], rel=1e-10, abs=1e-10)

    old_ols = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("model", LinearRegression(fit_intercept=True, positive=False)),
        ]
    ).fit(x, y)
    new_ols = make_bounded_linear_model(
        "linear_regression", {"fit_intercept": True, "positive": False}
    ).fit(x, y)
    np.testing.assert_allclose(
        new_ols.predict(x), old_ols.predict(x), rtol=1e-7, atol=1e-7
    )
    assert new_ols.rank_ < 4

    # Ill-conditioned near-collinear features remain finite and prediction-stable.
    t = np.linspace(0.0, 1.0, 160)
    ill = np.column_stack([np.sin(5 * np.pi * t), np.sin(5 * np.pi * t) + 1e-6 * t, t])
    y_ill = 3.0 + 2.0 * ill[:, 0] - ill[:, 2] + rng.normal(scale=1e-5, size=160)
    new_ill = make_bounded_linear_model("ridge", {"alpha": 0.1}).fit(ill, y_ill)
    old_ill = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=0.1)),
        ]
    ).fit(ill, y_ill)
    np.testing.assert_allclose(
        new_ill.predict(ill), old_ill.predict(ill), rtol=1e-5, atol=1e-5
    )
    assert np.isfinite(new_ill.coef_).all()
    # Alpha=0.1 caps the smallest singular value of the augmented system, so
    # the condition number is finite but still clearly elevated by collinearity.
    assert new_ill.condition_number_ > 10.0

    # Intercept=False behavior.
    old_no_int = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("model", LinearRegression(fit_intercept=False, positive=False)),
        ]
    ).fit(x, y)
    new_no_int = make_bounded_linear_model(
        "linear_regression", {"fit_intercept": False, "positive": False}
    ).fit(x, y)
    assert new_no_int.intercept_ == 0.0
    np.testing.assert_allclose(
        new_no_int.predict(x), old_no_int.predict(x), rtol=1e-6, atol=1e-6
    )


def test_bounded_linear_model_rejects_invalid_params_nonfinite_and_schema():
    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]], dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    with pytest.raises(ValueError, match="model_type|Unsupported"):
        BoundedLinearModel("support_vector")
    with pytest.raises(ValueError, match="alpha"):
        BoundedLinearModel("ridge")
    with pytest.raises(ValueError, match="positive"):
        BoundedLinearModel("linear_regression", positive=True)
    with pytest.raises(ValueError, match="batch_size|batch"):
        BoundedLinearModel("ridge", alpha=1.0, batch_size=0)
    with pytest.raises(ValueError, match="block_rows"):
        BoundedLinearModel("ridge", alpha=1.0, solver_block_rows=0)
    with pytest.raises(ValueError, match="Unsupported|model"):
        make_bounded_linear_model("random_forest", {})
    with pytest.raises(ValueError, match="parameter|unexpected|alpha|fit_intercept"):
        make_bounded_linear_model("ridge", {"alpha": 1.0, "bad": 2})

    fitted = make_bounded_linear_model(
        "ridge", {"alpha": 1.0}, feature_names=["a", "b"]
    ).fit(x, y)
    with pytest.raises(ValueError, match="names|order"):
        fitted.predict(pd.DataFrame(x, columns=["b", "a"]))
    with pytest.raises(ValueError, match="shape|columns"):
        fitted.predict(np.ones((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="infinite|non-finite"):
        fitted.predict(np.array([[1.0, np.inf]], dtype=np.float32))
    with pytest.raises(ValueError, match="infinite|non-finite"):
        fitted.fit(np.array([[1.0, np.inf], [2.0, 3.0]], dtype=np.float32), y[:2])
    with pytest.raises(ValueError, match="finite|non-finite"):
        fitted.fit(x, np.array([1.0, np.nan, 2.0], dtype=np.float32))
    with pytest.raises(ValueError, match="length|rows"):
        fitted.fit(x, y[:2])
    with pytest.raises(ValueError, match="names|order|feature_names"):
        make_bounded_linear_model(
            "ridge", {"alpha": 1.0}, feature_names=["a", "b"]
        ).fit(pd.DataFrame(x, columns=["a", "c"]), y)
    with pytest.raises(ValueError, match="feature_names|shape|columns"):
        make_bounded_linear_model("ridge", {"alpha": 1.0}, feature_names=["a"]).fit(
            x, y
        )


def test_serialization_roundtrip_bundle_provenance_and_prediction_parity(tmp_path):
    rng = np.random.default_rng(28)
    x = rng.normal(size=(80, 4)).astype(np.float32)
    x[::11, 2] = np.nan
    y = (1.0 + x[:, 0] * 2.0 - x[:, 1]).astype(np.float32)
    names = ["sales_lag_1", "sales_mean_7", "weekday", "weekend"]
    estimator = make_bounded_linear_model(
        "ridge", {"alpha": 0.1}, feature_names=names, solver_block_rows=17
    ).fit(x, y)
    artifact = tmp_path / "bounded-ridge.joblib"
    metadata = {
        "scope": "sample",
        "fold": "fold-1",
        "feature_names": names,
        "feature_schema_version": "1.0",
        "dataset_revision": REVISION,
        "training_cutoff": "2024-05-08",
        "configuration_sha256": "a" * 64,
        "python": "3.11-test",
        "hyperparameters": {"alpha": 0.1},
        "model": "ridge",
        "target": "observed_sales_window",
        "prediction_clipping": "max(0, prediction)",
    }
    metadata_path = save_linear_model_bundle(estimator, artifact, metadata)
    saved_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert saved_meta["model_type"] == "ridge"
    assert saved_meta["feature_names"] == names
    assert saved_meta["training_cutoff"] == "2024-05-08"
    assert saved_meta["configuration_sha256"] == "a" * 64
    assert saved_meta["hyperparameters"] == {"alpha": 0.1}
    assert "numpy" in saved_meta["software"]
    assert "scikit_learn" in saved_meta["software"]
    assert saved_meta["artifact_sha256"]

    loaded_bundle = load_bundle(artifact, names, expected_scope="sample")
    loaded = loaded_bundle.estimator
    np.testing.assert_allclose(loaded.coef_, estimator.coef_, **FLOAT64_PREDICTION)
    np.testing.assert_array_equal(
        loaded.median_statistics_, estimator.median_statistics_
    )
    np.testing.assert_array_equal(loaded.scaler_mean_, estimator.scaler_mean_)
    np.testing.assert_array_equal(loaded.scaler_scale_, estimator.scaler_scale_)
    frame = pd.DataFrame(x, columns=names)
    before_pred, before_clipped = predict_batch(
        type("B", (), {"estimator": estimator, "metadata": {"feature_names": names}})(),
        frame,
    )
    after_pred, after_clipped = predict_batch(loaded_bundle, frame)
    np.testing.assert_allclose(after_pred, before_pred, **FLOAT64_PREDICTION)
    np.testing.assert_array_equal(after_clipped, before_clipped)

    with pytest.raises(ValueError, match="Incompatible|corrupted|names"):
        load_bundle(artifact, list(reversed(names)), expected_scope="sample")
    with pytest.raises(ValueError, match="names|order"):
        loaded.predict(frame[list(reversed(names))])
    with pytest.raises(ValueError, match="scope"):
        load_bundle(artifact, names, expected_scope="development")
    with pytest.raises(ValueError, match="feature_names"):
        save_linear_model_bundle(
            estimator, tmp_path / "bad.joblib", {**metadata, "feature_names": ["x"]}
        )
    with pytest.raises(
        ValueError, match="training_cutoff|configuration_sha256|required"
    ):
        save_linear_model_bundle(
            estimator,
            tmp_path / "bad2.joblib",
            {"feature_names": names, "scope": "sample"},
        )
    # Trusted local joblib round trip directly as well.
    direct = tmp_path / "direct.joblib"
    joblib.dump(estimator, direct)
    restored = joblib.load(direct)
    np.testing.assert_allclose(
        restored.predict(x), estimator.predict(x), **FLOAT64_PREDICTION
    )


def test_bounded_memory_estimate_and_preflight_accounting(tmp_path):
    estimate = estimate_bounded_pipeline_memory(
        100_000, 57, input_is_memmap=True, include_output=True
    )
    components = estimate["components"]
    for key in (
        "live_input_bytes",
        "live_output_bytes",
        "memmap_page_residency_bytes",
        "median_column_workspace_bytes",
        "batch_transformation_bytes",
        "float64_accumulator_bytes",
        "solver_workspace_bytes",
        "serialization_bytes",
        "safety_margin_bytes",
    ):
        assert key in components
        assert components[key] >= 0
    assert components["median_column_workspace_bytes"] == 100_000 * 8
    assert components["live_output_bytes"] == 100_000 * 57 * 4
    assert estimate["total_additional_bytes"] == (
        estimate["subtotal_bytes"] + components["safety_margin_bytes"]
    )
    assert components["safety_margin_bytes"] >= int(0.2 * estimate["subtotal_bytes"])
    smaller = estimate_bounded_pipeline_memory(10_000, 57, input_is_memmap=True)
    assert estimate["total_additional_bytes"] > smaller["total_additional_bytes"]
    wider = estimate_bounded_pipeline_memory(100_000, 57, include_output=False)
    assert wider["total_additional_bytes"] < estimate["total_additional_bytes"]

    # Existing legacy fixed 6x helper remains unchanged and is not used here.
    from freshmind.forecasting.memory_diagnostics import projected_peak_bytes

    assert estimate["components"]["solver_workspace_bytes"] > 0
    assert estimate["components"]["serialization_bytes"] > 0
    assert estimate["total_additional_bytes"] != projected_peak_bytes(100_000, 57)

    snapshot = _snapshot()
    accepted = preflight_bounded_pipeline(snapshot, 100_000, 57)
    assert accepted["resident_tree_rss_bytes"] == snapshot.tree_rss_bytes
    assert accepted["total_projected_peak_bytes"] == (
        snapshot.tree_rss_bytes + accepted["total_additional_bytes"]
    )
    assert accepted["max_process_bytes"] == 2_500_000_000
    assert accepted["min_available_bytes"] == 2_500_000_000

    with pytest.raises(BudgetExceededError, match="available"):
        preflight_bounded_pipeline(_snapshot(available=2_400_000_000), 10_000, 57)
    with pytest.raises(BudgetExceededError, match="accounting"):
        preflight_bounded_pipeline(_snapshot(complete=False), 10_000, 57)
    with pytest.raises(BudgetExceededError, match="Projected|ceiling"):
        preflight_bounded_pipeline(_snapshot(tree_rss=2_480_000_000), 100_000, 57)
    with pytest.raises(ValueError, match="rows|cols|batch|fraction"):
        estimate_bounded_pipeline_memory(0, 2)
    with pytest.raises(ValueError, match="rows|cols|batch|fraction|dtype"):
        estimate_bounded_pipeline_memory(10, 2, batch_rows=True)
    with pytest.raises(ValueError, match="dtype|float"):
        estimate_bounded_pipeline_memory(10, 2, dtype=np.int64)
    with pytest.raises(ValueError, match="safety_fraction"):
        estimate_bounded_pipeline_memory(10, 2, safety_fraction=-0.1)


def test_temporary_memmap_cleans_up_on_success_and_failure(tmp_path):
    path_holder = {}

    with temporary_memmap_matrix((4, 3), dtype=np.float32, directory=tmp_path) as mm:
        path_holder["path"] = Path(mm.filename)
        assert path_holder["path"].is_file()
        mm[:] = 1.0
    assert not path_holder["path"].exists()

    with pytest.raises(RuntimeError, match="boom"):
        with temporary_memmap_matrix((4, 3), directory=tmp_path) as mm:
            path_holder["path"] = Path(mm.filename)
            assert path_holder["path"].is_file()
            raise RuntimeError("boom")
    assert not path_holder["path"].exists()
    assert list(tmp_path.iterdir()) == []

    with pytest.raises(ValueError, match="shape|positive"):
        with temporary_memmap_matrix((0, 3), directory=tmp_path):
            pass
    with pytest.raises(ValueError, match="dtype|float"):
        with temporary_memmap_matrix((3, 3), dtype=np.int64, directory=tmp_path):
            pass
