"""RED/GREEN tests for bounded-memory linear solvers."""

from __future__ import annotations

import numpy as np
import pytest

from freshmind.forecasting.linear_solvers import (
    LinearSolution,
    fit_ols_bounded,
    fit_ridge_bounded,
    streaming_residual_sum_squares,
)

# Justified dtype-aware tolerances defined before running numerical comparisons.
# Float64 synthetic systems are well-conditioned enough for near-machine precision.
TOL_FLOAT64_PRED = {"rtol": 1e-8, "atol": 1e-8}
TOL_FLOAT64_COEF = {"rtol": 1e-7, "atol": 1e-7}
TOL_OBJECTIVE = {"rtol": 1e-8, "atol": 1e-8}
TOL_ILL_CONDITIONED = {"rtol": 1e-4, "atol": 1e-4}


def _approx(value, tolerance):
    return pytest.approx(value, rel=tolerance["rtol"], abs=tolerance["atol"])


def _reference_ols(x, y, fit_intercept=True):
    design = np.column_stack([x, np.ones(len(x))]) if fit_intercept else x
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    coef = beta[: x.shape[1]]
    intercept = float(beta[-1]) if fit_intercept else 0.0
    residual = y - (x @ coef + intercept)
    sse = float(residual @ residual)
    return coef, intercept, sse, float(np.linalg.norm(residual))


def _reference_ridge(x, y, alpha, fit_intercept=True):
    k = x.shape[1] + (1 if fit_intercept else 0)
    design = np.column_stack([x, np.ones(len(x))]) if fit_intercept else x
    penalty = np.zeros((x.shape[1], k), dtype=float)
    penalty[np.arange(x.shape[1]), np.arange(x.shape[1])] = np.sqrt(alpha)
    augmented = np.vstack([design, penalty])
    target = np.concatenate([y, np.zeros(x.shape[1])])
    beta, *_ = np.linalg.lstsq(augmented, target, rcond=None)
    coef = beta[: x.shape[1]]
    intercept = float(beta[-1]) if fit_intercept else 0.0
    residual = y - (x @ coef + intercept)
    objective = float(residual @ residual + alpha * np.sum(coef**2))
    return coef, intercept, objective


def test_full_rank_ols_matches_reference_and_is_block_size_invariant():
    rng = np.random.default_rng(20260508)
    x = rng.normal(size=(257, 7))
    y = (
        1.5
        + x @ np.array([0.5, -1.2, 0.0, 2.0, 0.3, -0.7, 1.1])
        + rng.normal(scale=0.05, size=257)
    )
    ref_coef, ref_intercept, ref_sse, ref_rnorm = _reference_ols(x, y)

    full = fit_ols_bounded(x, y, fit_intercept=True, block_rows=257)
    blocked = fit_ols_bounded(x, y, fit_intercept=True, block_rows=16)

    for solution in (full, blocked):
        assert isinstance(solution, LinearSolution)
        assert solution.model_type == "linear_regression"
        assert solution.rank_ == 8
        assert solution.n_rows_ == 257
        assert solution.n_features_ == 7
        np.testing.assert_allclose(solution.coef_, ref_coef, **TOL_FLOAT64_COEF)
        assert solution.intercept_ == _approx(ref_intercept, TOL_FLOAT64_COEF)
        assert solution.residual_sum_squares_ == _approx(ref_sse, TOL_OBJECTIVE)
        assert solution.objective_ == _approx(ref_sse, TOL_OBJECTIVE)
        assert np.sqrt(solution.residual_sum_squares_) == _approx(
            ref_rnorm, TOL_OBJECTIVE
        )
        assert solution.singular_values_.shape == (8,)
        assert solution.condition_number_ > 1.0
    np.testing.assert_allclose(full.coef_, blocked.coef_, **TOL_FLOAT64_COEF)
    assert full.residual_sum_squares_ == _approx(
        blocked.residual_sum_squares_, TOL_OBJECTIVE
    )


def test_ols_without_intercept_matches_reference():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(120, 4))
    y = x @ np.array([1.0, -2.0, 0.5, 3.0]) + rng.normal(scale=0.1, size=120)
    ref_coef, ref_intercept, ref_sse, _ = _reference_ols(x, y, fit_intercept=False)
    solution = fit_ols_bounded(x, y, fit_intercept=False, block_rows=23)

    assert solution.intercept_ == 0.0
    assert solution.rank_ == 4
    np.testing.assert_allclose(solution.coef_, ref_coef, **TOL_FLOAT64_COEF)
    assert solution.residual_sum_squares_ == _approx(ref_sse, TOL_OBJECTIVE)


def test_rank_deficient_duplicate_and_constant_columns_preserve_predictions_and_objective():
    rng = np.random.default_rng(12)
    base = rng.normal(size=(150, 2))
    x = np.column_stack(
        [
            base[:, 0],
            base[:, 1],
            base[:, 0],
            np.full(150, 3.5),
            2.0 * base[:, 1] - base[:, 0],
        ]
    )
    y = 0.7 + 1.5 * base[:, 0] - 0.4 * base[:, 1] + rng.normal(scale=0.05, size=150)
    ref_coef, ref_intercept, ref_sse, _ = _reference_ols(x, y)
    reference_predictions = x @ ref_coef + ref_intercept

    solution = fit_ols_bounded(x, y, fit_intercept=True, block_rows=31)

    assert solution.rank_ < x.shape[1]
    assert np.isfinite(solution.coef_).all()
    predictions = x @ solution.coef_ + solution.intercept_
    np.testing.assert_allclose(predictions, reference_predictions, **TOL_FLOAT64_PRED)
    assert solution.residual_sum_squares_ == _approx(ref_sse, TOL_OBJECTIVE)


def test_ill_conditioned_ols_is_stable_and_emits_no_warnings():
    rng = np.random.default_rng(13)
    t = np.linspace(0.0, 1.0, 400)
    base = np.column_stack(
        [
            np.sin(6 * np.pi * t),
            np.cos(4 * np.pi * t),
            np.exp(-t),
            t**2,
        ]
    )
    x = base + rng.normal(scale=1e-7, size=base.shape)
    y = 1.0 + base @ np.array([2.0, -1.0, 0.5, 3.0]) + rng.normal(scale=1e-5, size=400)
    ref_coef, ref_intercept, ref_sse, _ = _reference_ols(x, y)
    reference_predictions = x @ ref_coef + ref_intercept

    with np.errstate(all="raise"):
        solution = fit_ols_bounded(x, y, fit_intercept=True, block_rows=47)

    assert solution.rank_ == x.shape[1] + 1
    assert np.isfinite(solution.coef_).all()
    np.testing.assert_allclose(
        x @ solution.coef_ + solution.intercept_,
        reference_predictions,
        **TOL_ILL_CONDITIONED,
    )
    assert solution.residual_sum_squares_ == pytest.approx(ref_sse, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("alpha", [0.1, 1.0, 10.0])
def test_ridge_matches_reference_across_configured_alphas(alpha):
    rng = np.random.default_rng(14)
    x = rng.normal(size=(211, 6))
    y = (
        -0.5
        + x @ np.array([1.0, -2.0, 0.0, 0.4, 3.0, -1.5])
        + rng.normal(scale=0.2, size=211)
    )
    ref_coef, ref_intercept, ref_objective = _reference_ridge(x, y, alpha)

    solution = fit_ridge_bounded(x, y, alpha=alpha, fit_intercept=True, block_rows=37)

    assert solution.model_type == "ridge"
    assert solution.alpha_ == alpha
    assert solution.rank_ == x.shape[1] + 1
    np.testing.assert_allclose(solution.coef_, ref_coef, **TOL_FLOAT64_COEF)
    assert solution.intercept_ == _approx(ref_intercept, TOL_FLOAT64_COEF)
    assert solution.objective_ == _approx(ref_objective, TOL_OBJECTIVE)
    residual = y - (x @ solution.coef_ + solution.intercept_)
    assert solution.residual_sum_squares_ == _approx(
        float(residual @ residual), TOL_OBJECTIVE
    )


def test_ridge_intercept_is_unpenalized_and_intercept_false_supported():
    rng = np.random.default_rng(15)
    x = rng.normal(size=(90, 3))
    y = x @ np.array([1.0, -1.0, 0.5]) + 7.0 + rng.normal(scale=0.05, size=90)
    shifted = y + 100.0

    first = fit_ridge_bounded(x, y, alpha=1.0, fit_intercept=True, block_rows=17)
    second = fit_ridge_bounded(x, shifted, alpha=1.0, fit_intercept=True, block_rows=17)

    np.testing.assert_allclose(first.coef_, second.coef_, **TOL_FLOAT64_COEF)
    assert second.intercept_ - first.intercept_ == _approx(100.0, TOL_FLOAT64_COEF)

    ref_coef, _, ref_objective = _reference_ridge(x, y, alpha=1.0, fit_intercept=False)
    no_intercept = fit_ridge_bounded(
        x, y, alpha=1.0, fit_intercept=False, block_rows=17
    )
    assert no_intercept.intercept_ == 0.0
    np.testing.assert_allclose(no_intercept.coef_, ref_coef, **TOL_FLOAT64_COEF)
    assert no_intercept.objective_ == _approx(ref_objective, TOL_OBJECTIVE)


def test_streaming_residual_sum_squares_matches_direct_computation():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(83, 4))
    y = rng.normal(size=83)
    coef = np.array([0.2, -0.4, 1.3, 0.0])
    intercept = 2.5
    residual = y - (x @ coef + intercept)
    expected = float(residual @ residual)

    for block_rows in (1, 7, 83):
        value = streaming_residual_sum_squares(
            x, y, coef, intercept, block_rows=block_rows
        )
        assert value == _approx(expected, TOL_OBJECTIVE)


def test_solver_accepts_read_only_memmap_without_modifying_it(tmp_path):
    rng = np.random.default_rng(17)
    source = rng.normal(size=(64, 3))
    path = tmp_path / "x.bin"
    mapped = np.memmap(path, mode="w+", dtype=np.float64, shape=source.shape)
    mapped[:] = source
    mapped.flush()
    mapped._mmap.close()
    read_only = np.memmap(path, mode="r", dtype=np.float64, shape=source.shape)
    before = np.array(read_only)
    y = rng.normal(size=64)

    solution = fit_ols_bounded(read_only, y, block_rows=11)
    np.testing.assert_array_equal(read_only, before)
    assert solution.coef_.shape == (3,)


def test_solver_rejects_invalid_inputs_and_alpha():
    x = np.ones((4, 2), dtype=float)
    y = np.ones(4, dtype=float)
    with pytest.raises(ValueError, match="2D|two-dimensional"):
        fit_ols_bounded(np.ones(4), y)
    with pytest.raises(ValueError, match="length|rows"):
        fit_ols_bounded(x, y[:3])
    with pytest.raises(ValueError, match="finite|non-finite|NaN|infinite"):
        fit_ols_bounded(np.array([[1.0, np.nan], [2.0, 3.0]]), y[:2])
    with pytest.raises(ValueError, match="finite|non-finite|NaN|infinite"):
        fit_ols_bounded(x, np.array([1.0, np.nan, 2.0, 3.0]))
    for bad_alpha in (-0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="alpha"):
            fit_ridge_bounded(x, y, alpha=bad_alpha)
    for bad_block in (0, -1, True):
        with pytest.raises(ValueError, match="block_rows"):
            fit_ols_bounded(x, y, block_rows=bad_block)
    with pytest.raises(ValueError, match="shape|columns"):
        streaming_residual_sum_squares(x, y, np.ones(1), 0.0)
