"""Bounded-memory, numerically stable OLS and Ridge solvers.

The solvers accumulate a thin QR factor (TSQR) in bounded row blocks over
float64 working copies and finish with an SVD-backed least-squares solve.  They
do not form normal equations, do not materialize a complete dense working
matrix, and preserve the scikit-learn objectives:

* OLS: ``min ||y - X @ coef - intercept||_2**2``
* Ridge: ``min ||y - X @ coef - intercept||_2**2 + alpha * ||coef||_2**2``
  with an unpenalized intercept when ``fit_intercept=True``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_BLOCK_ROWS = 4_096


@dataclass(frozen=True)
class LinearSolution:
    """Result of a bounded-memory linear least-squares solve."""

    model_type: str
    coef_: np.ndarray
    intercept_: float
    rank_: int
    singular_values_: np.ndarray
    condition_number_: float
    residual_sum_squares_: float
    objective_: float
    alpha_: float | None
    fit_intercept_: bool
    n_rows_: int
    n_features_: int
    block_rows_: int


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _validate_matrix_and_target(x, y):
    x_arr = np.asarray(x)
    if x_arr.ndim != 2:
        raise ValueError("Design matrix must be 2D")
    n_rows, n_features = x_arr.shape
    if n_rows < 1 or n_features < 1:
        raise ValueError("Design matrix must be non-empty")
    if (
        not np.issubdtype(x_arr.dtype, np.number)
        or np.issubdtype(x_arr.dtype, np.complexfloating)
        or x_arr.dtype == bool
    ):
        raise ValueError("Design matrix must contain real numeric values")
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError("Target vector must be 1D")
    if len(y_arr) != n_rows:
        raise ValueError("Design matrix and target length differ")
    if (
        not np.issubdtype(y_arr.dtype, np.number)
        or np.issubdtype(y_arr.dtype, np.complexfloating)
        or y_arr.dtype == bool
    ):
        raise ValueError("Target vector must contain real numeric values")
    return x_arr, y_arr, n_rows, n_features


def _validate_alpha(alpha):
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.number)):
        raise ValueError("Ridge alpha must be a finite non-negative number")
    resolved = float(alpha)
    if not np.isfinite(resolved) or resolved < 0:
        raise ValueError("Ridge alpha must be a finite non-negative number")
    return resolved


def _accumulate_factor(current, block, width):
    factor = np.linalg.qr(block, mode="r")
    if factor.shape[0] < width:
        padded = np.zeros((width, width), dtype=np.float64)
        padded[: factor.shape[0], :] = factor
        factor = padded
    if current is None:
        return factor
    stacked = np.vstack((current, factor))
    return np.linalg.qr(stacked, mode="r")


def _fit_linear_core(
    x,
    y,
    *,
    model_type,
    fit_intercept,
    alpha,
    block_rows,
    transform=None,
):
    block_rows = _positive_int(block_rows, "block_rows")
    if not isinstance(fit_intercept, bool):
        raise ValueError("fit_intercept must be a boolean")
    if transform is not None and not callable(transform):
        raise ValueError("transform must be callable or None")
    x_arr, y_arr, n_rows, n_features = _validate_matrix_and_target(x, y)
    penalty_alpha = None if model_type == "linear_regression" else alpha
    k = n_features + (1 if fit_intercept else 0)
    width = k + 1
    factor = None

    for start in range(0, n_rows, block_rows):
        stop = min(start + block_rows, n_rows)
        raw_block = x_arr[start:stop]
        try:
            block = raw_block if transform is None else transform(raw_block)
            block = np.asarray(block)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Preprocessing block transform failed") from exc
        if block.shape != (stop - start, n_features):
            raise ValueError("Design matrix block has an unexpected shape")
        if (
            not np.issubdtype(block.dtype, np.number)
            or np.issubdtype(block.dtype, np.complexfloating)
            or block.dtype == bool
        ):
            raise ValueError("Transformed design matrix must be real numeric")
        if not np.isfinite(block).all():
            raise ValueError("Design matrix contains non-finite values")
        raw_target = y_arr[start:stop]
        if not np.isfinite(raw_target).all():
            raise ValueError("Target vector contains non-finite values")
        augmented = np.empty((stop - start, width), dtype=np.float64)
        augmented[:, :n_features] = block
        if fit_intercept:
            augmented[:, n_features] = 1.0
        augmented[:, k] = raw_target
        factor = _accumulate_factor(factor, augmented, width)

    if penalty_alpha is not None and penalty_alpha > 0:
        penalty = np.zeros((n_features, width), dtype=np.float64)
        penalty[np.arange(n_features), np.arange(n_features)] = np.sqrt(penalty_alpha)
        factor = _accumulate_factor(factor, penalty, width)

    reduced = factor[:k, :k]
    projected_target = factor[:k, k]
    beta, _, rank, singular_values = np.linalg.lstsq(
        reduced, projected_target, rcond=None
    )
    coef = np.asarray(beta[:n_features], dtype=np.float64).copy()
    intercept = float(beta[n_features]) if fit_intercept else 0.0
    residual = reduced @ beta - projected_target
    objective = float(residual @ residual + factor[k, k] ** 2)
    if penalty_alpha is not None and penalty_alpha > 0:
        residual_sum_squares = objective - penalty_alpha * float(coef @ coef)
        if residual_sum_squares < 0 and abs(residual_sum_squares) < 1e-8 * max(
            1.0, abs(objective)
        ):
            residual_sum_squares = 0.0
    else:
        residual_sum_squares = objective
    smallest = float(singular_values[-1]) if len(singular_values) else 0.0
    largest = float(singular_values[0]) if len(singular_values) else 0.0
    condition_number = largest / smallest if smallest > 0 else float("inf")
    return LinearSolution(
        model_type=model_type,
        coef_=coef,
        intercept_=intercept,
        rank_=int(rank),
        singular_values_=np.asarray(singular_values, dtype=np.float64),
        condition_number_=float(condition_number),
        residual_sum_squares_=float(max(0.0, residual_sum_squares)),
        objective_=float(objective),
        alpha_=penalty_alpha,
        fit_intercept_=fit_intercept,
        n_rows_=n_rows,
        n_features_=n_features,
        block_rows_=block_rows,
    )


def fit_ols_bounded(
    x,
    y,
    *,
    fit_intercept=True,
    block_rows=DEFAULT_BLOCK_ROWS,
    transform=None,
):
    """Fit ordinary least squares with bounded-memory TSQR."""
    return _fit_linear_core(
        x,
        y,
        model_type="linear_regression",
        fit_intercept=fit_intercept,
        alpha=None,
        block_rows=block_rows,
        transform=transform,
    )


def fit_ridge_bounded(
    x,
    y,
    *,
    alpha,
    fit_intercept=True,
    block_rows=DEFAULT_BLOCK_ROWS,
    transform=None,
):
    """Fit Ridge regression with an unpenalized intercept and bounded TSQR."""
    resolved_alpha = _validate_alpha(alpha)
    return _fit_linear_core(
        x,
        y,
        model_type="ridge",
        fit_intercept=fit_intercept,
        alpha=resolved_alpha,
        block_rows=block_rows,
        transform=transform,
    )


def streaming_residual_sum_squares(
    x,
    y,
    coef,
    intercept,
    *,
    block_rows=DEFAULT_BLOCK_ROWS,
):
    """Compute residual sum of squares in bounded row blocks."""
    block_rows = _positive_int(block_rows, "block_rows")
    x_arr, y_arr, n_rows, n_features = _validate_matrix_and_target(x, y)
    weights = np.asarray(coef, dtype=np.float64)
    if weights.ndim != 1 or len(weights) != n_features:
        raise ValueError("Coefficient vector has an unexpected shape")
    if not np.isfinite(weights).all():
        raise ValueError("Coefficient vector contains non-finite values")
    if isinstance(intercept, bool) or not np.isfinite(float(intercept)):
        raise ValueError("Intercept must be finite")
    offset = float(intercept)
    total = 0.0
    for start in range(0, n_rows, block_rows):
        stop = min(start + block_rows, n_rows)
        block = np.asarray(x_arr[start:stop], dtype=np.float64)
        if not np.isfinite(block).all():
            raise ValueError("Design matrix contains non-finite values")
        target = np.asarray(y_arr[start:stop], dtype=np.float64)
        if not np.isfinite(target).all():
            raise ValueError("Target vector contains non-finite values")
        residual = target - (block @ weights + offset)
        total += float(residual @ residual)
    return float(total)
