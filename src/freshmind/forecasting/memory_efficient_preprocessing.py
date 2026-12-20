"""Bounded-memory preprocessing, linear model wrapper and memory preflight.

The preprocessing objects mirror the semantics used by the frozen Phase 8
linear pipelines:

* exact, fold-local median imputation with ``keep_empty_features=True``;
* population-variance standardization with float64 accumulators and float32
  transformed output for float32 inputs;
* batched transformation into caller-provided memory-mapped outputs;
* bounded-meter TSQR linear/ridge fitting through :mod:`linear_solvers`.
"""

from __future__ import annotations

import gc
import hashlib
import math
import os
import platform
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from freshmind.forecasting.inference import save_bundle
from freshmind.forecasting.linear_solvers import (
    _validate_alpha,
    fit_ols_bounded,
    fit_ridge_bounded,
)
from freshmind.forecasting.memory_diagnostics import SYSTEM_MIN_AVAILABLE_BYTES
from freshmind.forecasting.resource_monitor import (
    DEFAULT_MAX_PROCESS_MEMORY_BYTES,
    BudgetExceededError,
    MemorySnapshot,
    check_memory_budget,
)

DEFAULT_BATCH_SIZE = 2_048


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _iter_blocks(n_rows, batch_size):
    for start in range(0, n_rows, batch_size):
        yield start, min(start + batch_size, n_rows)


def _extract_names(X):
    columns = getattr(X, "columns", None)
    if columns is None:
        return None
    names = tuple(columns.tolist() if hasattr(columns, "tolist") else columns)
    if len(set(names)) != len(names):
        raise ValueError("Input feature names must be unique")
    return names


def _as_float_matrix(X, *, context):
    array = np.asarray(X)
    if array.ndim != 2:
        raise ValueError(f"{context} must be a 2D floating-point array")
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{context} must be non-empty")
    if array.dtype not in (np.float32, np.float64):
        raise ValueError(
            f"{context} dtype must be floating float32 or float64, got {array.dtype}"
        )
    return array


def _validate_output(output, shape, *, name="output"):
    if not isinstance(output, np.ndarray):
        raise ValueError(f"{name} must be a numpy array or memory map")
    if output.shape != shape:
        raise ValueError(f"{name} shape does not match transformed matrix")
    if output.dtype not in (np.float32, np.float64):
        raise ValueError(f"{name} dtype must be floating float32 or float64")
    if not output.flags.writeable:
        raise ValueError(f"{name} must be writable")


class ExactMedianImputer:
    """Exact median imputer using one bounded float64 column workspace."""

    def __init__(self, *, keep_empty_features=True, batch_size=DEFAULT_BATCH_SIZE):
        self.keep_empty_features = keep_empty_features
        self.batch_size = batch_size

    def _check_fitted(self):
        if not hasattr(self, "statistics_"):
            raise AttributeError("ExactMedianImputer is not fitted")

    def _validate_input(self, X):
        self._check_fitted()
        names = _extract_names(X)
        array = _as_float_matrix(X, context="Imputation input")
        if array.shape[1] != self.n_features_in_:
            raise ValueError("Imputation input has an unexpected number of columns")
        if (
            names is not None
            and self.feature_names_in_ is not None
            and tuple(names) != tuple(self.feature_names_in_)
        ):
            raise ValueError("Imputation feature names or order do not match schema")
        return array, names

    def fit(self, X, y=None):
        del y
        if self.keep_empty_features is not True:
            raise ValueError(
                "keep_empty_features must be True for the frozen Phase 8 contract"
            )
        batch_size = _positive_int(self.batch_size, "batch_size")
        names = _extract_names(X)
        array = _as_float_matrix(X, context="Imputation input")
        n_rows, n_columns = array.shape
        statistics = np.empty(n_columns, dtype=np.float64)
        workspace = np.empty(n_rows, dtype=np.float64)
        for column in range(n_columns):
            count = 0
            for start, stop in _iter_blocks(n_rows, batch_size):
                block = np.asarray(array[start:stop, column])
                if np.isinf(block).any():
                    raise ValueError("Imputation input contains infinite values")
                valid = block[~np.isnan(block)]
                if valid.size:
                    workspace[count : count + valid.size] = valid
                    count += valid.size
            if count == 0:
                statistics[column] = 0.0
            else:
                values = workspace[:count]
                values.sort(kind="quicksort")
                middle = count // 2
                if count % 2:
                    statistics[column] = float(values[middle])
                else:
                    statistics[column] = 0.5 * (
                        float(values[middle - 1]) + float(values[middle])
                    )
        output_dtype = np.float32 if array.dtype == np.float32 else np.float64
        self.statistics_ = statistics.astype(output_dtype)
        self.n_features_in_ = int(n_columns)
        self.feature_names_in_ = (
            None if names is None else np.asarray(names, dtype=object)
        )
        self.n_samples_seen_ = int(n_rows)
        self.fit_workspace_bytes_ = int(workspace.nbytes)
        return self

    def _transform_block(self, block):
        if block.ndim != 2:
            raise ValueError("Imputation block must be 2D")
        output_dtype = np.float32 if block.dtype == np.float32 else np.float64
        if np.isinf(block).any():
            raise ValueError("Imputation input contains infinite values")
        output = np.asarray(block, dtype=output_dtype).copy()
        missing = np.isnan(output)
        if missing.any():
            replacement = np.asarray(self.statistics_, dtype=output_dtype)
            output[missing] = np.broadcast_to(replacement, output.shape)[missing]
        return output

    def transform(self, X, *, output=None, batch_size=None):
        array, _ = self._validate_input(X)
        resolved_batch = _positive_int(
            self.batch_size if batch_size is None else batch_size, "batch_size"
        )
        output_dtype = np.float32 if array.dtype == np.float32 else np.float64
        if output is None:
            result = np.empty(array.shape, dtype=output_dtype)
        else:
            _validate_output(output, array.shape)
            result = output
        for start, stop in _iter_blocks(array.shape[0], resolved_batch):
            result[start:stop] = self._transform_block(np.asarray(array[start:stop]))
        return result

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        return self.transform(X, **fit_params)


def batch_mean_variance(matrix):
    """Return ``(count, mean, M2)`` for one finite float64 batch."""
    array = np.asarray(matrix)
    if array.ndim != 2:
        raise ValueError("Statistics batch must be 2D")
    n_rows, n_columns = array.shape
    if n_rows == 0:
        return (
            0,
            np.zeros(n_columns, dtype=np.float64),
            np.zeros(n_columns, dtype=np.float64),
        )
    values = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Standardization input contains non-finite values")
    mean = values.mean(axis=0)
    values -= mean
    m2 = np.einsum("ij,ij->j", values, values)
    return int(n_rows), mean, m2


def merge_statistics(
    count_a,
    mean_a,
    m2_a,
    count_b,
    mean_b,
    m2_b,
):
    """Merge two Chan-style mean/M2 states into one stable state."""
    mean_a = np.asarray(mean_a, dtype=np.float64)
    mean_b = np.asarray(mean_b, dtype=np.float64)
    if mean_a.shape != mean_b.shape:
        raise ValueError("Statistics shapes do not match")
    m2_a = np.broadcast_to(np.asarray(m2_a, dtype=np.float64), mean_a.shape)
    m2_b = np.broadcast_to(np.asarray(m2_b, dtype=np.float64), mean_b.shape)
    if count_a < 0 or count_b < 0:
        raise ValueError("Statistics counts must be non-negative")
    if count_a == 0:
        return int(count_b), mean_b.copy(), m2_b.copy()
    if count_b == 0:
        return int(count_a), mean_a.copy(), m2_a.copy()
    count = count_a + count_b
    delta = mean_b - mean_a
    mean = mean_a + delta * (count_b / count)
    m2 = m2_a + m2_b + delta * delta * (count_a * count_b / count)
    return int(count), mean, m2


class StreamingStandardScaler:
    """Population-variance standardization with mergeable float64 accumulators."""

    def __init__(self, *, with_mean=True, with_std=True, batch_size=DEFAULT_BATCH_SIZE):
        if not isinstance(with_mean, bool) or not isinstance(with_std, bool):
            raise ValueError("with_mean and with_std must be booleans")
        self.with_mean = with_mean
        self.with_std = with_std
        self.batch_size = batch_size

    def _check_fitted(self):
        if not hasattr(self, "scale_") and not hasattr(self, "mean_"):
            raise AttributeError("StreamingStandardScaler is not fitted")
        if not hasattr(self, "n_samples_seen_"):
            raise AttributeError("StreamingStandardScaler is not fitted")

    def _reset(self):
        self._count = 0
        self._mean_state = None
        self._m2_state = None
        self.n_features_in_ = None
        self.feature_names_in_ = None

    def _validate_input(self, X):
        self._check_fitted()
        names = _extract_names(X)
        array = _as_float_matrix(X, context="Standardization input")
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                "Standardization input has an unexpected number of columns"
            )
        if (
            names is not None
            and self.feature_names_in_ is not None
            and tuple(names) != tuple(self.feature_names_in_)
        ):
            raise ValueError(
                "Standardization feature names or order do not match schema"
            )
        return array, names

    def _accumulate_block(self, block):
        count, mean, m2 = batch_mean_variance(block)
        if self._mean_state is None:
            self._count, self._mean_state, self._m2_state = count, mean, m2
        else:
            self._count, self._mean_state, self._m2_state = merge_statistics(
                self._count,
                self._mean_state,
                self._m2_state,
                count,
                mean,
                m2,
            )

    def _finalize(self, n_columns):
        if self._count < 1 or self._mean_state is None:
            raise ValueError("Standardization requires at least one row")
        self.n_samples_seen_ = int(self._count)
        self.mean_ = self._mean_state.copy() if self.with_mean else None
        if self.with_std:
            variance = np.maximum(self._m2_state / self._count, 0.0)
            self.var_ = variance
            scale = np.sqrt(variance)
            scale[scale == 0.0] = 1.0
            self.scale_ = scale
        else:
            self.var_ = None
            self.scale_ = None
        self.n_features_in_ = int(n_columns)
        return self

    def partial_fit(self, X):
        names = _extract_names(X)
        array = _as_float_matrix(X, context="Standardization input")
        if not hasattr(self, "_count"):
            self._reset()
        if self.n_features_in_ is not None and array.shape[1] != self.n_features_in_:
            raise ValueError(
                "Standardization input has an unexpected number of columns"
            )
        if self.n_features_in_ is None:
            self.n_features_in_ = int(array.shape[1])
            self.feature_names_in_ = (
                None if names is None else np.asarray(names, dtype=object)
            )
        elif (
            names is not None
            and self.feature_names_in_ is not None
            and tuple(names) != tuple(self.feature_names_in_)
        ):
            raise ValueError(
                "Standardization feature names or order do not match schema"
            )
        self._accumulate_block(array)
        return self._finalize(array.shape[1])

    def fit(self, X, *, batch_size=None):
        resolved_batch = _positive_int(
            self.batch_size if batch_size is None else batch_size, "batch_size"
        )
        names = _extract_names(X)
        array = _as_float_matrix(X, context="Standardization input")
        self._reset()
        self.n_features_in_ = int(array.shape[1])
        self.feature_names_in_ = (
            None if names is None else np.asarray(names, dtype=object)
        )
        for start, stop in _iter_blocks(array.shape[0], resolved_batch):
            self._accumulate_block(np.asarray(array[start:stop]))
        return self._finalize(array.shape[1])

    def fit_from_raw(self, X, imputer, *, batch_size=None):
        if not isinstance(imputer, ExactMedianImputer):
            raise TypeError("imputer must be an ExactMedianImputer")
        imputer._check_fitted()
        resolved_batch = _positive_int(
            self.batch_size if batch_size is None else batch_size, "batch_size"
        )
        array, names = imputer._validate_input(X)
        self._reset()
        self.n_features_in_ = int(array.shape[1])
        if names is not None:
            self.feature_names_in_ = np.asarray(names, dtype=object)
        elif imputer.feature_names_in_ is not None:
            self.feature_names_in_ = np.asarray(imputer.feature_names_in_, dtype=object)
        for start, stop in _iter_blocks(array.shape[0], resolved_batch):
            imputed = imputer._transform_block(np.asarray(array[start:stop]))
            self._accumulate_block(imputed)
        return self._finalize(array.shape[1])

    def _transform_block(self, block):
        values = np.array(block, dtype=np.float64, copy=True)
        if not np.isfinite(values).all():
            raise ValueError("Standardization input contains non-finite values")
        if self.with_mean:
            values -= self._mean_state
        if self.with_std:
            values /= self.scale_
        output_dtype = np.float32 if block.dtype == np.float32 else np.float64
        if output_dtype == np.float64:
            return values
        return values.astype(np.float32)

    def transform(self, X, *, output=None, batch_size=None):
        array, _ = self._validate_input(X)
        resolved_batch = _positive_int(
            self.batch_size if batch_size is None else batch_size, "batch_size"
        )
        output_dtype = np.float32 if array.dtype == np.float32 else np.float64
        if output is None:
            result = np.empty(array.shape, dtype=output_dtype)
        else:
            _validate_output(output, array.shape)
            result = output
        for start, stop in _iter_blocks(array.shape[0], resolved_batch):
            block = np.asarray(array[start:stop])
            if not np.isfinite(block).all():
                raise ValueError("Standardization input contains non-finite values")
            result[start:stop] = self._transform_block(block)
        return result

    def fit_transform(self, X, y=None, **fit_params):
        del y
        self.fit(X)
        return self.transform(X, **fit_params)


@contextmanager
def temporary_memmap_matrix(
    shape,
    *,
    dtype=np.float32,
    directory=None,
    prefix="freshmind-bounded-",
):
    """Yield a writable temporary memmap and remove it on success or failure."""
    if (
        not isinstance(shape, tuple)
        or len(shape) != 2
        or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim < 1
            for dim in shape
        )
    ):
        raise ValueError("shape must be a positive two-dimensional tuple")
    if np.dtype(dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("dtype must be float32 or float64")
    descriptor, name = tempfile.mkstemp(prefix=prefix, suffix=".bin", dir=directory)
    os.close(descriptor)
    path = Path(name)
    mapping = None
    try:
        mapping = np.memmap(path, mode="w+", dtype=dtype, shape=shape)
        yield mapping
    finally:
        if mapping is not None:
            try:
                mapping.flush()
            except (OSError, ValueError):
                pass
            try:
                mapping._mmap.close()
            except (AttributeError, OSError, ValueError):
                pass
            del mapping
            gc.collect()
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def estimate_bounded_pipeline_memory(
    rows,
    cols,
    *,
    batch_rows=DEFAULT_BATCH_SIZE,
    solver_block_rows=4_096,
    dtype=np.float32,
    include_input=True,
    include_output=False,
    input_is_memmap=False,
    output_is_memmap=False,
    include_serialization=True,
    safety_fraction=0.20,
):
    """Conservative component-wise allocation projection for bounded linear fits.

    The projection accounts for live input/output storage, worst-case memmap
    page residency, one float64 column workspace, bounded batch workspaces,
    float64 accumulators, TSQR solver workspaces, serialization overhead and an
    explicit safety margin.  Resident interpreter/library memory is supplied
    separately by the measured process-tree RSS snapshot in the preflight gate.
    """
    rows = _positive_int(rows, "rows")
    cols = _positive_int(cols, "cols")
    batch_rows = _positive_int(batch_rows, "batch_rows")
    solver_block_rows = _positive_int(solver_block_rows, "solver_block_rows")
    resolved_dtype = np.dtype(dtype)
    if resolved_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("dtype must be float32 or float64")
    for flag, label in (
        (include_input, "include_input"),
        (include_output, "include_output"),
        (input_is_memmap, "input_is_memmap"),
        (output_is_memmap, "output_is_memmap"),
        (include_serialization, "include_serialization"),
    ):
        if not isinstance(flag, bool):
            raise ValueError(f"{label} must be a boolean")
    if (
        isinstance(safety_fraction, bool)
        or not isinstance(safety_fraction, (int, float))
        or not np.isfinite(float(safety_fraction))
        or not 0.0 <= float(safety_fraction) < 1.0
    ):
        raise ValueError("safety_fraction must be between 0 and 1")

    matrix_bytes = rows * cols * resolved_dtype.itemsize
    live_input_bytes = matrix_bytes if include_input and not input_is_memmap else 0
    live_output_bytes = matrix_bytes if include_output and not output_is_memmap else 0
    memmap_page_residency_bytes = 0
    if include_input and input_is_memmap:
        memmap_page_residency_bytes += matrix_bytes
    if include_output and output_is_memmap:
        memmap_page_residency_bytes += matrix_bytes
    median_column_workspace_bytes = rows * 8 if include_input else 0
    # float64 working copy + shifted/imputed block + float32 output block,
    # plus per-row target/intercept vectors.
    batch_transformation_bytes = batch_rows * (cols * (8 + 8 + 4) + 16)
    float64_accumulator_bytes = cols * 8 * 8 + 256
    solver_workspace_bytes = (
        solver_block_rows * (cols + 2) * 8 * 2 + (cols + 2) * (cols + 2) * 8 * 6
    )
    serialization_bytes = 1_048_576 + cols * 8 * 8 if include_serialization else 0
    components = {
        "live_input_bytes": int(live_input_bytes),
        "live_output_bytes": int(live_output_bytes),
        "memmap_page_residency_bytes": int(memmap_page_residency_bytes),
        "median_column_workspace_bytes": int(median_column_workspace_bytes),
        "batch_transformation_bytes": int(batch_transformation_bytes),
        "float64_accumulator_bytes": int(float64_accumulator_bytes),
        "solver_workspace_bytes": int(solver_workspace_bytes),
        "serialization_bytes": int(serialization_bytes),
    }
    subtotal = sum(components.values())
    safety_margin = math.ceil(subtotal * float(safety_fraction))
    components["safety_margin_bytes"] = int(safety_margin)
    return {
        "rows": rows,
        "cols": cols,
        "batch_rows": batch_rows,
        "solver_block_rows": solver_block_rows,
        "dtype": str(resolved_dtype),
        "components": components,
        "subtotal_bytes": int(subtotal),
        "safety_fraction": float(safety_fraction),
        "total_additional_bytes": int(subtotal + safety_margin),
    }


def preflight_bounded_pipeline(
    snapshot,
    rows,
    cols,
    *,
    max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
    min_available_bytes=SYSTEM_MIN_AVAILABLE_BYTES,
    **estimate_kwargs,
):
    """Fail closed before a bounded fit using measured headroom and breakdown."""
    if not isinstance(snapshot, MemorySnapshot):
        raise TypeError("snapshot must be a MemorySnapshot")
    check_memory_budget(
        snapshot,
        max_process_bytes=max_process_bytes,
        min_available_bytes=min_available_bytes,
        stage="bounded-pipeline-preflight",
    )
    estimate = estimate_bounded_pipeline_memory(rows, cols, **estimate_kwargs)
    total_peak = snapshot.tree_rss_bytes + estimate["total_additional_bytes"]
    if total_peak > max_process_bytes:
        raise BudgetExceededError(
            f"Projected peak {total_peak} bytes exceeds ceiling "
            f"{max_process_bytes} bytes (resident {snapshot.tree_rss_bytes} + "
            f"additional {estimate['total_additional_bytes']})"
        )
    return {
        **estimate,
        "resident_tree_rss_bytes": int(snapshot.tree_rss_bytes),
        "system_available_bytes": int(snapshot.available_bytes),
        "total_projected_peak_bytes": int(total_peak),
        "max_process_bytes": int(max_process_bytes),
        "min_available_bytes": int(min_available_bytes),
    }


class BoundedLinearModel:
    """Bounded-memory median-imputation + standardization + linear estimator."""

    def __init__(
        self,
        model_type,
        *,
        alpha=None,
        fit_intercept=True,
        positive=False,
        batch_size=DEFAULT_BATCH_SIZE,
        solver_block_rows=4_096,
        feature_names=None,
    ):
        if model_type not in ("linear_regression", "ridge"):
            raise ValueError(f"Unsupported bounded linear model_type: {model_type}")
        if not isinstance(fit_intercept, bool):
            raise ValueError("fit_intercept must be a boolean")
        if not isinstance(positive, bool):
            raise ValueError("positive must be a boolean")
        if positive:
            raise ValueError(
                "positive=True is not supported by the bounded linear model"
            )
        if model_type == "ridge" and alpha is None:
            raise ValueError("Ridge requires a finite non-negative alpha")
        self.model_type = model_type
        self.alpha = _validate_alpha(alpha) if model_type == "ridge" else None
        self.fit_intercept = fit_intercept
        self.positive = positive
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.solver_block_rows = _positive_int(solver_block_rows, "solver_block_rows")
        if feature_names is not None:
            names = tuple(feature_names)
            if not names or len(set(names)) != len(names):
                raise ValueError("feature_names must be non-empty and unique")
            if any(not isinstance(name, str) or not name for name in names):
                raise ValueError("feature_names must be non-empty strings")
            self.feature_names = names
        else:
            self.feature_names = None

    def _check_fitted(self):
        if not hasattr(self, "coef_"):
            raise AttributeError("BoundedLinearModel is not fitted")

    def _preprocess_block(self, block):
        imputed = self.imputer_._transform_block(np.asarray(block))
        return self.scaler_._transform_block(imputed)

    def fit(self, X, y):
        if isinstance(self.feature_names, tuple) and _extract_names(X) is None:
            array = np.asarray(X)
            if array.ndim == 2 and array.shape[1] != len(self.feature_names):
                raise ValueError("feature_names length does not match input columns")
        frame_names = _extract_names(X)
        if (
            frame_names is not None
            and self.feature_names is not None
            and tuple(frame_names) != self.feature_names
        ):
            raise ValueError("DataFrame feature_names or order do not match schema")
        self.imputer_ = ExactMedianImputer(
            keep_empty_features=True, batch_size=self.batch_size
        )
        self.imputer_.fit(X, y)
        self.scaler_ = StreamingStandardScaler(batch_size=self.batch_size)
        self.scaler_.fit_from_raw(X, self.imputer_, batch_size=self.batch_size)
        if self.model_type == "linear_regression":
            solution = fit_ols_bounded(
                X,
                y,
                fit_intercept=self.fit_intercept,
                block_rows=self.solver_block_rows,
                transform=self._preprocess_block,
            )
        else:
            solution = fit_ridge_bounded(
                X,
                y,
                alpha=self.alpha,
                fit_intercept=self.fit_intercept,
                block_rows=self.solver_block_rows,
                transform=self._preprocess_block,
            )
        resolved_names = frame_names if frame_names is not None else self.feature_names
        self.feature_names_in_ = (
            None if resolved_names is None else np.asarray(resolved_names, dtype=object)
        )
        self.n_features_in_ = int(self.imputer_.n_features_in_)
        self.median_statistics_ = self.imputer_.statistics_.copy()
        self.scaler_mean_ = (
            None if self.scaler_.mean_ is None else self.scaler_.mean_.copy()
        )
        self.scaler_var_ = (
            None if self.scaler_.var_ is None else self.scaler_.var_.copy()
        )
        self.scaler_scale_ = (
            None if self.scaler_.scale_ is None else self.scaler_.scale_.copy()
        )
        self.coef_ = solution.coef_.copy()
        self.intercept_ = float(solution.intercept_)
        self.rank_ = int(solution.rank_)
        self.singular_values_ = solution.singular_values_.copy()
        self.condition_number_ = float(solution.condition_number_)
        self.residual_sum_squares_ = float(solution.residual_sum_squares_)
        self.objective_ = float(solution.objective_)
        self.training_rows_ = int(solution.n_rows_)
        self.model_type_ = self.model_type
        self.alpha_ = self.alpha
        self.fit_intercept_ = self.fit_intercept
        if self.model_type == "linear_regression":
            self.hyperparameters_ = {
                "fit_intercept": self.fit_intercept,
                "positive": False,
            }
        else:
            self.hyperparameters_ = {"alpha": self.alpha}
        self.memory_estimate_ = estimate_bounded_pipeline_memory(
            self.training_rows_,
            self.n_features_in_,
            batch_rows=self.batch_size,
            solver_block_rows=self.solver_block_rows,
            include_output=False,
        )
        return self

    def transform(self, X, *, output=None, batch_size=None):
        self._check_fitted()
        array, _ = self.imputer_._validate_input(X)
        resolved_batch = _positive_int(
            self.batch_size if batch_size is None else batch_size, "batch_size"
        )
        output_dtype = np.float32 if array.dtype == np.float32 else np.float64
        if output is None:
            result = np.empty(array.shape, dtype=output_dtype)
        else:
            _validate_output(output, array.shape)
            result = output
        for start, stop in _iter_blocks(array.shape[0], resolved_batch):
            result[start:stop] = self._preprocess_block(np.asarray(array[start:stop]))
        return result

    def _validate_predict_input(self, X):
        self._check_fitted()
        names = _extract_names(X)
        if names is not None:
            if self.feature_names_in_ is not None and tuple(names) != tuple(
                self.feature_names_in_
            ):
                raise ValueError("Predict feature names or order do not match schema")
            try:
                array = X.to_numpy(dtype=np.float32, na_value=np.nan)
            except (TypeError, ValueError) as exc:
                raise ValueError("Predictors must be numeric") from exc
        else:
            array = np.asarray(X)
        if array.ndim != 2 or array.shape[1] != self.n_features_in_:
            raise ValueError("Predict input has an unexpected shape or columns")
        if array.dtype not in (np.float32, np.float64):
            raise ValueError("Predict input dtype must be float32 or float64")
        return array

    def predict(self, X):
        array = self._validate_predict_input(X)
        predictions = np.empty(array.shape[0], dtype=np.float64)
        for start, stop in _iter_blocks(array.shape[0], self.batch_size):
            processed = self._preprocess_block(np.asarray(array[start:stop]))
            values = np.asarray(processed, dtype=np.float64)
            predictions[start:stop] = values @ self.coef_ + self.intercept_
        return predictions


def make_bounded_linear_model(
    model_name,
    parameters,
    *,
    feature_names=None,
    batch_size=DEFAULT_BATCH_SIZE,
    solver_block_rows=4_096,
):
    """Construct a frozen-contract bounded linear model from candidate params."""
    if not isinstance(parameters, dict):
        raise ValueError("Model parameters must be a dictionary")
    if model_name == "linear_regression":
        allowed = {"fit_intercept", "positive"}
        unexpected = set(parameters) - allowed
        if unexpected:
            raise ValueError(
                f"Unsupported linear_regression parameter: {sorted(unexpected)}"
            )
        return BoundedLinearModel(
            "linear_regression",
            fit_intercept=parameters.get("fit_intercept", True),
            positive=parameters.get("positive", False),
            batch_size=batch_size,
            solver_block_rows=solver_block_rows,
            feature_names=feature_names,
        )
    if model_name == "ridge":
        allowed = {"alpha", "fit_intercept"}
        unexpected = set(parameters) - allowed
        if unexpected:
            raise ValueError(f"Unsupported ridge parameter: {sorted(unexpected)}")
        if "alpha" not in parameters:
            raise ValueError("Ridge requires a finite non-negative alpha")
        return BoundedLinearModel(
            "ridge",
            alpha=parameters["alpha"],
            fit_intercept=parameters.get("fit_intercept", True),
            batch_size=batch_size,
            solver_block_rows=solver_block_rows,
            feature_names=feature_names,
        )
    raise ValueError(f"Unsupported bounded linear model: {model_name}")


def software_versions():
    """Return local software provenance for serialized bundle metadata."""
    import joblib
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def _array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def save_linear_model_bundle(estimator, artifact_path, metadata):
    """Serialize a fitted bounded linear model with strict provenance metadata."""
    if not isinstance(estimator, BoundedLinearModel) or not hasattr(estimator, "coef_"):
        raise ValueError("A fitted BoundedLinearModel is required")
    if not isinstance(metadata, dict):
        raise ValueError("Bundle metadata must be a dictionary")
    required = {
        "scope",
        "feature_names",
        "feature_schema_version",
        "dataset_revision",
        "training_cutoff",
        "configuration_sha256",
        "python",
    }
    missing = sorted(required - set(metadata))
    if missing:
        raise ValueError(f"Missing required bundle metadata fields: {missing}")
    if estimator.feature_names_in_ is None:
        raise ValueError("feature_names must be recorded on the fitted estimator")
    feature_names = list(metadata["feature_names"])
    if feature_names != list(estimator.feature_names_in_):
        raise ValueError("Metadata feature_names do not match the fitted schema")
    if "model" in metadata and metadata["model"] != estimator.model_type_:
        raise ValueError("Metadata model does not match the fitted model_type")
    enriched = dict(metadata)
    enriched.update(
        model_type=estimator.model_type_,
        hyperparameters=dict(estimator.hyperparameters_),
        software=software_versions(),
        preprocessing_statistics={
            "median_statistics_dtype": str(estimator.median_statistics_.dtype),
            "median_statistics_sha256": _array_digest(estimator.median_statistics_),
            "scaler_mean_sha256": _array_digest(estimator.scaler_mean_),
            "scaler_var_sha256": _array_digest(estimator.scaler_var_),
            "scaler_scale_sha256": _array_digest(estimator.scaler_scale_),
        },
    )
    return save_bundle(estimator, Path(artifact_path), enriched)
