"""Bounded real-data benchmark: existing sklearn pipeline vs bounded-memory path.

Every worker process:
* verifies the pinned development Phase 6 training-only artifact;
* reads only rows from 2024-05-07/08 (through the authorized May 8 cutoff);
* re-reads its own bounded inputs (no large pickled arrays are passed);
* enforces the 2.5 GB process-tree ceiling and 2.5 GB system-available
  preflight gate before allocating matrices.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from freshmind.data.acquisition import sha256
from freshmind.forecasting.inference import load_bundle, save_bundle
from freshmind.forecasting.memory_diagnostics import (
    SYSTEM_MIN_AVAILABLE_BYTES,
    TRAINING_END,
    describe_array,
    verify_training_features,
    write_profile_report,
)
from freshmind.forecasting.memory_efficient_preprocessing import (
    ExactMedianImputer,
    StreamingStandardScaler,
    make_bounded_linear_model,
    preflight_bounded_pipeline,
    save_linear_model_bundle,
    temporary_memmap_matrix,
)
from freshmind.forecasting.ml_models import (
    candidate_parameters,
    feature_sets,
    make_estimator,
)
from freshmind.forecasting.ml_pipeline import load_configuration
from freshmind.forecasting.resource_monitor import (
    DEFAULT_MAX_PROCESS_MEMORY_BYTES,
    DEFAULT_MIN_AVAILABLE_MEMORY_BYTES,
    StageMonitor,
    capture_snapshot,
)
from freshmind.preprocessing.loading import REVISION

ROOT = Path(__file__).resolve().parents[1]
SERIES_PER_DAY = 50_000
PREDICTION_PREFIX_ROWS = 512
TRANSFORM_PREFIX_ROWS = 16
DEFAULT_BATCH_SIZE = 2_048
DEFAULT_SOLVER_BLOCK_ROWS = 4_096
WORKER_TIMEOUT_SECONDS = 180.0


def _diagnostics_module():
    path = Path(__file__).with_name("profile_real_ml_memory.py")
    spec = importlib.util.spec_from_file_location(
        "freshmind_profile_real_ml_memory", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _snapshot_dict(snapshot):
    return {
        "rss_bytes": int(snapshot.rss_bytes),
        "tree_rss_bytes": int(snapshot.tree_rss_bytes),
        "available_bytes": int(snapshot.available_bytes),
        "peak_wset_bytes": None
        if snapshot.peak_wset_bytes is None
        else int(snapshot.peak_wset_bytes),
        "child_count": int(snapshot.child_count),
        "inaccessible_children": int(snapshot.inaccessible_children),
        "accounting_complete": bool(snapshot.accounting_complete),
    }


def _software_payload():
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "psutil": psutil.__version__,
        "platform": platform.platform(),
    }


def _preflight(rows, cols, *, include_output):
    snapshot = capture_snapshot(include_children=True)
    result = preflight_bounded_pipeline(
        snapshot,
        rows,
        cols,
        max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
        min_available_bytes=SYSTEM_MIN_AVAILABLE_BYTES,
        include_input=True,
        include_output=include_output,
        input_is_memmap=False,
        output_is_memmap=include_output,
    )
    return snapshot, result


def _read_training_matrix(rows, names):
    diagnostics = _diagnostics_module()
    config, _ = load_configuration(ROOT)
    sets = feature_sets(config)
    if tuple(names) != tuple(sets["B"]) and tuple(names) != tuple(sets["A"]):
        raise ValueError("Requested feature order differs from frozen contract")
    plan = diagnostics._plan_for_rows(rows)
    archive, manifest, paths = verify_training_features(ROOT)
    feature_table = diagnostics._read_features_arrow(
        paths["historical.parquet"], plan, names
    )
    label_table = diagnostics._read_labels_arrow(paths["labels.parquet"], plan)
    diagnostics._verify_keys(feature_table, label_table)
    x = diagnostics._features_to_numpy(feature_table, names)
    y = diagnostics._labels_to_numpy(label_table)
    del feature_table, label_table
    gc.collect()
    if x.shape != (rows, len(names)) or y.shape != (rows,):
        raise ValueError("Bounded benchmark matrix shape mismatch")
    if np.isinf(x).any():
        raise ValueError("Infinite predictors in authorized training matrix")
    if not np.isfinite(y).all():
        raise ValueError("Non-finite labels in authorized training matrix")
    provenance = {
        "artifact": archive.name,
        "scope": manifest["scope"],
        "start": manifest["start"],
        "cutoff": manifest["cutoff"],
        "manifest_sha256": sha256(archive / "manifest.json"),
        "plan": [
            {"target_date": day.isoformat(), "rows": int(len(positions))}
            for day, positions in plan
        ],
    }
    return x, y, provenance, config


def _monitor_run(
    *,
    stage,
    candidate,
    feature_set,
    rows,
    x,
    function,
):
    monitor = StageMonitor(
        stage=stage,
        candidate=candidate,
        feature_set=feature_set,
        training_rows=rows,
        matrix_shape=(rows, x.shape[1]),
        matrix_dtype=str(x.dtype),
        matrix_nbytes=int(x.nbytes),
        sample_interval_seconds=0.05,
        max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
        min_available_bytes=DEFAULT_MIN_AVAILABLE_MEMORY_BYTES,
        enforce_budget=True,
    )
    started = time.perf_counter()
    with monitor:
        result = function()
    elapsed = time.perf_counter() - started
    if monitor.budget_error is not None:
        raise RuntimeError(f"Stage monitor budget error: {monitor.budget_error}")
    profile = monitor.profile.to_dict()
    profile["measured_elapsed_seconds"] = float(elapsed)
    profile["fit_peak_rss_increment_bytes"] = max(
        0,
        int(profile["sampled_peak_rss_bytes"]) - int(profile["rss_before_bytes"]),
    )
    return result, profile


def _old_pipeline_predictions(estimator, x, batch_size=DEFAULT_BATCH_SIZE):
    imputer = estimator.named_steps["imputer"]
    scaler = estimator.named_steps["scaler"]
    model = estimator.named_steps["model"]
    predictions = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        block = x[start:stop]
        imputed = imputer.transform(block)
        scaled = scaler.transform(imputed)
        predictions[start:stop] = np.asarray(model.predict(scaled), dtype=np.float64)
    return predictions


def _bounded_predictions(estimator, implementation, x, batch_size=DEFAULT_BATCH_SIZE):
    if implementation == "existing":
        return _old_pipeline_predictions(estimator, x, batch_size)
    predictions = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        predictions[start:stop] = estimator.predict(x[start:stop])
    return predictions


def _error_metrics(predictions, y):
    residual = y.astype(np.float64) - predictions
    sse = float(residual @ residual)
    raw_sse = float(np.sum(residual**2))
    return {
        "predictions_finite": bool(np.isfinite(predictions).all()),
        "residual_sum_squares": sse if np.isfinite(raw_sse) else float("nan"),
        "clipped_count": int(np.sum(predictions < 0)),
        "prediction_min": float(np.min(predictions)),
        "prediction_max": float(np.max(predictions)),
    }


def _extract_preprocessing_state(estimator, implementation):
    if implementation == "existing":
        imputer = estimator.named_steps["imputer"]
        scaler = estimator.named_steps["scaler"]
        model = estimator.named_steps["model"]
        median = np.asarray(imputer.statistics_, dtype=np.float64)
        mean = np.asarray(scaler.mean_, dtype=np.float64)
        var = np.asarray(scaler.var_, dtype=np.float64)
        scale = np.asarray(scaler.scale_, dtype=np.float64)
        coef = np.asarray(model.coef_, dtype=np.float64)
        intercept = float(model.intercept_)
    else:
        median = np.asarray(estimator.median_statistics_, dtype=np.float64)
        mean = np.asarray(estimator.scaler_mean_, dtype=np.float64)
        var = np.asarray(estimator.scaler_var_, dtype=np.float64)
        scale = np.asarray(estimator.scaler_scale_, dtype=np.float64)
        coef = np.asarray(estimator.coef_, dtype=np.float64)
        intercept = float(estimator.intercept_)
    return {
        "median_statistics": median.tolist(),
        "scaler_mean": mean.tolist(),
        "scaler_var": var.tolist(),
        "scaler_scale": scale.tolist(),
        "coef": coef.tolist(),
        "intercept": intercept,
        "coef_dtype": str(coef.dtype),
        "coef_shape": [int(dim) for dim in coef.shape],
        "coef_nbytes": int(coef.nbytes),
    }


def _worker_preprocess(args):
    config, _ = load_configuration(ROOT)
    names = feature_sets(config)[args.feature_set]
    rows = int(args.rows)
    started = time.monotonic()
    snapshot, preflight = _preflight(rows, len(names), include_output=True)
    x, y, provenance, _ = _read_training_matrix(rows, names)
    del y
    after_read = capture_snapshot(include_children=True)
    result_storage = {
        "dtype": str(x.dtype),
        "shape": list(x.shape),
        "nbytes": int(x.nbytes),
    }
    temp_disk_bytes = 0
    if args.implementation == "existing":

        def _run_existing():
            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            imputed = imputer.fit_transform(x)
            scaler = StandardScaler()
            scaled = scaler.fit_transform(imputed)
            return imputer, scaler, imputed, scaled

        (
            (
                imputer,
                scaler,
                imputed,
                scaled,
            ),
            profile,
        ) = _monitor_run(
            stage="preprocess",
            candidate="existing",
            feature_set=args.feature_set,
            rows=rows,
            x=x,
            function=_run_existing,
        )
        state = {
            "median_statistics": np.asarray(
                imputer.statistics_, dtype=np.float64
            ).tolist(),
            "scaler_mean": np.asarray(scaler.mean_, dtype=np.float64).tolist(),
            "scaler_var": np.asarray(scaler.var_, dtype=np.float64).tolist(),
            "scaler_scale": np.asarray(scaler.scale_, dtype=np.float64).tolist(),
        }
        output_describe = {
            "imputed": describe_array(imputed, input_array=x),
            "scaled": describe_array(scaled, input_array=x),
            "transformed_prefix": np.asarray(
                scaled[:TRANSFORM_PREFIX_ROWS], dtype=np.float32
            ).tolist(),
        }
        output_nbytes = int(scaled.nbytes)
        del imputed, scaled, imputer, scaler
        gc.collect()
    else:

        def _run_optimized():
            imputer = ExactMedianImputer(batch_size=DEFAULT_BATCH_SIZE)
            imputer.fit(x)
            scaler = StreamingStandardScaler(batch_size=DEFAULT_BATCH_SIZE)
            scaler.fit_from_raw(x, imputer, batch_size=DEFAULT_BATCH_SIZE)
            with temporary_memmap_matrix(
                x.shape, dtype=np.float32, prefix="freshmind-benchmark-preprocess-"
            ) as mapped:
                for start in range(0, rows, DEFAULT_BATCH_SIZE):
                    stop = min(start + DEFAULT_BATCH_SIZE, rows)
                    imputed_block = imputer.transform(x[start:stop])
                    scaled_block = scaler.transform(imputed_block)
                    mapped[start:stop] = scaled_block
                mapped.flush()
                disk_bytes = int(Path(mapped.filename).stat().st_size)
                mapping_description = describe_array(mapped)
                prefix = np.array(
                    mapped[:TRANSFORM_PREFIX_ROWS], dtype=np.float32
                ).tolist()
            return imputer, scaler, disk_bytes, mapping_description, prefix

        (
            (
                imputer,
                scaler,
                temp_disk_bytes,
                mapping_description,
                prefix,
            ),
            profile,
        ) = _monitor_run(
            stage="preprocess",
            candidate="optimized",
            feature_set=args.feature_set,
            rows=rows,
            x=x,
            function=_run_optimized,
        )
        state = {
            "median_statistics": np.asarray(
                imputer.statistics_, dtype=np.float64
            ).tolist(),
            "scaler_mean": np.asarray(scaler.mean_, dtype=np.float64).tolist(),
            "scaler_var": np.asarray(scaler.var_, dtype=np.float64).tolist(),
            "scaler_scale": np.asarray(scaler.scale_, dtype=np.float64).tolist(),
        }
        output_describe = {
            "output_storage": "temporary_memmap_cleaned_after_stage",
            "scaled": mapping_description,
            "transformed_prefix": prefix,
        }
        output_nbytes = int(rows * len(names) * 4)
        del imputer, scaler
        gc.collect()

    final_snapshot = capture_snapshot(include_children=True)
    payload = {
        "status": "ok",
        "mode": "preprocess",
        "implementation": args.implementation,
        "feature_set": args.feature_set,
        "rows": rows,
        "features": len(names),
        "feature_names": list(names),
        "parameters": {},
        "provenance": provenance,
        "preflight": preflight,
        "preflight_snapshot": _snapshot_dict(snapshot),
        "after_read_snapshot": _snapshot_dict(after_read),
        "final_snapshot": _snapshot_dict(final_snapshot),
        "input_storage": result_storage,
        "output_describe": output_describe,
        "output_nbytes": output_nbytes,
        "temporary_disk_bytes": temp_disk_bytes,
        "preprocessing_state": state,
        "stage_profile": profile,
        "software": _software_payload(),
        "worker_elapsed_seconds": float(time.monotonic() - started),
    }
    Path(args.worker_output).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _worker_fit(args):
    config, config_path = load_configuration(ROOT)
    names = feature_sets(config)[args.feature_set]
    rows = int(args.rows)
    started = time.monotonic()
    snapshot, preflight = _preflight(rows, len(names), include_output=False)
    x, y, provenance, _ = _read_training_matrix(rows, names)
    after_read = capture_snapshot(include_children=True)
    params = candidate_parameters(args.model, config)[0]
    if args.implementation == "existing":
        estimator = make_estimator(args.model, params)
    else:
        estimator = make_bounded_linear_model(
            args.model,
            params,
            feature_names=list(names),
            batch_size=DEFAULT_BATCH_SIZE,
            solver_block_rows=DEFAULT_SOLVER_BLOCK_ROWS,
        )

    def _fit():
        estimator.fit(x, y)
        return estimator

    fitted, profile = _monitor_run(
        stage="fit",
        candidate=f"{args.implementation}-{args.model}",
        feature_set=args.feature_set,
        rows=rows,
        x=x,
        function=_fit,
    )
    state = _extract_preprocessing_state(fitted, args.implementation)
    predict_started = time.perf_counter()
    predictions = _bounded_predictions(
        fitted, args.implementation, x, DEFAULT_BATCH_SIZE
    )
    prediction_seconds = time.perf_counter() - predict_started
    if not np.isfinite(predictions).all():
        raise ValueError("Worker produced non-finite predictions")
    metrics = _error_metrics(predictions, y)
    alpha = float(params.get("alpha", 0.0))
    coef = np.asarray(state["coef"], dtype=np.float64)
    objective = float(metrics["residual_sum_squares"] + alpha * float(coef @ coef))
    stored_objective = (
        float(fitted.objective_) if args.implementation == "optimized" else None
    )
    production_prefix = None
    if args.implementation == "existing":
        prefix_x = x[:PREDICTION_PREFIX_ROWS]
        production_prefix = np.asarray(fitted.predict(prefix_x), dtype=np.float64)
    else:
        production_prefix = np.asarray(
            fitted.predict(x[:PREDICTION_PREFIX_ROWS]), dtype=np.float64
        )
    prefix_consistency = float(
        np.max(np.abs(production_prefix - predictions[: len(production_prefix)]))
        if len(production_prefix)
        else 0.0
    )

    prefix_predictions = predictions[:PREDICTION_PREFIX_ROWS].tolist()
    clipped_prefix = np.maximum(predictions[:PREDICTION_PREFIX_ROWS], 0).tolist()
    serialization_started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="freshmind-benchmark-serialize-") as temp:
        artifact = Path(temp) / f"{args.model}-{args.feature_set}.joblib"
        metadata = {
            "scope": "benchmark",
            "feature_names": list(names),
            "feature_schema_version": "1.0",
            "dataset_revision": REVISION,
            "training_cutoff": TRAINING_END.isoformat(),
            "configuration_sha256": sha256(config_path),
            "python": platform.python_version(),
            "model": args.model,
            "feature_set": args.feature_set,
            "hyperparameters": params,
        }
        if args.implementation == "existing":
            save_bundle(fitted, artifact, metadata)
        else:
            save_linear_model_bundle(fitted, artifact, metadata)
        artifact_bytes = int(artifact.stat().st_size)
        bundle = load_bundle(artifact, names, expected_scope="benchmark")
        loaded_prefix = np.asarray(
            bundle.estimator.predict(x[:PREDICTION_PREFIX_ROWS]), dtype=np.float64
        )
        roundtrip_diff = float(
            np.max(np.abs(loaded_prefix - predictions[:PREDICTION_PREFIX_ROWS]))
            if len(loaded_prefix)
            else 0.0
        )
    serialization_seconds = time.perf_counter() - serialization_started
    final_snapshot = capture_snapshot(include_children=True)
    payload = {
        "status": "ok",
        "mode": "fit",
        "implementation": args.implementation,
        "model": args.model,
        "feature_set": args.feature_set,
        "rows": rows,
        "features": len(names),
        "feature_names": list(names),
        "parameters": params,
        "provenance": provenance,
        "preflight": preflight,
        "preflight_snapshot": _snapshot_dict(snapshot),
        "after_read_snapshot": _snapshot_dict(after_read),
        "final_snapshot": _snapshot_dict(final_snapshot),
        "input_storage": {
            "dtype": str(x.dtype),
            "shape": list(x.shape),
            "nbytes": int(x.nbytes),
        },
        "preprocessing_state": state,
        "stage_profile": profile,
        "prediction_seconds": float(prediction_seconds),
        "serialization_seconds": float(serialization_seconds),
        "serialized_artifact_bytes": artifact_bytes,
        "serialization_prefix_max_abs_diff": roundtrip_diff,
        "prefix_consistency_max_abs_diff": prefix_consistency,
        "prefix_rows": int(len(prefix_predictions)),
        "prediction_prefix": prefix_predictions,
        "clipped_prediction_prefix": clipped_prefix,
        "metrics": metrics,
        "objective": objective,
        "stored_objective": stored_objective,
        "estimator_objective_abs_diff": None
        if stored_objective is None
        else abs(float(stored_objective) - objective),
        "software": _software_payload(),
        "worker_elapsed_seconds": float(time.monotonic() - started),
    }
    Path(args.worker_output).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_worker(args):
    if args.worker_output is None:
        raise ValueError("--worker-output is required in worker mode")
    if args.mode == "preprocess":
        _worker_preprocess(args)
    elif args.mode == "fit":
        _worker_fit(args)
    else:
        raise ValueError(f"Unsupported worker mode: {args.mode}")


def _max_abs_diff(left, right):
    left_arr = np.asarray(left, dtype=np.float64)
    right_arr = np.asarray(right, dtype=np.float64)
    if left_arr.shape != right_arr.shape:
        raise ValueError("Comparison arrays have different shapes")
    if not left_arr.size:
        return 0.0
    return float(np.max(np.abs(left_arr - right_arr)))


def _relative_diff(left, right):
    if left == right:
        return 0.0
    scale = max(abs(left), abs(right), 1e-300)
    return float(abs(left - right) / scale)


def _compare_workers(results, rows, models, feature_sets_list):
    by_key = {}
    for entry in results:
        key = (
            entry["worker"]["mode"],
            entry["worker"]["feature_set"],
            entry["worker"].get("model"),
            entry["worker"]["implementation"],
        )
        by_key[key] = entry

    preprocessing = []
    for feature_set in feature_sets_list:
        old_entry = by_key.get(("preprocess", feature_set, None, "existing"))
        new_entry = by_key.get(("preprocess", feature_set, None, "optimized"))
        if old_entry is None or new_entry is None:
            continue
        old_worker = old_entry["worker"]
        new_worker = new_entry["worker"]
        old_profile = old_worker["stage_profile"]
        new_profile = new_worker["stage_profile"]
        preprocessing.append(
            {
                "feature_set": feature_set,
                "features": old_worker["features"],
                "rows": rows,
                "existing": {
                    "supervisor_peak_tree_rss_bytes_sampled": old_entry["supervisor"][
                        "peak_tree_rss_bytes_sampled"
                    ],
                    "fit_increment_rss_bytes": old_profile[
                        "fit_peak_rss_increment_bytes"
                    ],
                    "sampled_peak_rss_bytes": old_profile["sampled_peak_rss_bytes"],
                    "runtime_seconds": old_profile["runtime_seconds"],
                    "worker_elapsed_seconds": old_worker["worker_elapsed_seconds"],
                    "min_available_bytes": old_profile["min_available_bytes"],
                    "output_nbytes": old_worker["output_nbytes"],
                    "temporary_disk_bytes": old_worker["temporary_disk_bytes"],
                    "output_describe": old_worker["output_describe"],
                },
                "optimized": {
                    "supervisor_peak_tree_rss_bytes_sampled": new_entry["supervisor"][
                        "peak_tree_rss_bytes_sampled"
                    ],
                    "fit_increment_rss_bytes": new_profile[
                        "fit_peak_rss_increment_bytes"
                    ],
                    "sampled_peak_rss_bytes": new_profile["sampled_peak_rss_bytes"],
                    "runtime_seconds": new_profile["runtime_seconds"],
                    "worker_elapsed_seconds": new_worker["worker_elapsed_seconds"],
                    "min_available_bytes": new_profile["min_available_bytes"],
                    "output_nbytes": new_worker["output_nbytes"],
                    "temporary_disk_bytes": new_worker["temporary_disk_bytes"],
                    "output_describe": new_worker["output_describe"],
                },
                "differences": {
                    "supervisor_peak_reduction_bytes": int(
                        old_entry["supervisor"]["peak_tree_rss_bytes_sampled"]
                        - new_entry["supervisor"]["peak_tree_rss_bytes_sampled"]
                    ),
                    "fit_increment_reduction_bytes": int(
                        old_profile["fit_peak_rss_increment_bytes"]
                        - new_profile["fit_peak_rss_increment_bytes"]
                    ),
                    "fit_increment_reduction_pct": (
                        100.0
                        * (
                            old_profile["fit_peak_rss_increment_bytes"]
                            - new_profile["fit_peak_rss_increment_bytes"]
                        )
                        / old_profile["fit_peak_rss_increment_bytes"]
                        if old_profile["fit_peak_rss_increment_bytes"]
                        else None
                    ),
                    "runtime_delta_seconds": float(
                        new_profile["runtime_seconds"] - old_profile["runtime_seconds"]
                    ),
                    "median_statistics_max_abs_diff": _max_abs_diff(
                        old_worker["preprocessing_state"]["median_statistics"],
                        new_worker["preprocessing_state"]["median_statistics"],
                    ),
                    "scaler_mean_max_abs_diff": _max_abs_diff(
                        old_worker["preprocessing_state"]["scaler_mean"],
                        new_worker["preprocessing_state"]["scaler_mean"],
                    ),
                    "scaler_var_max_abs_diff": _max_abs_diff(
                        old_worker["preprocessing_state"]["scaler_var"],
                        new_worker["preprocessing_state"]["scaler_var"],
                    ),
                    "scaler_scale_max_abs_diff": _max_abs_diff(
                        old_worker["preprocessing_state"]["scaler_scale"],
                        new_worker["preprocessing_state"]["scaler_scale"],
                    ),
                    "transformed_prefix_max_abs_diff": _max_abs_diff(
                        old_worker["output_describe"]["transformed_prefix"],
                        new_worker["output_describe"]["transformed_prefix"],
                    ),
                },
            }
        )

    fits = []
    for feature_set in feature_sets_list:
        for model in models:
            old_entry = by_key.get(("fit", feature_set, model, "existing"))
            new_entry = by_key.get(("fit", feature_set, model, "optimized"))
            if old_entry is None or new_entry is None:
                continue
            old_worker = old_entry["worker"]
            new_worker = new_entry["worker"]
            old_profile = old_worker["stage_profile"]
            new_profile = new_worker["stage_profile"]
            old_metrics = old_worker["metrics"]
            new_metrics = new_worker["metrics"]
            diff = {
                "supervisor_peak_reduction_bytes": int(
                    old_entry["supervisor"]["peak_tree_rss_bytes_sampled"]
                    - new_entry["supervisor"]["peak_tree_rss_bytes_sampled"]
                ),
                "fit_increment_reduction_bytes": int(
                    old_profile["fit_peak_rss_increment_bytes"]
                    - new_profile["fit_peak_rss_increment_bytes"]
                ),
                "fit_increment_reduction_pct": (
                    100.0
                    * (
                        old_profile["fit_peak_rss_increment_bytes"]
                        - new_profile["fit_peak_rss_increment_bytes"]
                    )
                    / old_profile["fit_peak_rss_increment_bytes"]
                    if old_profile["fit_peak_rss_increment_bytes"]
                    else None
                ),
                "fit_runtime_delta_seconds": float(
                    new_profile["runtime_seconds"] - old_profile["runtime_seconds"]
                ),
                "prediction_prefix_max_abs_diff": _max_abs_diff(
                    old_worker["prediction_prefix"], new_worker["prediction_prefix"]
                ),
                "clipped_prediction_prefix_max_abs_diff": _max_abs_diff(
                    old_worker["clipped_prediction_prefix"],
                    new_worker["clipped_prediction_prefix"],
                ),
                "objective_abs_diff": float(
                    abs(old_worker["objective"] - new_worker["objective"])
                ),
                "objective_relative_diff": _relative_diff(
                    old_worker["objective"], new_worker["objective"]
                ),
                "residual_sum_squares_abs_diff": float(
                    abs(
                        old_metrics["residual_sum_squares"]
                        - new_metrics["residual_sum_squares"]
                    )
                ),
                "coefficient_max_abs_diff": _max_abs_diff(
                    old_worker["preprocessing_state"]["coef"],
                    new_worker["preprocessing_state"]["coef"],
                ),
                "intercept_abs_diff": float(
                    abs(
                        old_worker["preprocessing_state"]["intercept"]
                        - new_worker["preprocessing_state"]["intercept"]
                    )
                ),
                "artifact_bytes_delta": int(
                    new_worker["serialized_artifact_bytes"]
                    - old_worker["serialized_artifact_bytes"]
                ),
            }
            fits.append(
                {
                    "model": model,
                    "feature_set": feature_set,
                    "features": old_worker["features"],
                    "rows": rows,
                    "parameters": old_worker["parameters"],
                    "existing": {
                        "supervisor_peak_tree_rss_bytes_sampled": old_entry[
                            "supervisor"
                        ]["peak_tree_rss_bytes_sampled"],
                        "supervisor_duration_seconds": old_entry["supervisor"][
                            "duration_seconds"
                        ],
                        "fit_increment_rss_bytes": old_profile[
                            "fit_peak_rss_increment_bytes"
                        ],
                        "fit_sampled_peak_rss_bytes": old_profile[
                            "sampled_peak_rss_bytes"
                        ],
                        "fit_runtime_seconds": old_profile["runtime_seconds"],
                        "fit_min_available_bytes": old_profile["min_available_bytes"],
                        "fit_rss_before_bytes": old_profile["rss_before_bytes"],
                        "fit_rss_after_bytes": old_profile["rss_after_bytes"],
                        "lifetime_peak_wset_bytes": old_profile[
                            "process_peak_wset_bytes"
                        ],
                        "prediction_seconds": old_worker["prediction_seconds"],
                        "serialization_seconds": old_worker["serialization_seconds"],
                        "serialized_artifact_bytes": old_worker[
                            "serialized_artifact_bytes"
                        ],
                        "serialization_prefix_max_abs_diff": old_worker[
                            "serialization_prefix_max_abs_diff"
                        ],
                        "prefix_consistency_max_abs_diff": old_worker[
                            "prefix_consistency_max_abs_diff"
                        ],
                        "objective": old_worker["objective"],
                        "stored_objective": old_worker["stored_objective"],
                        "metrics": old_metrics,
                        "input_storage": old_worker["input_storage"],
                        "preprocessing_state_summary": {
                            "coef_dtype": old_worker["preprocessing_state"][
                                "coef_dtype"
                            ],
                            "coef_shape": old_worker["preprocessing_state"][
                                "coef_shape"
                            ],
                            "coef_nbytes": old_worker["preprocessing_state"][
                                "coef_nbytes"
                            ],
                            "intercept": old_worker["preprocessing_state"]["intercept"],
                        },
                    },
                    "optimized": {
                        "supervisor_peak_tree_rss_bytes_sampled": new_entry[
                            "supervisor"
                        ]["peak_tree_rss_bytes_sampled"],
                        "supervisor_duration_seconds": new_entry["supervisor"][
                            "duration_seconds"
                        ],
                        "fit_increment_rss_bytes": new_profile[
                            "fit_peak_rss_increment_bytes"
                        ],
                        "fit_sampled_peak_rss_bytes": new_profile[
                            "sampled_peak_rss_bytes"
                        ],
                        "fit_runtime_seconds": new_profile["runtime_seconds"],
                        "fit_min_available_bytes": new_profile["min_available_bytes"],
                        "fit_rss_before_bytes": new_profile["rss_before_bytes"],
                        "fit_rss_after_bytes": new_profile["rss_after_bytes"],
                        "lifetime_peak_wset_bytes": new_profile[
                            "process_peak_wset_bytes"
                        ],
                        "prediction_seconds": new_worker["prediction_seconds"],
                        "serialization_seconds": new_worker["serialization_seconds"],
                        "serialized_artifact_bytes": new_worker[
                            "serialized_artifact_bytes"
                        ],
                        "serialization_prefix_max_abs_diff": new_worker[
                            "serialization_prefix_max_abs_diff"
                        ],
                        "prefix_consistency_max_abs_diff": new_worker[
                            "prefix_consistency_max_abs_diff"
                        ],
                        "objective": new_worker["objective"],
                        "stored_objective": new_worker["stored_objective"],
                        "estimator_objective_abs_diff": new_worker[
                            "estimator_objective_abs_diff"
                        ],
                        "metrics": new_metrics,
                        "input_storage": new_worker["input_storage"],
                        "preprocessing_state_summary": {
                            "coef_dtype": new_worker["preprocessing_state"][
                                "coef_dtype"
                            ],
                            "coef_shape": new_worker["preprocessing_state"][
                                "coef_shape"
                            ],
                            "coef_nbytes": new_worker["preprocessing_state"][
                                "coef_nbytes"
                            ],
                            "intercept": new_worker["preprocessing_state"]["intercept"],
                        },
                    },
                    "differences": diff,
                }
            )
    return preprocessing, fits


def _supervisor_run(rows, models, feature_sets_list, implementations):
    config, config_path = load_configuration(ROOT)
    for name in feature_sets_list:
        if name not in ("A", "B"):
            raise ValueError("Feature sets must be A or B")
    for model in models:
        if model not in ("linear_regression", "ridge"):
            raise ValueError("Benchmark models must be linear_regression or ridge")
    for implementation in implementations:
        if implementation not in ("existing", "optimized"):
            raise ValueError("Implementation must be existing or optimized")
    archive, manifest, _ = verify_training_features(ROOT)
    supervisor_preflight_snapshot, supervisor_preflight = _preflight(
        rows, 57, include_output=True
    )
    results = []
    script = Path(__file__).resolve()
    for feature_set in feature_sets_list:
        for implementation in implementations:
            with tempfile.TemporaryDirectory(prefix="freshmind-benchmark-run-") as tmp:
                output = Path(tmp) / "worker.json"
                snapshot = capture_snapshot(include_children=True)
                preflight_bounded_pipeline(
                    snapshot,
                    rows,
                    len(feature_sets(config)[feature_set]),
                    max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
                    min_available_bytes=SYSTEM_MIN_AVAILABLE_BYTES,
                    include_input=True,
                    include_output=True,
                    input_is_memmap=False,
                    output_is_memmap=True,
                )
                command = [
                    sys.executable,
                    str(script),
                    "--worker",
                    "--mode",
                    "preprocess",
                    "--rows",
                    str(rows),
                    "--feature-set",
                    feature_set,
                    "--implementation",
                    implementation,
                    "--worker-output",
                    str(output),
                ]
                from freshmind.forecasting.memory_diagnostics import (
                    run_supervised_subprocess,
                )

                supervisor = run_supervised_subprocess(
                    command,
                    timeout_seconds=WORKER_TIMEOUT_SECONDS,
                    max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
                    poll_interval=0.05,
                    cwd=ROOT,
                )
                if (
                    supervisor["returncode"] != 0
                    or supervisor["killed_reason"] is not None
                    or not output.is_file()
                ):
                    raise RuntimeError(
                        f"Preprocess worker failed: {supervisor['killed_reason']} "
                        f"rc={supervisor['returncode']} stderr={supervisor['stderr'][-2000:]}"
                    )
                worker_payload = json.loads(output.read_text(encoding="utf-8"))
                results.append(
                    {
                        "worker": worker_payload,
                        "supervisor": {
                            "returncode": supervisor["returncode"],
                            "timed_out": supervisor["timed_out"],
                            "killed_reason": supervisor["killed_reason"],
                            "accounting_complete": supervisor["accounting_complete"],
                            "peak_tree_rss_bytes_sampled": supervisor[
                                "peak_tree_rss_bytes_sampled"
                            ],
                            "duration_seconds": supervisor["duration_seconds"],
                            "stdout": supervisor["stdout"],
                            "stderr": supervisor["stderr"],
                        },
                    }
                )
    for feature_set in feature_sets_list:
        for model in models:
            for implementation in implementations:
                with tempfile.TemporaryDirectory(
                    prefix="freshmind-benchmark-run-"
                ) as tmp:
                    output = Path(tmp) / "worker.json"
                    snapshot = capture_snapshot(include_children=True)
                    preflight_bounded_pipeline(
                        snapshot,
                        rows,
                        len(feature_sets(config)[feature_set]),
                        max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
                        min_available_bytes=SYSTEM_MIN_AVAILABLE_BYTES,
                        include_input=True,
                        include_output=False,
                        input_is_memmap=False,
                        output_is_memmap=False,
                    )
                    command = [
                        sys.executable,
                        str(script),
                        "--worker",
                        "--mode",
                        "fit",
                        "--rows",
                        str(rows),
                        "--model",
                        model,
                        "--feature-set",
                        feature_set,
                        "--implementation",
                        implementation,
                        "--worker-output",
                        str(output),
                    ]
                    from freshmind.forecasting.memory_diagnostics import (
                        run_supervised_subprocess,
                    )

                    supervisor = run_supervised_subprocess(
                        command,
                        timeout_seconds=WORKER_TIMEOUT_SECONDS,
                        max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
                        poll_interval=0.05,
                        cwd=ROOT,
                    )
                    if (
                        supervisor["returncode"] != 0
                        or supervisor["killed_reason"] is not None
                        or not output.is_file()
                    ):
                        raise RuntimeError(
                            f"Fit worker failed: {supervisor['killed_reason']} "
                            f"rc={supervisor['returncode']} stderr={supervisor['stderr'][-2000:]}"
                        )
                    worker_payload = json.loads(output.read_text(encoding="utf-8"))
                    results.append(
                        {
                            "worker": worker_payload,
                            "supervisor": {
                                "returncode": supervisor["returncode"],
                                "timed_out": supervisor["timed_out"],
                                "killed_reason": supervisor["killed_reason"],
                                "accounting_complete": supervisor[
                                    "accounting_complete"
                                ],
                                "peak_tree_rss_bytes_sampled": supervisor[
                                    "peak_tree_rss_bytes_sampled"
                                ],
                                "duration_seconds": supervisor["duration_seconds"],
                                "stdout": supervisor["stdout"],
                                "stderr": supervisor["stderr"],
                            },
                        }
                    )
    preprocessing, fits = _compare_workers(results, rows, models, feature_sets_list)
    return {
        "status": "ok",
        "rows": rows,
        "models": list(models),
        "feature_sets": list(feature_sets_list),
        "implementations": list(implementations),
        "provenance": {
            "artifact": archive.name,
            "scope": manifest["scope"],
            "start": manifest["start"],
            "cutoff": manifest["cutoff"],
            "manifest_sha256": sha256(archive / "manifest.json"),
            "configuration_sha256": sha256(config_path),
        },
        "environment": _software_payload(),
        "supervisor_preflight": supervisor_preflight,
        "supervisor_preflight_snapshot": _snapshot_dict(supervisor_preflight_snapshot),
        "workers": results,
        "preprocessing_comparisons": preprocessing,
        "fit_comparisons": fits,
    }


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("linear_regression", "ridge"),
        default=["linear_regression", "ridge"],
    )
    parser.add_argument(
        "--feature-sets", nargs="+", choices=("A", "B"), default=["A", "B"]
    )
    parser.add_argument(
        "--implementations",
        nargs="+",
        choices=("existing", "optimized"),
        default=["existing", "optimized"],
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--mode",
        choices=("fit", "preprocess"),
        default="fit",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--model",
        choices=("linear_regression", "ridge"),
        default="ridge",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--feature-set",
        choices=("A", "B"),
        default="B",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--implementation",
        choices=("existing", "optimized"),
        default="existing",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--worker-output", type=Path, default=None, help=argparse.SUPPRESS
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    if args.worker:
        _run_worker(args)
        return
    if args.output is None:
        raise SystemExit("--output is required")
    if args.output.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing benchmark report: {args.output}"
        )
    if isinstance(args.rows, bool) or not 1 <= args.rows <= 100_000:
        raise ValueError("rows must be between 1 and 100000")
    payload = _supervisor_run(
        args.rows,
        list(args.models),
        list(args.feature_sets),
        list(args.implementations),
    )
    destination = write_profile_report(args.output, payload)
    print(
        json.dumps(
            {
                "status": "ok",
                "output": str(destination),
                "rows": args.rows,
                "workers": len(payload["workers"]),
                "preprocessing_comparisons": len(payload["preprocessing_comparisons"]),
                "fit_comparisons": len(payload["fit_comparisons"]),
            }
        )
    )


if __name__ == "__main__":
    main()
