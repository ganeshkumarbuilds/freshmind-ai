"""Bounded synthetic memory profiling for Phase 8 ML candidates.

This script exercises *synthetic* float32 matrices only and never opens
``eval.parquet`` or any dataset files. Results isolate estimator and
preprocessing memory characteristics; they do **not** reproduce the full
real-data pipeline (Phase 5/6 I/O, History state, or Parquet writing).
"""

from __future__ import annotations

import argparse
import gc
import json
import tempfile
import tomllib
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from freshmind.forecasting.ml_models import (
    MODEL_NAMES,
    candidate_parameters,
    feature_sets,
)
from freshmind.forecasting.resource_monitor import (
    DEFAULT_MAX_PROCESS_MEMORY_BYTES,
    DEFAULT_MIN_AVAILABLE_MEMORY_BYTES,
    DEFAULT_SAMPLE_INTERVAL_SECONDS,
    StageMonitor,
    capture_snapshot,
    check_memory_budget,
    estimate_matrix_bytes,
    validate_profile_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONSERVATIVE_MULTIPLIER = 6


def _build_synthetic_data(rows: int, cols: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, cols)).astype(np.float32)
    mask = rng.random((rows, cols)) < 0.05
    x[mask] = np.nan
    y = rng.uniform(0.0, 5.0, size=rows).astype(np.float32)
    return x, y


def _preflight_estimate_bytes(rows: int, cols: int) -> int:
    return estimate_matrix_bytes(rows, cols, np.float32) * CONSERVATIVE_MULTIPLIER


def _profile_one_candidate(
    model_name: str,
    feature_set_id: str,
    rows: int,
    cols: int,
    config: dict,
    max_process_bytes: int,
    min_available_bytes: int,
    sample_interval: float,
) -> list[dict]:
    records: list[dict] = []
    params = candidate_parameters(model_name, config)[0]
    if model_name == "random_forest":
        rows = min(
            rows, int(config["resource_limits"]["maximum_random_forest_training_rows"])
        )

    def _run_stage(stage: str, shape: tuple[int, ...], fn):
        monitor = StageMonitor(
            stage=stage,
            candidate=model_name,
            feature_set=feature_set_id,
            training_rows=rows,
            matrix_shape=shape,
            matrix_dtype="float32",
            sample_interval_seconds=sample_interval,
            max_process_bytes=max_process_bytes,
            min_available_bytes=min_available_bytes,
            enforce_budget=True,
        )
        with monitor:
            result = fn()
        assert monitor.profile is not None
        records.append(monitor.profile.to_dict())
        return result

    with threadpool_limits(limits=int(config["resource_limits"]["thread_count"])):
        x_full, y = _run_stage(
            "matrix_load",
            (rows, 57),
            lambda: _build_synthetic_data(rows, 57, seed=config["seed"]),
        )
        x_sel = _run_stage(
            "feature_select",
            (rows, cols),
            lambda: x_full[:, :cols].copy() if cols < 57 else x_full,
        )
        if cols < 57:
            del x_full

        x_ready = x_sel
        if model_name in ("linear_regression", "ridge", "random_forest"):
            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            x_imp = _run_stage(
                "impute",
                (rows, cols),
                lambda: imputer.fit_transform(x_sel),
            )
            del x_sel
            x_ready = x_imp

        if model_name in ("linear_regression", "ridge"):
            scaler = StandardScaler()
            x_scaled = _run_stage(
                "scale",
                (rows, cols),
                lambda: scaler.fit_transform(x_ready),
            )
            del x_ready
            x_ready = x_scaled

        if model_name == "linear_regression":
            estimator = LinearRegression(**params)
        elif model_name == "ridge":
            estimator = Ridge(**params)
        elif model_name == "random_forest":
            estimator = RandomForestRegressor(**params)
        else:
            estimator = HistGradientBoostingRegressor(**params)

        _run_stage("fit", (rows, cols), lambda: estimator.fit(x_ready, y))

        pred_rows = min(rows, 10_000)
        _run_stage(
            "predict",
            (pred_rows, cols),
            lambda: estimator.predict(x_ready[:pred_rows]),
        )

        with tempfile.TemporaryDirectory(prefix="freshmind-prof-") as tmp:
            artifact = Path(tmp) / f"{model_name}-{feature_set_id}.joblib"
            _run_stage(
                "serialize",
                (rows, cols),
                lambda: joblib.dump(estimator, artifact, compress=3),
            )

        def _cleanup():
            nonlocal estimator, x_ready, y
            del estimator, x_ready, y
            gc.collect()

        _run_stage("cleanup", (rows, cols), _cleanup)

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[10_000, 50_000],
        help="Synthetic row counts to profile (small defaults).",
    )
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        choices=("A", "B"),
        default=["A", "B"],
        help="Registered config IDs: A (18), B (57, Group A+).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        default=list(MODEL_NAMES),
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=DEFAULT_SAMPLE_INTERVAL_SECONDS,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON profiling report.",
    )
    args = parser.parse_args()

    profile_cfg = {
        "max_process_memory_bytes": DEFAULT_MAX_PROCESS_MEMORY_BYTES,
        "min_available_memory_bytes": DEFAULT_MIN_AVAILABLE_MEMORY_BYTES,
        "sample_interval_seconds": args.sample_interval,
        "row_counts": list(args.rows),
        "feature_sets": list(args.feature_sets),
        "models": list(args.models),
    }
    validate_profile_config(profile_cfg)

    ml_config = tomllib.loads(
        (ROOT / "configs" / "ml_models.toml").read_text(encoding="utf-8")
    )
    fsets = feature_sets(ml_config)
    all_records: list[dict] = []

    for rows in args.rows:
        for feature_set_id in args.feature_sets:
            cols = len(fsets[feature_set_id])
            estimate = _preflight_estimate_bytes(rows, cols)
            snap = capture_snapshot(include_children=True)
            check_memory_budget(
                snap,
                max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
                min_available_bytes=DEFAULT_MIN_AVAILABLE_MEMORY_BYTES,
                stage=f"preflight-{rows}-{feature_set_id}",
            )
            if snap.tree_rss_bytes + estimate > DEFAULT_MAX_PROCESS_MEMORY_BYTES:
                raise RuntimeError(
                    f"Preflight rejected rows={rows}, feature_set={feature_set_id}: "
                    f"conservative estimate {estimate} bytes would exceed ceiling"
                )
            for model_name in args.models:
                records = _profile_one_candidate(
                    model_name=model_name,
                    feature_set_id=feature_set_id,
                    rows=rows,
                    cols=cols,
                    config=ml_config,
                    max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
                    min_available_bytes=DEFAULT_MIN_AVAILABLE_MEMORY_BYTES,
                    sample_interval=args.sample_interval,
                )
                all_records.extend(records)

    payload = json.dumps({"note": "synthetic_only", "records": all_records}, indent=2)
    if args.output is not None:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
