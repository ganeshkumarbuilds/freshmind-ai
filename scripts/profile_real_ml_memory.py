"""Bounded real-data memory diagnostics for Phase 8.1 (training-only artifacts).

This diagnostic reads ONLY the verified development Phase 6 training artifact
(2024-03-28 through 2024-05-08) and the verified development Phase 5 daily
prefix (same period) for the bounded history-state experiment. It never opens
``eval.parquet``, never inspects outcomes after 2024-05-29, and never loads an
entire artifact into pandas. It profiles 10,000 or 50,000 (optionally 100,000)
bounded rows, one model fit at a time, under the frozen 2.5 GB process-tree
ceiling and conservative 2.5 GB system-available preflight gate.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from freshmind.data.acquisition import sha256
from freshmind.features.history import CATEGORY, CONTEXT, KEY, SALE, STOCK, History
from freshmind.forecasting.memory_diagnostics import (
    SYSTEM_MIN_AVAILABLE_BYTES,
    TRAINING_END,
    TRAINING_START,
    describe_array,
    ensure_authorized_training_date,
    feature_comparison,
    preflight_real_profile,
    run_supervised_subprocess,
    select_bounded_row_positions,
    validate_diagnostic_request,
    verify_training_features,
    verify_training_row_keys,
    write_profile_report,
)
from freshmind.forecasting.ml_models import (
    MODEL_NAMES,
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
    check_memory_budget,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURE_START = date(2024, 3, 29)
SERIES_PER_DAY = 50_000
HISTORY_SERIES_DEFAULT = 200


def _snapshot_dict(snapshot) -> dict:
    return {
        "rss_bytes": snapshot.rss_bytes,
        "tree_rss_bytes": snapshot.tree_rss_bytes,
        "available_bytes": snapshot.available_bytes,
        "peak_wset_bytes": snapshot.peak_wset_bytes,
        "child_count": snapshot.child_count,
        "inaccessible_children": snapshot.inaccessible_children,
        "accounting_complete": snapshot.accounting_complete,
    }


class StageRunner:
    """Run one bounded stage under StageMonitor and record actual arrays."""

    def __init__(
        self,
        records: list[dict],
        *,
        sample_interval: float,
        max_process_bytes: int,
        min_available_bytes: int,
    ) -> None:
        self.records = records
        self.sample_interval = sample_interval
        self.max_process_bytes = max_process_bytes
        self.min_available_bytes = min_available_bytes

    def run(
        self,
        stage: str,
        *,
        fn,
        candidate: str = "dataset",
        feature_set: str = "all",
        rows: int = 0,
        input_array: np.ndarray | None = None,
        meta=None,
    ):
        monitor = StageMonitor(
            stage=stage,
            candidate=candidate,
            feature_set=feature_set,
            training_rows=int(rows),
            matrix_shape=(1,),
            matrix_dtype="float32",
            matrix_nbytes=0,
            sample_interval_seconds=self.sample_interval,
            max_process_bytes=self.max_process_bytes,
            min_available_bytes=self.min_available_bytes,
            enforce_budget=True,
        )
        with monitor:
            result = fn()
        profile = monitor.profile.to_dict()
        if isinstance(result, np.ndarray):
            output = describe_array(result, input_array=input_array)
            profile["matrix_shape"] = output["shape"]
            profile["matrix_dtype"] = output["dtype"]
            profile["matrix_nbytes"] = output["nbytes"]
        else:
            output = None
            profile["matrix_shape"] = []
            profile["matrix_dtype"] = "none"
            profile["matrix_nbytes"] = 0
        profile["input_array"] = (
            describe_array(input_array) if isinstance(input_array, np.ndarray) else None
        )
        profile["output_array"] = output
        if meta is not None:
            profile["meta"] = meta(result) if callable(meta) else meta
        self.records.append(profile)
        return result


def _plan_for_rows(rows: int) -> list[tuple[date, np.ndarray]]:
    """Plan complete recent training days and deterministic bounded rows."""
    days_needed = (rows + SERIES_PER_DAY - 1) // SERIES_PER_DAY
    if days_needed > 2:
        raise ValueError("Bounded diagnostic supports at most two training days")
    dates = [
        ensure_authorized_training_date(TRAINING_END - timedelta(days=offset))
        for offset in range(days_needed - 1, -1, -1)
    ]
    total_available = days_needed * SERIES_PER_DAY
    positions = select_bounded_row_positions(total_available, rows)
    plan: list[tuple[date, np.ndarray]] = []
    for day_index, target_date in enumerate(dates):
        local = positions[positions // SERIES_PER_DAY == day_index]
        local = local - day_index * SERIES_PER_DAY
        if len(local):
            plan.append((target_date, local.astype(np.int64)))
    return plan


def _read_features_arrow(
    path: Path, plan: list[tuple[date, np.ndarray]], names: tuple[str, ...]
) -> pa.Table:
    file = pq.ParquetFile(path)
    try:
        pieces = []
        for target_date, local_positions in plan:
            day = ensure_authorized_training_date(target_date)
            row_group = (day - FEATURE_START).days
            if row_group < 0 or row_group >= file.num_row_groups:
                raise ValueError("Feature row group outside authorized artifact")
            table = file.read_row_group(
                row_group, columns=[*KEY, *names, "target_date"]
            )
            if table.num_rows != SERIES_PER_DAY:
                raise ValueError("Unexpected Phase 6 daily row group size")
            expected = pa.scalar(
                pd.Timestamp(day), type=table.schema.field("target_date").type
            )
            if not pc.all(pc.equal(table["target_date"], expected)).as_py():
                raise ValueError("Feature target date differs from authorized date")
            pieces.append(table.take(pa.array(local_positions, type=pa.int64())))
        return pieces[0] if len(pieces) == 1 else pa.concat_tables(pieces)
    finally:
        file.close()


def _read_labels_arrow(path: Path, plan: list[tuple[date, np.ndarray]]) -> pa.Table:
    file = pq.ParquetFile(path)
    try:
        pieces = []
        for target_date, local_positions in plan:
            day = ensure_authorized_training_date(target_date)
            row_group = (day - TRAINING_START).days
            if row_group < 0 or row_group >= file.num_row_groups:
                raise ValueError("Label row group outside authorized artifact")
            table = file.read_row_group(row_group, columns=[*KEY, SALE, "target_date"])
            if table.num_rows != SERIES_PER_DAY:
                raise ValueError("Unexpected Phase 6 label row group size")
            expected = pa.scalar(
                pd.Timestamp(day), type=table.schema.field("target_date").type
            )
            if not pc.all(pc.equal(table["target_date"], expected)).as_py():
                raise ValueError("Label target date differs from authorized date")
            pieces.append(table.take(pa.array(local_positions, type=pa.int64())))
        return pieces[0] if len(pieces) == 1 else pa.concat_tables(pieces)
    finally:
        file.close()


def _verify_keys(feature_table: pa.Table, label_table: pa.Table) -> None:
    columns = [*KEY, "target_date"]
    verify_training_row_keys(
        feature_table.select(columns).to_pandas(),
        label_table.select(columns).to_pandas(),
        key_columns=tuple(KEY),
    )


def _features_to_numpy(table: pa.Table, names: tuple[str, ...]) -> np.ndarray:
    frame = table.to_pandas()
    matrix = frame.loc[:, list(names)].to_numpy(dtype=np.float32)
    if np.isinf(matrix).any():
        raise ValueError("Infinite predictors in authorized Phase 6 artifact")
    return matrix


def _labels_to_numpy(table: pa.Table) -> np.ndarray:
    frame = table.to_pandas()
    values = frame.loc[:, SALE].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid labels in authorized Phase 6 artifact")
    return values


def _resources_payload() -> dict:
    memory = psutil.virtual_memory()
    return {
        "available_bytes_now": int(memory.available),
        "total_bytes": int(memory.total),
        "disk_free_c_bytes": int(psutil.disk_usage(str(ROOT)).free),
    }


def _software_payload() -> dict:
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "psutil": psutil.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }


def _profile_candidate(
    runner: StageRunner,
    *,
    model_name: str,
    feature_set_name: str,
    positions: np.ndarray | None,
    source: np.ndarray,
    y: np.ndarray,
    rows: int,
    params: dict,
    serial_dir: Path,
) -> None:
    def _select():
        if positions is None:
            return source
        return np.asarray(source[:, positions])

    x = runner.run(
        "feature_select",
        candidate=model_name,
        feature_set=feature_set_name,
        rows=rows,
        fn=_select,
        input_array=source,
        meta={
            "selected_columns": len(positions)
            if positions is not None
            else int(source.shape[1]),
            "copy_semantics": "copy"
            if positions is not None
            else "view_or_same_object",
        },
    )

    if model_name in ("linear_regression", "ridge"):
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        x_imputed = runner.run(
            "impute_direct",
            candidate=model_name,
            feature_set=feature_set_name,
            rows=rows,
            fn=lambda features=x, imp=imputer: imp.fit_transform(features),
            input_array=x,
            meta={"preprocessing": "median_imputation", "keep_empty_features": True},
        )
        scaler = StandardScaler()
        x_scaled = runner.run(
            "scale_direct",
            candidate=model_name,
            feature_set=feature_set_name,
            rows=rows,
            fn=lambda values=x_imputed, sc=scaler: sc.fit_transform(values),
            input_array=x_imputed,
            meta={"preprocessing": "standard_scaling"},
        )
        del x_imputed, x_scaled, imputer, scaler
        gc.collect()
    elif model_name == "random_forest":
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        x_imputed = runner.run(
            "impute_direct",
            candidate=model_name,
            feature_set=feature_set_name,
            rows=rows,
            fn=lambda features=x, imp=imputer: imp.fit_transform(features),
            input_array=x,
            meta={"preprocessing": "fold_local_median_imputation"},
        )
        del x_imputed, imputer
        gc.collect()
    elif model_name == "hist_gradient_boosting":
        pass

    estimator = make_estimator(model_name, params)

    def _fit(est=estimator, features=x, labels=y):
        est.fit(features, labels)

    runner.run(
        "fit",
        candidate=model_name,
        feature_set=feature_set_name,
        rows=rows,
        fn=_fit,
        input_array=x,
        meta={
            "parameters": params,
            "estimator": type(estimator).__name__,
            "pipeline_fit_includes_preprocessing": isinstance(estimator, Pipeline),
        },
    )

    prediction_rows = min(rows, 10_000)

    def _predict(est=estimator, features=x, count=prediction_rows):
        raw = np.asarray(est.predict(features[:count]), dtype=float)
        if raw.shape != (count,) or not np.isfinite(raw).all():
            raise ValueError("Invalid prediction from profiled estimator")
        return raw

    predictions = runner.run(
        "predict",
        candidate=model_name,
        feature_set=feature_set_name,
        rows=rows,
        fn=_predict,
        input_array=x,
        meta={"prediction_rows": prediction_rows},
    )

    artifact = serial_dir / f"{model_name}-{feature_set_name}.joblib"

    def _serialize(est=estimator, destination=artifact):
        joblib.dump(est, destination, compress=3)
        return destination.stat().st_size

    runner.run(
        "serialize",
        candidate=model_name,
        feature_set=feature_set_name,
        rows=rows,
        fn=_serialize,
        meta=lambda size: {"artifact_bytes": int(size), "compression": 3},
    )
    artifact.unlink()

    held = {"estimator": estimator, "x": x, "predictions": predictions}

    def _cleanup():
        held.clear()
        gc.collect()

    del estimator, x, predictions
    runner.run(
        "cleanup",
        candidate=model_name,
        feature_set=feature_set_name,
        rows=rows,
        fn=_cleanup,
    )


def _history_diagnostic(
    runner: StageRunner,
    *,
    paths: dict[str, Path],
    names: tuple[str, ...],
    subset_count: int,
) -> dict:
    from freshmind.features.pipeline import read_source

    source_file, source_dates, source_manifest, _ = read_source(ROOT, "development")
    if source_dates.min() < pd.Timestamp(
        TRAINING_START
    ) or source_dates.max() > pd.Timestamp(TRAINING_END):
        raise ValueError("Daily source prefix outside authorized training-only period")

    historical_file = pq.ParquetFile(paths["historical.parquet"])
    try:
        first = historical_file.read_row_group(0, columns=[*KEY])
        membership = (
            first.to_pandas().loc[:, list(KEY)].sort_values(KEY).reset_index(drop=True)
        )
    finally:
        historical_file.close()
    subset = membership.iloc[:subset_count].copy()
    subset_codes = pa.array(
        (
            subset["store_id"].to_numpy(dtype=np.int64) * 1_000_000
            + subset["product_id"].to_numpy(dtype=np.int64)
        ),
        type=pa.int64(),
    )
    columns = [*KEY, "local_date", CATEGORY, SALE, STOCK, *CONTEXT]
    scan_info = {"source_rows_scanned": 0}

    def _scan():
        pieces = []
        scanned = 0
        for batch in source_file.iter_batches(
            batch_size=8192, columns=columns, use_threads=False
        ):
            scanned += batch.num_rows
            codes = pc.add(
                pc.multiply(batch["store_id"].cast(pa.int64()), 1_000_000),
                batch["product_id"].cast(pa.int64()),
            )
            filtered = batch.filter(pc.is_in(codes, value_set=subset_codes))
            if filtered.num_rows:
                pieces.append(filtered.to_pandas())
        scan_info["source_rows_scanned"] = scanned
        if not pieces:
            raise ValueError("No daily source rows found for bounded series subset")
        return pd.concat(pieces, ignore_index=True)

    try:
        daily_subset = runner.run(
            "history_source_scan",
            candidate="history",
            feature_set="all",
            rows=subset_count,
            fn=_scan,
            meta=lambda frame: {
                "source_rows_scanned": scan_info["source_rows_scanned"],
                "subset_rows": int(len(frame)),
                "source_dates_min": str(source_dates.min().date()),
                "source_dates_max": str(source_dates.max().date()),
                "source_daily_sha256": source_manifest["output_sha256"]["daily"],
            },
        )
    finally:
        source_file.close()

    expected_index = pd.MultiIndex.from_frame(subset[list(KEY)])
    daily_frames: dict[date, pd.DataFrame] = {}
    for stamp, frame in daily_subset.groupby("local_date", sort=True):
        day = ensure_authorized_training_date(pd.Timestamp(stamp).date())
        indexed = frame.drop(columns="local_date").set_index(KEY).sort_index()
        if not indexed.index.is_unique or not indexed.index.equals(expected_index):
            raise ValueError("Bounded history subset is incomplete for a day")
        daily_frames[day] = indexed.loc[:, [CATEGORY, SALE, STOCK, *CONTEXT]]
    expected_days = [
        TRAINING_START + timedelta(days=offset)
        for offset in range((TRAINING_END - TRAINING_START).days + 1)
    ]
    if sorted(daily_frames) != expected_days:
        raise ValueError("Bounded history days differ from authorized daily prefix")

    init_days = expected_days[:-1]
    update_day = expected_days[-1]
    target_date = TRAINING_END
    state: dict = {}

    def _init_history():
        history = History()
        for day in init_days:
            history.observe(day, daily_frames[day])
        state["history"] = history

    runner.run(
        "history_init",
        candidate="history",
        feature_set="all",
        rows=subset_count,
        fn=_init_history,
        meta={"days": len(init_days), "series": subset_count},
    )

    produced: dict = {}

    def _generate_features():
        history = state["history"]
        frame = history.predict(target_date)
        produced["frame"] = frame.loc[:, list(names)].copy()
        return frame.loc[:, list(names)].to_numpy(dtype=np.float32)

    feature_matrix = runner.run(
        "feature_generation",
        candidate="history",
        feature_set="B",
        rows=subset_count,
        fn=_generate_features,
        meta=lambda matrix: {
            "target_date": target_date.isoformat(),
            "feature_rows": int(len(produced["frame"])),
            "feature_frame_logical_bytes": int(
                produced["frame"].memory_usage(index=True, deep=False).sum()
            ),
        },
    )

    reference_file = pq.ParquetFile(paths["historical.parquet"])
    try:
        reference_row_group = (target_date - FEATURE_START).days

        def _read_reference():
            table = reference_file.read_row_group(
                reference_row_group, columns=[*KEY, *names, "target_date"]
            )
            frame = table.to_pandas().set_index(KEY)
            if not produced["frame"].index.isin(frame.index).all():
                raise ValueError("Reference feature rows missing for bounded subset")
            return frame.reindex(produced["frame"].index).loc[:, list(names)]

        reference = runner.run(
            "reference_feature_read",
            candidate="history",
            feature_set="B",
            rows=subset_count,
            fn=_read_reference,
            meta={"target_date": target_date.isoformat(), "rows": subset_count},
        )
    finally:
        reference_file.close()
    comparison = feature_comparison(produced["frame"], reference, list(names))
    del reference
    gc.collect()

    runner.run(
        "history_update",
        candidate="history",
        feature_set="all",
        rows=subset_count,
        fn=lambda: state["history"].observe(update_day, daily_frames[update_day]),
        meta={"updated_day": update_day.isoformat()},
    )

    history = state["history"]
    retained_snapshot = capture_snapshot(include_children=True)
    check_memory_budget(
        retained_snapshot,
        max_process_bytes=runner.max_process_bytes,
        min_available_bytes=runner.min_available_bytes,
        stage="history-retained",
    )
    history_frames = list(history.days.values())
    retained_state = {
        "history_days": len(history_frames),
        "history_total_rows": int(sum(len(frame) for frame in history_frames)),
        "history_frames_logical_bytes": int(
            sum(
                frame.memory_usage(index=True, deep=False).sum()
                for frame in history_frames
            )
        ),
        "history_catalog_entries": int(len(history.catalog)),
        "history_latest_entries": int(len(history.latest)),
        "feature_frame_logical_bytes": int(
            produced["frame"].memory_usage(index=True, deep=False).sum()
        ),
        "feature_matrix_nbytes": int(feature_matrix.nbytes),
        "rss_while_retained_bytes": retained_snapshot.rss_bytes,
    }

    def _release():
        state.clear()
        produced.clear()
        gc.collect()

    del feature_matrix, history, history_frames
    runner.run(
        "history_release",
        candidate="history",
        feature_set="all",
        rows=subset_count,
        fn=_release,
    )
    released_snapshot = capture_snapshot(include_children=True)
    check_memory_budget(
        released_snapshot,
        max_process_bytes=runner.max_process_bytes,
        min_available_bytes=runner.min_available_bytes,
        stage="history-released",
    )
    return {
        "method": "existing freshmind.features.history.History on deterministic subset",
        "limitation": "small subset does not reproduce full 50,000-series history state",
        "series_count": subset_count,
        "dates": [day.isoformat() for day in expected_days],
        "history_init_days": len(init_days),
        "history_update_day": update_day.isoformat(),
        "target_date": target_date.isoformat(),
        "source_rows_scanned": scan_info["source_rows_scanned"],
        "feature_comparison": comparison,
        "retained_state": retained_state,
        "rss_retained_bytes": retained_snapshot.rss_bytes,
        "rss_after_release_bytes": released_snapshot.rss_bytes,
        "rss_release_delta_bytes": int(
            released_snapshot.rss_bytes - retained_snapshot.rss_bytes
        ),
    }


def _probe_events(
    *,
    rows: int,
    model: str,
    feature_set: str,
    names: tuple[str, ...],
    feature_names: dict[str, tuple[str, ...]],
    config: dict,
    paths: dict[str, Path],
    max_process_bytes: int,
) -> dict:
    """Repeated-fit retention probe used in-process and in an isolated worker."""
    start_snapshot = capture_snapshot(include_children=True)
    projected = preflight_real_profile(
        start_snapshot,
        rows=rows,
        cols=len(names),
        max_process_bytes=max_process_bytes,
        min_available_bytes=SYSTEM_MIN_AVAILABLE_BYTES,
    )
    plan = _plan_for_rows(rows)
    feature_table = _read_features_arrow(paths["historical.parquet"], plan, names)
    label_table = _read_labels_arrow(paths["labels.parquet"], plan)
    _verify_keys(feature_table, label_table)
    x_all = _features_to_numpy(feature_table, names)
    y = _labels_to_numpy(label_table)
    del feature_table, label_table
    gc.collect()

    events: list[dict] = []
    fit_seconds: list[float] = []
    predict_seconds: list[float] = []
    serialize_seconds: list[float] = []
    serialized_sizes: list[int] = []
    params = candidate_parameters(model, config)[0]
    prediction_rows = min(rows, 10_000)

    def _snapshot(event: str):
        snapshot = capture_snapshot(include_children=True)
        check_memory_budget(
            snapshot,
            max_process_bytes=max_process_bytes,
            min_available_bytes=DEFAULT_MIN_AVAILABLE_MEMORY_BYTES,
            stage=f"retention-{event}",
        )
        entry = {"event": event, **_snapshot_dict(snapshot)}
        events.append(entry)
        return entry

    with tempfile.TemporaryDirectory(prefix="freshmind-real-retention-") as temp:
        mm = np.memmap(
            Path(temp) / "predictors.bin",
            mode="w+",
            dtype=np.float32,
            shape=x_all.shape,
        )
        mm[:] = x_all
        mm.flush()
        del x_all
        gc.collect()
        positions = None
        if feature_set != "B":
            positions = [names.index(name) for name in feature_names[feature_set]]
        x = mm if positions is None else np.asarray(mm[:, positions])
        held: dict[str, object] = {}
        try:
            _snapshot("before_first_fit")
            held["estimator"] = make_estimator(model, params)
            started = time.perf_counter()
            held["estimator"].fit(x, y)
            fit_seconds.append(time.perf_counter() - started)
            _snapshot("after_first_fit")
            started = time.perf_counter()
            held["predictions"] = np.asarray(
                held["estimator"].predict(x[:prediction_rows]), dtype=float
            )
            predict_seconds.append(time.perf_counter() - started)
            _snapshot("after_first_prediction")
            artifact = Path(temp) / "first.joblib"
            started = time.perf_counter()
            joblib.dump(held["estimator"], artifact, compress=3)
            serialize_seconds.append(time.perf_counter() - started)
            serialized_sizes.append(int(artifact.stat().st_size))
            _snapshot("after_first_serialization")
            held.pop("estimator", None)
            _snapshot("after_first_delete_refs")
            gc.collect()
            _snapshot("after_first_gc")
            held.pop("predictions", None)
            gc.collect()
            _snapshot("before_second_fit")
            held["estimator"] = make_estimator(model, params)
            started = time.perf_counter()
            held["estimator"].fit(x, y)
            fit_seconds.append(time.perf_counter() - started)
            _snapshot("after_second_fit")
            started = time.perf_counter()
            held["predictions"] = np.asarray(
                held["estimator"].predict(x[:prediction_rows]), dtype=float
            )
            predict_seconds.append(time.perf_counter() - started)
            _snapshot("after_second_prediction")
            artifact = Path(temp) / "second.joblib"
            started = time.perf_counter()
            joblib.dump(held["estimator"], artifact, compress=3)
            serialize_seconds.append(time.perf_counter() - started)
            serialized_sizes.append(int(artifact.stat().st_size))
            _snapshot("after_second_serialization")
            held.pop("estimator", None)
            _snapshot("after_second_delete_refs")
            gc.collect()
            _snapshot("after_second_gc")
            held.pop("predictions", None)
            gc.collect()
            _snapshot("after_final_cleanup")
        finally:
            held.clear()
            del x
            del mm
            gc.collect()

    by_name = {entry["event"]: entry for entry in events}
    base = by_name["before_first_fit"]
    second_base = by_name["before_second_fit"]
    summary = {
        "first_fit_increment_rss_bytes": by_name["after_first_fit"]["rss_bytes"]
        - base["rss_bytes"],
        "retained_after_first_gc_rss_bytes": by_name["after_first_gc"]["rss_bytes"]
        - base["rss_bytes"],
        "second_fit_increment_rss_bytes": by_name["after_second_fit"]["rss_bytes"]
        - second_base["rss_bytes"],
        "retained_after_second_gc_rss_bytes": by_name["after_second_gc"]["rss_bytes"]
        - second_base["rss_bytes"],
        "max_event_rss_bytes": max(entry["rss_bytes"] for entry in events),
        "max_lifetime_peak_wset_bytes": max(
            (entry["peak_wset_bytes"] or 0) for entry in events
        ),
        "min_available_bytes": min(entry["available_bytes"] for entry in events),
    }
    return {
        "rows": int(rows),
        "model": model,
        "feature_set": feature_set,
        "parameters": params,
        "projected_peak_bytes": int(projected),
        "preflight_snapshot": _snapshot_dict(start_snapshot),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "serialize_seconds": serialize_seconds,
        "serialized_bytes": serialized_sizes,
        "events": events,
        "summary": summary,
    }


def _worker_retention(args) -> None:
    validate_diagnostic_request(args.rows, ["A", "B"], [args.retention_model])
    if args.retention_feature_set not in ("A", "B"):
        raise ValueError("Invalid retention feature set")
    config, _ = load_configuration(ROOT)
    fset_names = feature_sets(config)
    names = tuple(fset_names["B"])
    archive, manifest, paths = verify_training_features(ROOT)
    probe = _probe_events(
        rows=args.rows,
        model=args.retention_model,
        feature_set=args.retention_feature_set,
        names=names,
        feature_names=fset_names,
        config=config,
        paths=paths,
        max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
    )
    payload = {
        "provenance": {
            "artifact": archive.name,
            "scope": manifest["scope"],
            "start": manifest["start"],
            "cutoff": manifest["cutoff"],
            "manifest_sha256": sha256(archive / "manifest.json"),
        },
        "probe": probe,
    }
    Path(args.worker_output).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        choices=("A", "B"),
        default=["A", "B"],
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        default=list(MODEL_NAMES),
    )
    parser.add_argument("--sample-interval", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--history-series", type=int, default=HISTORY_SERIES_DEFAULT)
    parser.add_argument("--retention-model", default="ridge", choices=MODEL_NAMES)
    parser.add_argument("--retention-feature-set", default="B", choices=("A", "B"))
    parser.add_argument("--no-worker", action="store_true")
    parser.add_argument(
        "--worker-retention", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--worker-output", type=Path, default=None, help=argparse.SUPPRESS
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = _parse_args(argv)
    if args.worker_retention:
        if args.worker_output is None:
            raise SystemExit("--worker-output is required in worker mode")
        _worker_retention(args)
        return
    if args.output is None:
        raise SystemExit("--output is required")
    output_path = Path(args.output)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing profiling report: {output_path}"
        )
    validate_diagnostic_request(args.rows, args.feature_sets, args.models)
    if args.history_series < 1 or args.history_series > SERIES_PER_DAY:
        raise ValueError("history-series must be between 1 and 50000")
    started = time.monotonic()
    config, config_path = load_configuration(ROOT)
    fset_names = feature_sets(config)
    names = tuple(fset_names["B"])
    if len(names) != 57 or len(fset_names["A"]) != 18:
        raise ValueError("Frozen feature set dimensions changed")
    archive, manifest, paths = verify_training_features(ROOT)
    plan = _plan_for_rows(args.rows)

    preflight_snapshot = capture_snapshot(include_children=True)
    projected = preflight_real_profile(
        preflight_snapshot,
        rows=args.rows,
        cols=len(names),
        max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
        min_available_bytes=SYSTEM_MIN_AVAILABLE_BYTES,
    )
    # Run the isolated retention worker while this supervisor process is still
    # light (before profiling arrays/allocator caches exist), so the worker's
    # conservative 2.5 GB system-available preflight reflects an isolated job.
    worker_payload = None
    if not args.no_worker:
        with tempfile.TemporaryDirectory(prefix="freshmind-worker-") as worker_tmp:
            worker_output = Path(worker_tmp) / "worker-retention.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker-retention",
                "--rows",
                str(args.rows),
                "--retention-model",
                args.retention_model,
                "--retention-feature-set",
                args.retention_feature_set,
                "--worker-output",
                str(worker_output),
            ]
            supervision = run_supervised_subprocess(
                command,
                timeout_seconds=300.0,
                max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
                poll_interval=0.05,
                cwd=ROOT,
            )
            if (
                supervision["returncode"] != 0
                or supervision["killed_reason"] is not None
                or not worker_output.is_file()
            ):
                raise RuntimeError(
                    "Isolated retention worker failed: "
                    f"returncode={supervision['returncode']}, "
                    f"killed_reason={supervision['killed_reason']}, "
                    f"stderr={supervision['stderr'][-500:]}"
                )
            worker_payload = {
                "supervision": supervision,
                "result": json.loads(worker_output.read_text(encoding="utf-8")),
            }
    records: list[dict] = []
    runner = StageRunner(
        records,
        sample_interval=args.sample_interval,
        max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
        min_available_bytes=DEFAULT_MIN_AVAILABLE_MEMORY_BYTES,
    )
    with threadpool_limits(limits=int(config["resource_limits"]["thread_count"])):
        feature_table = runner.run(
            "arrow_read_features",
            candidate="dataset",
            feature_set="all",
            rows=args.rows,
            fn=lambda: _read_features_arrow(paths["historical.parquet"], plan, names),
            meta=lambda table: {
                "arrow_rows": int(table.num_rows),
                "arrow_columns": int(table.num_columns),
                "arrow_logical_nbytes": int(table.nbytes),
                "target_dates": [day.isoformat() for day, _ in plan],
            },
        )
        label_table = runner.run(
            "arrow_read_labels",
            candidate="dataset",
            feature_set="all",
            rows=args.rows,
            fn=lambda: _read_labels_arrow(paths["labels.parquet"], plan),
            meta=lambda table: {
                "arrow_rows": int(table.num_rows),
                "arrow_columns": int(table.num_columns),
                "arrow_logical_nbytes": int(table.nbytes),
            },
        )
        _verify_keys(feature_table, label_table)
        x_all = runner.run(
            "arrow_to_numpy_features",
            candidate="dataset",
            feature_set="B",
            rows=args.rows,
            fn=lambda table=feature_table: _features_to_numpy(table, names),
            meta={"conversion": "pandas mixed-dtype frame to float32 ndarray"},
        )
        y = runner.run(
            "label_to_numpy",
            candidate="dataset",
            feature_set="all",
            rows=args.rows,
            fn=lambda table=label_table: _labels_to_numpy(table),
            meta={"conversion": "observed_sales_window to float32 vector"},
        )
        del feature_table, label_table
        gc.collect()

        with tempfile.TemporaryDirectory(
            prefix="freshmind-real-profile-"
        ) as memmap_dir:
            matrix_path = Path(memmap_dir) / "predictors.bin"
            source = None
            try:

                def _write_memmap(source_matrix=x_all):
                    matrix = np.memmap(
                        matrix_path,
                        mode="w+",
                        dtype=np.float32,
                        shape=source_matrix.shape,
                    )
                    matrix[:] = source_matrix
                    matrix.flush()
                    return matrix

                source = runner.run(
                    "memmap_write",
                    candidate="dataset",
                    feature_set="B",
                    rows=args.rows,
                    fn=_write_memmap,
                    input_array=x_all,
                    meta={"bounded_memmap": True},
                )
                ram_holder = {"matrix": x_all}
                del x_all

                def _release_ram():
                    ram_holder.clear()
                    gc.collect()

                runner.run(
                    "release_ram_matrix",
                    candidate="dataset",
                    feature_set="all",
                    rows=args.rows,
                    fn=_release_ram,
                )
                serial_dir = Path(memmap_dir) / "serialized"
                serial_dir.mkdir()
                for feature_set_name in args.feature_sets:
                    positions = None
                    if feature_set_name != "B":
                        positions = np.asarray(
                            [
                                names.index(name)
                                for name in fset_names[feature_set_name]
                            ],
                            dtype=np.int64,
                        )
                    for model_name in args.models:
                        _profile_candidate(
                            runner,
                            model_name=model_name,
                            feature_set_name=feature_set_name,
                            positions=positions,
                            source=source,
                            y=y,
                            rows=args.rows,
                            params=candidate_parameters(model_name, config)[0],
                            serial_dir=serial_dir,
                        )
                source._mmap.close()
                source = None
                gc.collect()
            finally:
                if source is not None:
                    try:
                        source._mmap.close()
                    except (AttributeError, OSError, ValueError):
                        pass
                gc.collect()

        y_holder = {"labels": y}
        del y

        def _release_labels():
            y_holder.clear()
            gc.collect()

        runner.run(
            "release_labels",
            candidate="dataset",
            feature_set="all",
            rows=args.rows,
            fn=_release_labels,
        )
        history_payload = _history_diagnostic(
            runner,
            paths=paths,
            names=names,
            subset_count=args.history_series,
        )
        del config_path

    in_process_retention = _probe_events(
        rows=args.rows,
        model=args.retention_model,
        feature_set=args.retention_feature_set,
        names=names,
        feature_names=fset_names,
        config=config,
        paths=paths,
        max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
    )

    payload = {
        "note": "bounded_real_training_only_artifact",
        "generated_by": "scripts/profile_real_ml_memory.py",
        "config": {
            "rows": args.rows,
            "feature_sets": list(args.feature_sets),
            "models": list(args.models),
            "sample_interval_seconds": args.sample_interval,
            "max_process_memory_bytes": DEFAULT_MAX_PROCESS_MEMORY_BYTES,
            "min_available_preflight_bytes": SYSTEM_MIN_AVAILABLE_BYTES,
            "min_available_stage_bytes": DEFAULT_MIN_AVAILABLE_MEMORY_BYTES,
            "projected_peak_bytes_at_57_columns": int(projected),
            "candidate_parameters": {
                model: candidate_parameters(model, config)[0] for model in args.models
            },
            "retention_probe": {
                "model": args.retention_model,
                "feature_set": args.retention_feature_set,
                "parameters": candidate_parameters(args.retention_model, config)[0],
            },
            "history_series": args.history_series,
            "software": _software_payload(),
        },
        "provenance": {
            "artifact": archive.name,
            "manifest_sha256": sha256(archive / "manifest.json"),
            "verified_training_files": {
                name: {
                    "sha256": manifest["sha256"][name],
                    "bytes": int(path.stat().st_size),
                }
                for name, path in paths.items()
            },
            "scope": manifest["scope"],
            "start": manifest["start"],
            "cutoff": manifest["cutoff"],
            "target_dates_used": [day.isoformat() for day, _ in plan],
        },
        "resources_before": _resources_payload(),
        "preflight": {
            **_snapshot_dict(preflight_snapshot),
            "projected_peak_bytes": int(projected),
            "max_process_memory_bytes": DEFAULT_MAX_PROCESS_MEMORY_BYTES,
            "min_available_memory_bytes": SYSTEM_MIN_AVAILABLE_BYTES,
        },
        "stages": records,
        "history": history_payload,
        "retention": {
            "in_process": in_process_retention,
            "isolated_worker": worker_payload,
        },
        "runtime_seconds": time.monotonic() - started,
    }
    write_profile_report(output_path, payload)
    print(
        json.dumps(
            {
                "status": "ok",
                "output": str(output_path),
                "rows": args.rows,
                "stage_records": len(records),
            },
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
