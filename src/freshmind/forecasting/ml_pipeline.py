"""Causal Phase 8 feature replay, model training and local artifact publication."""

import gc
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import tempfile
import time
import tomllib
from contextlib import ExitStack, contextmanager
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from freshmind.data.acquisition import sha256
from freshmind.data.validation import matrix
from freshmind.evaluation.benchmark import components
from freshmind.evaluation.benchmark import metrics as score_metrics
from freshmind.features.history import CATEGORY, CONTEXT, KEY, SALE, STOCK, History
from freshmind.features.pipeline import read_source
from freshmind.features.registry import registry
from freshmind.forecasting.baselines import schedule as baseline_schedule
from freshmind.forecasting.checkpoints import checkpoint_arrays
from freshmind.forecasting.fit_worker import isolated_fit
from freshmind.forecasting.inference import (
    feature_fingerprint,
    load_bundle,
    predict_batch,
    save_bundle,
)
from freshmind.forecasting.memory_efficient_preprocessing import (
    temporary_memmap_matrix,
)
from freshmind.forecasting.ml_models import (
    MODEL_NAMES,
    candidate_parameters,
    feature_sets,
    make_estimator,
)
from freshmind.forecasting.pipeline import git_state
from freshmind.forecasting.resource_monitor import capture_snapshot
from freshmind.forecasting.training import (
    FEATURE_START,
    bounded_random_forest_rows,
    date_range,
    date_slice,
    resource_training_days,
    row_slice,
)
from freshmind.preprocessing.loading import (
    REVISION,
    SAMPLE_FILE,
    sha256_membership,
    verify_inputs,
)

INITIAL_HISTORY_START = date(2024, 3, 28)
INITIAL_HISTORY_END = date(2024, 5, 8)
FIRST_TARGET = date(2024, 5, 9)
LAST_TARGET = date(2024, 5, 29)
INFERENCE_TARGET = date(2024, 5, 30)
ALL_FEATURES = tuple(registry())
METRIC_COMPONENTS = tuple(components([], []).columns)

# This verified implementation used the same feature, estimator and worker
# arithmetic. The subsequent changes affect development resource lifecycle only.
COMPATIBLE_DEVELOPMENT_IMPLEMENTATION = (
    "cc7b05bb48c2aab88620bb5dd762b45853ce3e349d07359210bb39b23183dc13"
)


def load_configuration(root):
    """Load the frozen Phase 8 policy and reject registry or chronology drift."""
    path = root / "configs" / "ml_models.toml"
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    feature_sets(config)
    if (
        config["version"] != "1"
        or config["dataset_revision"] != REVISION
        or config["history_start"] != INITIAL_HISTORY_START.isoformat()
        or config["history_end"] != INITIAL_HISTORY_END.isoformat()
        or config["maximum_outcome_date"] != LAST_TARGET.isoformat()
        or config["inference_date"] != INFERENCE_TARGET.isoformat()
        or config["tie_breakers"] != ["mae", "absolute_bias", "candidate_order"]
        or config["seed"] != 42
        or len(config["folds"]) != 3
    ):
        raise ValueError("Incompatible frozen Phase 8 configuration")
    for number, fold in enumerate(config["folds"], start=1):
        if (
            fold["number"] != number
            or fold["validation_start"] > fold["validation_end"]
            or fold["training_cutoff"] >= fold["validation_start"]
            or fold["inner_training_end"] >= fold["inner_validation_start"]
            or fold["inner_validation_end"] >= fold["validation_start"]
        ):
            raise ValueError("Invalid nested chronological fold boundaries")
    if config["folds"][0]["inner_training_start"] < FEATURE_START.isoformat():
        raise ValueError("Inner training begins before eligible features exist")
    observed_schedule = [
        (fold_number, target.isoformat())
        for fold_number, target in baseline_schedule(
            tomllib.loads((root / "configs" / "baselines.toml").read_text())
        )
    ]
    expected_schedule = [
        (fold["number"], target)
        for fold in config["folds"]
        for target in date_range(fold["validation_start"], fold["validation_end"])
    ]
    if observed_schedule != expected_schedule:
        raise ValueError("Phase 8 outer folds differ from the frozen Phase 7 schedule")
    return config, path


def check_resource_headroom(root, scope, config):
    if scope not in ("sample", "development"):
        raise ValueError(f"Unsupported Phase 8 scope: {scope}")
    free = shutil.disk_usage(root).free
    available = psutil.virtual_memory().available
    if scope == "development" and (
        free < config["resource_limits"]["minimum_free_disk_bytes"]
        or available < config["resource_limits"]["minimum_available_memory_bytes"]
    ):
        raise RuntimeError("Insufficient measured headroom for full development")
    return free, available


def _implementation_fingerprint(root):
    digest = hashlib.sha256()
    for package in ("forecasting", "features"):
        for path in sorted((root / "src" / "freshmind" / package).glob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _verify_phase6(root, scope, baseline_config, daily_sha256):
    archive = (
        root
        / "data"
        / "processed"
        / "features-v1"
        / f"{scope}-{baseline_config['phase6_suffix']}"
    )
    manifest_path = archive / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest["scope"] != scope
        or manifest["dataset_revision"] != REVISION
        or manifest["preprocessing_schema_version"] != "1.0"
        or manifest["feature_schema_version"] != "1.0"
        or manifest["start"] != INITIAL_HISTORY_START.isoformat()
        or manifest["cutoff"] != INITIAL_HISTORY_END.isoformat()
        or manifest["inference_date"]
        != (INITIAL_HISTORY_END + timedelta(days=1)).isoformat()
        or manifest["input_sha256"] != daily_sha256
        or manifest["predictors"] != list(ALL_FEATURES)
        or manifest["families"]["A"]
        != [name for name, row in registry().items() if row["family"] == "A"]
        or manifest["families"]
        != {
            family: [
                name for name, row in registry().items() if row["family"] == family
            ]
            for family in sorted({row["family"] for row in registry().values()})
        }
        or len(manifest["families"]["A"]) != 18
        or len(manifest["predictors"]) != 57
    ):
        raise ValueError("Phase 6 feature lineage is incompatible")
    definitions = json.loads((archive / "registry.json").read_bytes())
    registered = registry()
    if set(definitions) != set(registered) or any(
        {key: value for key, value in row.items() if key != "data_type"}
        != registered[name]
        or row.get("data_type") not in {"bool", "int64", "float64"}
        for name, row in definitions.items()
    ):
        raise ValueError("Phase 6 registry differs from the current feature contract")
    for name, digest in manifest["sha256"].items():
        path = archive / name
        if path.is_symlink() or sha256(path) != digest:
            raise ValueError(f"Phase 6 checksum mismatch: {name}")
    return archive, manifest, sha256(manifest_path), definitions


def _verify_baseline(root, scope, verified, feature_manifest_sha):
    baseline_path = root / "configs" / "baselines.toml"
    frozen_baseline = tomllib.loads(baseline_path.read_text(encoding="utf-8"))
    parent = root / "data" / "processed" / "baselines-v1"
    candidates = []
    for folder in parent.glob(f"{scope}-*"):
        manifest_path = folder / "manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_bytes())
        lineage = manifest.get("lineage", {})
        archived_config = folder / "frozen.toml"
        if (
            manifest.get("scope") == scope
            and manifest.get("frozen_sha256") == sha256(archived_config)
            and tomllib.loads(archived_config.read_text(encoding="utf-8"))
            == frozen_baseline
            and lineage.get("training_sha256") == verified["train_sha256"]
            and lineage.get("feature_manifest_sha256") == feature_manifest_sha
            and lineage.get("sample_membership")
            == verified["sample_membership_fingerprint"]
            and lineage.get("validation_start") == FIRST_TARGET.isoformat()
            and lineage.get("validation_end") == LAST_TARGET.isoformat()
            and manifest.get("output_rows", {}).get("membership")
            == (100 if scope == "sample" else 50000)
        ):
            candidates.append((folder, manifest))
    if not candidates:
        raise ValueError("No matching verified Phase 7 baseline artifact exists")
    candidates.sort(key=lambda item: item[1]["run"])
    folder, manifest = candidates[-1]
    for name, digest in manifest["physical"].items():
        if sha256(folder / name) != digest:
            raise ValueError(f"Phase 7 baseline checksum mismatch: {name}")
    members = pd.read_parquet(folder / "membership.parquet", columns=KEY)
    membership_index = pd.MultiIndex.from_frame(members)
    if not membership_index.is_unique:
        raise ValueError("Phase 7 baseline membership is not unique")
    expected_count = 100 if scope == "sample" else 50000
    if len(membership_index) != expected_count:
        raise ValueError("Phase 7 baseline membership count is incompatible")
    return folder, manifest, membership_index


def _read_initial_history(source, dates, members):
    columns = [*KEY, CATEGORY, SALE, STOCK, *CONTEXT]
    with source:
        daily = source.read(columns=columns).to_pandas()
    daily["history_date"] = dates.to_numpy()
    if len(daily) != len(dates):
        raise ValueError("Phase 5 daily date alignment is invalid")
    history = History()
    expected_dates = pd.date_range(INITIAL_HISTORY_START, INITIAL_HISTORY_END)
    observed_dates = tuple(
        pd.DatetimeIndex(pd.to_datetime(daily["history_date"].unique())).sort_values()
    )
    if observed_dates != tuple(expected_dates):
        raise ValueError("Phase 5 prefix does not match the frozen history dates")
    for stamp, frame in daily.groupby("history_date", sort=True):
        indexed = frame.drop(columns="history_date").set_index(KEY).sort_index()
        if not indexed.index.is_unique:
            raise ValueError("Duplicate Phase 5 business key")
        history.observe(stamp.date(), indexed)
    del daily
    gc.collect()
    if history.origin != INITIAL_HISTORY_END or not history.catalog.index.equals(
        members
    ):
        raise ValueError("Initial feature history differs from frozen membership")
    return history


def _read_target_day(path, target, members, catalog, batch_size):
    if (
        path.name not in ("train.parquet", SAMPLE_FILE)
        or path.is_symlink()
        or not FIRST_TARGET <= target <= LAST_TARGET
    ):
        raise ValueError("Unapproved or out-of-bound target observation")
    columns = [
        *KEY,
        "dt",
        CATEGORY,
        "hours_sale",
        "hours_stock_status",
        *CONTEXT,
    ]
    predicate = ds.field("dt") == target.isoformat()
    parts = []
    for batch in ds.dataset(path, format="parquet").to_batches(
        columns=columns,
        filter=predicate,
        batch_size=batch_size,
        use_threads=False,
        batch_readahead=0,
        fragment_readahead=1,
    ):
        if not batch.num_rows:
            continue
        sales, sales_ok, sales_missing = matrix(batch["hours_sale"])
        flags, flags_ok, flags_missing = matrix(batch["hours_stock_status"])
        if (
            not sales_ok.all()
            or not flags_ok.all()
            or sales_missing.any()
            or flags_missing.any()
            or not np.isfinite(sales).all()
            or (sales < 0).any()
            or not np.isin(flags, [0, 1]).all()
        ):
            raise ValueError("Invalid hourly values in authorized target date")
        frame = batch.select([*KEY, "dt", CATEGORY, *CONTEXT]).to_pandas()
        if (
            frame[KEY].isna().any().any()
            or (frame[KEY] < 0).any().any()
            or frame[CATEGORY].isna().any()
            or (frame[CATEGORY] < 0).any()
            or not frame["dt"].eq(target.isoformat()).all()
        ):
            raise ValueError("Invalid target date or business key")
        for name in CONTEXT:
            values = frame[name].to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(values).any():
                raise ValueError(f"Infinite historical context value: {name}")
        for name in ("activity_flag", "holiday_flag"):
            values = frame[name].dropna().to_numpy()
            if not np.isin(values, [0, 1]).all():
                raise ValueError(f"Invalid historical context flag: {name}")
        frame[SALE] = sales[:, 6:22].sum(axis=1)
        frame[STOCK] = flags[:, 6:22].sum(axis=1)
        parts.append(frame.drop(columns="dt"))
    if not parts:
        raise ValueError(f"No training observations found for {target}")
    result = pd.concat(parts, ignore_index=True).set_index(KEY).sort_index()
    if (
        not result.index.is_unique
        or not result.index.equals(members)
        or not np.array_equal(
            result[CATEGORY].to_numpy(dtype=float),
            catalog.reindex(members).to_numpy(dtype=float),
        )
    ):
        raise ValueError("Target-day keys or category membership changed")
    stock = result[STOCK].to_numpy()
    if not np.isfinite(stock).all() or (stock < 0).any() or (stock > 16).any():
        raise ValueError("Invalid selling-window stockout count")
    return result


def _feature_day(history, target, members, names):
    features = history.predict(target).reindex(members)
    matrix_values = features.loc[:, list(names)].to_numpy(dtype=np.float32)
    if (
        not features.index.equals(members)
        or np.isinf(matrix_values).any()
        or len(features) != len(members)
    ):
        raise ValueError("Invalid or misaligned Phase 8 predictors")
    origin = pd.Timestamp(target - timedelta(days=1))
    latest = history.latest.reindex(members)
    if latest.isna().any() or (latest > origin).any():
        raise ValueError("Feature history extends beyond its forecast origin")
    output = features.loc[:, list(names)].copy()
    output.insert(0, "latest_eligible_observation_date", latest.to_numpy())
    output.insert(0, "history_cutoff", origin)
    output.insert(0, "forecast_origin_date", origin)
    output.insert(0, "target_date", pd.Timestamp(target))
    output = output.reset_index()
    return output, features.loc[:, list(names)], matrix_values


def _emit(name, frame, stage, writers, hashes, row_counts, stack):
    for column in frame.select_dtypes(include=["datetime"]).columns:
        frame[column] = pd.to_datetime(frame[column]).astype("datetime64[ns]")
    table = pa.Table.from_pandas(frame, preserve_index=False)
    if name not in writers:
        writers[name] = stack.enter_context(
            pq.ParquetWriter(
                stage / f"{name}.parquet",
                table.schema,
                compression="zstd",
            )
        )
        hashes[name] = hashlib.sha256()
    else:
        table = table.cast(writers[name].schema, safe=True)
    writers[name].write_table(table)
    hashes[name].update(
        pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
    )
    row_counts[name] = row_counts.get(name, 0) + len(frame)


def _store_feature_row(matrix_file, target, features, series_count, feature_cursor):
    rows = date_slice(target.isoformat(), series_count)
    if rows.start != feature_cursor:
        raise ValueError("Predictor rows are not contiguous and chronological")
    matrix_file[rows] = features
    return rows.stop


def _store_label_row(label_file, stock_file, target, observed, series_count, cursor):
    rows = date_slice(target.isoformat(), series_count)
    if rows.start != cursor or len(observed) != series_count:
        raise ValueError("Label rows are not aligned to the frozen membership")
    label_file[rows] = observed[SALE].to_numpy(dtype=np.float32)
    stock_file[rows] = observed[STOCK].to_numpy(dtype=np.uint8)
    return rows.stop


@contextmanager
def _matrix_columns(
    matrix_file, rows, feature_names, selected_names, *, directory=None, batch_size=8192
):
    """Expose contiguous rows directly, or project columns into bounded scratch."""
    if batch_size < 1:
        raise ValueError("Matrix batch size must be positive")
    source = matrix_file[rows]
    if tuple(selected_names) == tuple(feature_names):
        yield source
        return
    positions = [feature_names.index(name) for name in selected_names]
    if directory is None and isinstance(matrix_file, np.memmap):
        directory = Path(matrix_file.filename).parent
    with temporary_memmap_matrix(
        (len(source), len(positions)), dtype=source.dtype, directory=directory
    ) as selected:
        for start in range(0, len(source), batch_size):
            stop = min(start + batch_size, len(source))
            selected[start:stop] = source[start:stop][:, positions]
        yield selected


def _close_memmap(matrix_file):
    if not matrix_file._mmap.closed:
        matrix_file.flush()
        matrix_file._mmap.close()


def _check_fit_budget(scope, config):
    if scope != "development":
        return
    process = psutil.Process()
    if (
        process.memory_info().rss
        > config["resource_limits"]["maximum_process_memory_bytes"]
        or psutil.virtual_memory().available < 250_000_000
    ):
        raise RuntimeError("Measured Phase 8 process memory budget was exceeded")


def _fit_candidate(model_name, params, x_train, y_train, x_validation):
    if isinstance(x_train, np.memmap):
        estimator = isolated_fit(
            model_name, params, x_train, y_train, Path(x_train.filename).parent
        )
    else:
        estimator = make_estimator(model_name, params)
        estimator.fit(x_train, y_train)
    raw = np.asarray(estimator.predict(x_validation), dtype=float)
    if raw.shape != (len(x_validation),) or not np.isfinite(raw).all():
        raise ValueError("Candidate returned invalid validation predictions")
    return estimator, np.maximum(raw, 0)


def _tune_fold(
    config, fold, matrix_file, labels_file, label_cursor, series_count, names
):
    indices = feature_sets(config)["A"]
    training = row_slice(
        fold["inner_training_start"], fold["inner_training_end"], series_count
    )
    validation = row_slice(
        fold["inner_validation_start"], fold["inner_validation_end"], series_count
    )
    if (
        validation.stop > label_cursor
        or fold["inner_validation_end"] >= fold["validation_start"]
    ):
        raise ValueError("Inner validation is not strictly earlier than the outer fold")
    with ExitStack() as resources:
        x_train = resources.enter_context(
            _matrix_columns(matrix_file, training, names, indices)
        )
        y_train = np.asarray(labels_file[training], dtype=np.float32)
        x_validation = resources.enter_context(
            _matrix_columns(matrix_file, validation, names, indices)
        )
        y_validation = np.asarray(labels_file[validation], dtype=float)
        if (
            not len(y_train)
            or not len(y_validation)
            or not np.isfinite(y_train).all()
            or not np.isfinite(y_validation).all()
            or np.abs(y_validation).sum() == 0
        ):
            raise ValueError("Inner tuning rows are empty or have invalid labels")
        records = []
        selected = {}
        for model_name in MODEL_NAMES:
            candidates = candidate_parameters(model_name, config)
            scores = []
            for index, parameters in enumerate(candidates):
                started = time.perf_counter()
                estimator, prediction = _fit_candidate(
                    model_name, parameters, x_train, y_train, x_validation
                )
                result = components(y_validation, prediction).sum()
                wape = 100 * result.ae / result.actual_abs
                mae = result.ae / result.matched
                bias = float(result.error / result.matched)
                absolute_bias = abs(bias)
                scores.append(
                    (float(wape), float(mae), absolute_bias, index, parameters)
                )
                records.append(
                    dict(
                        fold=fold["number"],
                        model=model_name,
                        selected_feature_set="A",
                        candidate_index=index,
                        parameters=json.dumps(parameters, sort_keys=True),
                        inner_training_start=fold["inner_training_start"],
                        inner_training_end=fold["inner_training_end"],
                        inner_validation_start=fold["inner_validation_start"],
                        inner_validation_end=fold["inner_validation_end"],
                        training_rows=len(y_train),
                        validation_rows=len(y_validation),
                        wape=float(wape),
                        mae=float(mae),
                        bias=bias,
                        absolute_bias=absolute_bias,
                        fit_seconds=time.perf_counter() - started,
                        selected=False,
                        transfer_source="sample",
                    )
                )
                del estimator, prediction
                gc.collect()
            _, _, _, selected_index, parameters = min(scores)
            selected[model_name] = parameters
            for record in records:
                if (
                    record["fold"] == fold["number"]
                    and record["model"] == model_name
                    and record["candidate_index"] == selected_index
                ):
                    record["selected"] = True
        del x_train, y_train, x_validation, y_validation
        gc.collect()
        return selected, records


def _read_sample_selections(root, configuration_sha, implementation_sha, train_sha):
    parent = root / "data" / "processed" / "ml-v1"
    matches = []
    for folder in parent.glob("sample-*"):
        path = folder / "manifest.json"
        if not path.is_file():
            continue
        manifest = json.loads(path.read_bytes())
        lineage = manifest.get("lineage", {})
        if (
            manifest.get("status") == "complete"
            and manifest.get("scope") == "sample"
            and manifest.get("configuration_sha256") == configuration_sha
            and manifest.get("implementation_sha256")
            in (implementation_sha, COMPATIBLE_DEVELOPMENT_IMPLEMENTATION)
            and lineage.get("training_sha256") == train_sha
            and len(manifest.get("selected_parameters", {})) == 3
        ):
            matches.append((folder, manifest))
    if not matches:
        raise RuntimeError(
            "Run and verify the frozen sample experiment before full development"
        )
    matches.sort(key=lambda item: item[1]["run"])
    folder, manifest = matches[-1]
    for name, digest in manifest["physical"].items():
        if sha256(folder / name) != digest:
            raise ValueError(f"Sample-tuning artifact checksum mismatch: {name}")
    selections = {
        int(fold): values for fold, values in manifest["selected_parameters"].items()
    }
    if set(selections) != {1, 2, 3} or any(
        set(values) != set(MODEL_NAMES) for values in selections.values()
    ):
        raise ValueError("Sample tuning selections are incomplete")
    return folder, manifest, selections


def _prior_development_fit(checkpoints, identity, model, params, cols):
    """Find a specific verified model from the prior resource-only implementation."""
    old_identity = dict(
        identity,
        lineage=dict(
            identity["lineage"],
            implementation_sha256=COMPATIBLE_DEVELOPMENT_IMPLEMENTATION,
        ),
    )
    for receipt in checkpoints.glob("*/receipt.json"):
        item = json.loads(receipt.read_text())
        request = item["request"]
        if (
            request.get("identity") != old_identity
            or request.get("model") != model
            or request.get("parameters") != params
        ):
            continue
        path = receipt.parent / "model.joblib"
        if sha256(path) != item["sha256"]:
            raise ValueError("Prior development model checkpoint checksum mismatch")
        estimator = joblib.load(path)
        if model in ("linear_regression", "ridge"):
            count = estimator.training_rows_
        else:
            resource = estimator.worker_resources_
            count, remainder = divmod(
                resource["projected_bytes"] - resource["parent_rss"] - 500_000_000,
                6 * (cols + 1) * 4,
            )
            if remainder:
                raise ValueError("Prior tree checkpoint row count cannot be reconciled")
        return old_identity, int(count)
    return None, None


def _train_model(
    stage,
    scope,
    fold_number,
    training_cutoff,
    model_name,
    feature_set_name,
    parameters,
    matrix_file,
    labels_file,
    rows,
    series_count,
    feature_names,
    first_features,
    config,
    lineage,
):
    selected_names = feature_sets(config)[feature_set_name]
    identity = dict(
        lineage=lineage,
        scope=scope,
        fold=fold_number,
        cutoff=training_cutoff,
        feature_set=feature_set_name,
        features=list(selected_names),
    )
    checkpoints = stage.parent.parent / ".checkpoints"
    with ExitStack() as resources:
        eligible_rows = len(labels_file[rows])
        prior_identity = None
        if scope == "development":
            prior_identity, prior_count = _prior_development_fit(
                checkpoints, identity, model_name, parameters, len(selected_names)
            )
            if prior_identity is not None:
                if prior_count % series_count or not 0 < prior_count <= eligible_rows:
                    raise ValueError("Prior checkpoint training rows are incompatible")
                days = prior_count // series_count
            else:
                days = resource_training_days(
                    model_name,
                    eligible_rows,
                    len(selected_names),
                    series_count,
                    capture_snapshot().tree_rss_bytes + 300_000_000,
                    config["resource_limits"]["maximum_process_memory_bytes"],
                )
            if model_name == "random_forest":
                days = min(
                    days,
                    config["resource_limits"]["maximum_random_forest_training_rows"]
                    // series_count,
                )
            if days < eligible_rows // series_count:
                offsets = np.linspace(
                    0, eligible_rows // series_count - 1, days, dtype=int
                )
                selected = resources.enter_context(
                    temporary_memmap_matrix(
                        (days * series_count, len(selected_names)), directory=stage
                    )
                )
                y_train = np.empty(days * series_count, dtype=np.float32)
                for i, offset in enumerate(offsets):
                    source_rows = slice(
                        rows.start + offset * series_count,
                        rows.start + (offset + 1) * series_count,
                    )
                    dest = slice(i * series_count, (i + 1) * series_count)
                    positions = [feature_names.index(name) for name in selected_names]
                    selected[dest] = matrix_file[source_rows][:, positions]
                    y_train[dest] = labels_file[source_rows]
                x_train = selected
            else:
                x_train = resources.enter_context(
                    _matrix_columns(matrix_file, rows, feature_names, selected_names)
                )
                y_train = np.asarray(labels_file[rows], dtype=np.float32)
        else:
            x_train = resources.enter_context(
                _matrix_columns(matrix_file, rows, feature_names, selected_names)
            )
            y_train = np.asarray(labels_file[rows], dtype=np.float32)
        if model_name == "random_forest":
            x_train, y_train = bounded_random_forest_rows(
                x_train,
                y_train,
                series_count,
                config["resource_limits"]["maximum_random_forest_training_rows"],
            )
        _check_fit_budget(scope, config)
        started = time.perf_counter()
        if isinstance(matrix_file, np.memmap):
            estimator = isolated_fit(
                model_name,
                parameters,
                x_train,
                y_train,
                stage,
                limit=config["resource_limits"]["maximum_process_memory_bytes"],
                checkpoint=checkpoints,
                identity=prior_identity or identity,
                resume_only=prior_identity is not None,
            )
        else:
            estimator = make_estimator(model_name, parameters)
            estimator.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started
        _check_fit_budget(scope, config)
        folder = stage / "models"
        folder.mkdir(exist_ok=True)
        fold_label = "final" if fold_number == 0 else f"fold-{fold_number}"
        artifact = (
            folder / f"{scope}-{fold_label}-{feature_set_name}-{model_name}.joblib"
        )
        metadata = dict(
            scope=scope,
            fold=fold_label,
            model=model_name,
            feature_set=feature_set_name,
            feature_names=list(selected_names),
            feature_schema_version="1.0",
            training_start=FEATURE_START.isoformat(),
            training_cutoff=training_cutoff,
            eligible_training_rows=eligible_rows,
            fitted_training_rows=len(y_train),
            training_policy="full_population"
            if len(y_train) == eligible_rows
            else "deterministic_complete_day_subsample",
            membership_fingerprint=lineage["membership_fingerprint"],
            dataset_revision=REVISION,
            training_sha256=lineage["training_sha256"],
            feature_registry_sha256=lineage["feature_registry_sha256"],
            configuration_sha256=lineage["configuration_sha256"],
            random_seed=config["seed"],
            hyperparameters=parameters,
            preprocessing=(
                config["preprocessing"]["hist_gradient_boosting"]
                if model_name == "hist_gradient_boosting"
                else config["preprocessing"]["random_forest"]
                if model_name == "random_forest"
                else config["preprocessing"]["linear"]
            ),
            target=config["target"],
            prediction_clipping=config["prediction_clipping"],
            python=platform.python_version(),
        )
        metadata_path = save_bundle(estimator, artifact, metadata)
        bundle = load_bundle(artifact, selected_names, expected_scope=scope)
        check_features = first_features.loc[:, list(selected_names)]
        raw = np.asarray(
            estimator.predict(check_features.to_numpy(dtype=np.float32)), dtype=float
        )
        verified_prediction, _ = predict_batch(bundle, check_features)
        if not np.allclose(
            np.maximum(raw, 0), verified_prediction, rtol=1e-10, atol=1e-10
        ):
            raise ValueError(
                "Serialized model predictions differ from the fitted model"
            )
        record = dict(
            artifact=artifact.relative_to(stage).as_posix(),
            metadata=metadata_path.relative_to(stage).as_posix(),
            scope=scope,
            fold=fold_label,
            feature_set=feature_set_name,
            model=model_name,
            training_cutoff=training_cutoff,
            eligible_training_rows=eligible_rows,
            fitted_training_rows=len(y_train),
            training_policy="full_population"
            if len(y_train) == eligible_rows
            else "deterministic_complete_day_subsample",
            fit_seconds=fit_seconds,
            worker_resources=getattr(estimator, "worker_resources_", None),
            artifact_bytes=artifact.stat().st_size,
            serialized_prediction_verified=True,
            hyperparameters=parameters,
        )
        del estimator, x_train, y_train
        gc.collect()
        return bundle, record


def _add_score(
    accumulators,
    feature_set_name,
    model_name,
    fold,
    cohort,
    mask,
    actual,
    prediction,
    clipped,
):
    key = (feature_set_name, model_name, fold, cohort)
    entry = accumulators.setdefault(
        key,
        {
            "components": dict.fromkeys(METRIC_COMPONENTS, 0.0),
            "clipped": 0,
        },
    )
    values = components(actual[mask], prediction[mask]).sum()
    for name in METRIC_COMPONENTS:
        entry["components"][name] += float(values[name])
    entry["clipped"] += int(clipped[mask].sum())


def _checkpoint_scores(root, identity, actual, prediction, clipped, mask):
    def compute():
        values = components(actual[mask], prediction[mask]).sum()
        return dict(
            totals=np.array([values[name] for name in METRIC_COMPONENTS]),
            clipped=np.array([int(clipped[mask].sum())]),
        )

    result = checkpoint_arrays(
        root,
        identity,
        dict(actual=actual, prediction=prediction, clipped=clipped, mask=mask),
        compute,
    )
    if result["totals"].shape != (len(METRIC_COMPONENTS),) or result[
        "clipped"
    ].shape != (1,):
        raise ValueError("Invalid scoring checkpoint output")
    return result


def _checkpoint_prediction(root, artifact, feature_names, frame, scope, identity):
    def compute():
        bundle = load_bundle(artifact, feature_names, expected_scope=scope)
        prediction, clipped = predict_batch(bundle, frame)
        return dict(prediction=prediction, clipped=clipped)

    result = checkpoint_arrays(
        root,
        dict(
            identity=identity,
            model=sha256(artifact),
            metadata=sha256(artifact.with_suffix(".json")),
            features=list(feature_names),
        ),
        {"predictors": frame.to_numpy(dtype=np.float32)},
        compute,
    )
    if (
        result["prediction"].shape != (len(frame),)
        or result["clipped"].shape != (len(frame),)
        or not np.isfinite(result["prediction"]).all()
        or (result["prediction"] < 0).any()
    ):
        raise ValueError("Invalid prediction checkpoint output")
    return result["prediction"], result["clipped"]


def _metrics_frame(accumulators, scope):
    records = []
    for (feature_set_name, model_name, fold, cohort), entry in sorted(
        accumulators.items()
    ):
        values = score_metrics(pd.DataFrame([entry["components"]])).iloc[0].to_dict()
        total = int(entry["components"]["targets"])
        records.append(
            {
                **values,
                "scope": scope,
                "feature_set": feature_set_name,
                "model": model_name,
                "fold": fold,
                "cohort": cohort,
                "clipped": entry["clipped"],
                "clipped_pct": (100 * entry["clipped"] / total if total else np.nan),
            }
        )
    return pd.DataFrame.from_records(records)


def _verify_existing_artifact(final, run, logical):
    prior = json.loads((final / "manifest.json").read_bytes())
    if (
        prior.get("status") != "complete"
        or prior.get("run") != run
        or prior.get("logical") != logical
        or not prior.get("physical")
        or any(
            (final / name).is_symlink() or sha256(final / name) != digest
            for name, digest in prior["physical"].items()
        )
    ):
        raise ValueError("Inconsistent or corrupted existing Phase 8 artifact")


def _leaderboard(scope, baseline_folder, metrics_frame, fit_records):
    ml = metrics_frame.query("fold == 0 and cohort == 'all'").copy()
    ml["candidate_type"] = "machine_learning"
    baseline_metrics = pd.read_csv(baseline_folder / "metrics.csv")
    baseline = baseline_metrics.query("family == 'common' and group == 'all'").copy()
    if set(baseline.model) != {
        "persistence",
        "seasonal_naive",
        "ma7",
        "ma28",
    }:
        raise ValueError("Phase 7 statistical comparison is incomplete")
    baseline["scope"] = scope
    baseline["feature_set"] = "statistical_baseline"
    baseline["fold"] = 0
    baseline["cohort"] = "all"
    baseline["candidate_type"] = "statistical"
    baseline["clipped"] = 0
    baseline["clipped_pct"] = 0.0
    fit = pd.DataFrame(fit_records)
    if "training_policy" not in fit:
        fit["training_policy"] = "unspecified"
    model_fit = fit.groupby(["feature_set", "model"], as_index=False).agg(
        training_seconds=("fit_seconds", "sum"),
        model_size_bytes=("artifact_bytes", "max"),
        training_policy=(
            "training_policy",
            lambda values: (
                "full_population"
                if values.eq("full_population").all()
                else "deterministic_complete_day_subsample"
                if values.eq("deterministic_complete_day_subsample").any()
                else "unspecified"
            ),
        ),
    )
    ml = ml.merge(
        model_fit, on=["feature_set", "model"], how="left", validate="one_to_one"
    )
    baseline["training_seconds"] = np.nan
    baseline["model_size_bytes"] = np.nan
    baseline["training_policy"] = "statistical"
    columns = [
        "scope",
        "model",
        "feature_set",
        "candidate_type",
        "fold",
        "cohort",
        "targets",
        "matched",
        "coverage_pct",
        "mae",
        "rmse",
        "wape",
        "mape",
        "bias",
        "clipped",
        "clipped_pct",
        "training_seconds",
        "model_size_bytes",
        "training_policy",
    ]
    result = pd.concat([ml, baseline], ignore_index=True, sort=False)
    result = result.reindex(columns=columns)
    result["absolute_bias"] = result.bias.abs()
    return result.sort_values(
        ["wape", "mae", "absolute_bias", "candidate_type", "model", "feature_set"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)


def _select_champions(leaderboard):
    valid = leaderboard[
        leaderboard.candidate_type.isin(["machine_learning", "statistical"])
        & leaderboard.coverage_pct.eq(100)
        & leaderboard.wape.notna()
    ].sort_values(
        ["wape", "mae", "absolute_bias", "candidate_type", "model", "feature_set"],
        kind="stable",
    )
    if valid.empty:
        raise ValueError("No complete candidate is eligible for champion selection")
    champion = valid.iloc[0]
    group_a = valid[
        (valid.candidate_type == "machine_learning") & (valid.feature_set == "A")
    ]
    if group_a.empty:
        raise ValueError("No complete Group A ML model is eligible")
    return {
        "overall": {
            "model": champion.model,
            "feature_set": champion.feature_set,
            "candidate_type": champion.candidate_type,
            "wape": float(champion.wape),
            "mae": float(champion.mae),
        },
        "best_group_a": {
            "model": group_a.iloc[0].model,
            "wape": float(group_a.iloc[0].wape),
            "mae": float(group_a.iloc[0].mae),
        },
    }


def build(root, scope, batch_size=None):
    """Run sample-first nested tuning, walk-forward scoring and May 30 inference."""
    root = Path(root).resolve()
    config, config_path = load_configuration(root)
    baseline_path = root / "configs" / "baselines.toml"
    baseline_config = tomllib.loads(baseline_path.read_text(encoding="utf-8"))
    free_disk, available_memory = check_resource_headroom(root, scope, config)
    if batch_size is None:
        batch_size = config["resource_limits"]["source_batch_size"]
    if batch_size < 1:
        raise ValueError("Source batch size must be positive")
    started = time.perf_counter()
    initial_peak = getattr(
        psutil.Process().memory_info(),
        "peak_wset",
        psutil.Process().memory_info().rss,
    )
    revision, dirty = git_state(root)
    config_sha = sha256(config_path)
    baseline_config_sha = sha256(baseline_path)
    implementation_sha = _implementation_fingerprint(root)
    definitions = registry()
    registry_bytes = json.dumps(
        definitions, sort_keys=True, separators=(",", ":")
    ).encode()
    registry_sha = hashlib.sha256(registry_bytes).hexdigest()
    verified = verify_inputs(root, scope, membership_cutoff=LAST_TARGET.isoformat())
    phase5_file, phase5_dates, receipt, _ = read_source(root, scope)
    try:
        phase6_archive, phase6_manifest, phase6_manifest_sha, definitions = (
            _verify_phase6(
                root, scope, baseline_config, receipt["output_sha256"]["daily"]
            )
        )
        baseline_folder, baseline_manifest, members = _verify_baseline(
            root, scope, verified, phase6_manifest_sha
        )
        if receipt["source_sha256"] != verified["train_sha256"]:
            raise ValueError("Phase 5 full-file provenance mismatch")
        series_count = 100 if scope == "sample" else 50000
        if len(members) != series_count:
            raise ValueError("Frozen Phase 7 membership count is incompatible")
        history = _read_initial_history(phase5_file, phase5_dates, members)
    finally:
        phase5_file.close()
    if receipt["output_sha256"]["daily"] != phase6_manifest["input_sha256"]:
        raise ValueError("Phase 5 and Phase 6 daily checksums differ")
    feature_names = tuple(definitions)
    features_by_set = feature_sets(config)
    names = tuple(feature_names)
    training_days = date_range(FEATURE_START.isoformat(), LAST_TARGET.isoformat())
    rows_capacity = len(training_days) * series_count
    matrix_bytes = rows_capacity * len(names) * np.dtype(np.float32).itemsize
    if scope == "development" and free_disk < (
        config["resource_limits"]["minimum_free_disk_bytes"] + matrix_bytes
    ):
        raise RuntimeError("Insufficient disk headroom for bounded training matrices")
    parent = root / "data" / "processed" / "ml-v1"
    parent.mkdir(parents=True, exist_ok=True)
    run = (
        f"{scope}-{config_sha[:12]}-{baseline_config_sha[:12]}-"
        f"{implementation_sha[:12]}-"
        f"{verified['train_sha256'][:12]}-{phase6_manifest_sha[:12]}"
    )
    final = parent / run
    checkpoint_run = (
        run.replace(
            implementation_sha[:12], COMPATIBLE_DEVELOPMENT_IMPLEMENTATION[:12], 1
        )
        if scope == "development"
        else run
    )
    lineage = dict(
        dataset_revision=REVISION,
        training_sha256=verified["train_sha256"],
        source_daily_sha256=receipt["output_sha256"]["daily"],
        source_preprocessing_manifest_sha256=sha256(
            root / receipt["artifact_path"] / "preprocessing-manifest.json"
        ),
        source_preprocessing_configuration=receipt["configuration_fingerprint"],
        source_preprocessing_implementation=receipt["implementation_fingerprint"],
        phase6_feature_artifact=phase6_archive.name,
        phase6_feature_manifest_sha256=phase6_manifest_sha,
        phase6_feature_implementation=phase6_manifest["implementation_fingerprint"],
        phase7_baseline_run=baseline_manifest["run"],
        phase7_baseline_manifest_sha256=sha256(baseline_folder / "manifest.json"),
        membership_fingerprint=sha256_membership(members.tolist()),
        sample_membership_fingerprint=verified["sample_membership_fingerprint"],
        membership_count=series_count,
        configuration_sha256=config_sha,
        baseline_configuration_sha256=baseline_config_sha,
        feature_registry_sha256=registry_sha,
        feature_fingerprint_a=feature_fingerprint(features_by_set["A"]),
        feature_fingerprint_b=feature_fingerprint(features_by_set["B"]),
        implementation_sha256=implementation_sha,
    )
    if scope == "development":
        _, sample_manifest, sample_selections = _read_sample_selections(
            root,
            config_sha,
            implementation_sha,
            verified["train_sha256"],
        )
    else:
        sample_manifest, sample_selections = None, None
    with ExitStack() as resources:
        matrix_temp = resources.enter_context(
            tempfile.TemporaryDirectory(dir=parent, prefix=".matrix-")
        )
        stage_temp = resources.enter_context(
            tempfile.TemporaryDirectory(dir=parent, prefix=".stage-")
        )
        resources.enter_context(
            threadpool_limits(limits=config["resource_limits"]["thread_count"])
        )
        stage = Path(stage_temp) / "result"
        stage.mkdir()
        matrix_file = np.memmap(
            Path(matrix_temp) / "predictors.bin",
            mode="w+",
            dtype=np.float32,
            shape=(rows_capacity, len(names)),
        )
        resources.callback(_close_memmap, matrix_file)
        labels_file = np.memmap(
            Path(matrix_temp) / "labels.bin",
            mode="w+",
            dtype=np.float32,
            shape=(rows_capacity,),
        )
        resources.callback(_close_memmap, labels_file)
        stock_file = np.memmap(
            Path(matrix_temp) / "stockouts.bin",
            mode="w+",
            dtype=np.uint8,
            shape=(rows_capacity,),
        )
        resources.callback(_close_memmap, stock_file)
        writers = {}
        hashes = {}
        row_counts = {}
        fit_records = []
        tuning_records = []
        selected_parameters = {}
        model_records = []
        resource_restrictions = []
        accumulators = {}
        feature_cursor = 0
        label_cursor = 0
        historical_path = phase6_archive / "historical.parquet"
        source_labels = phase6_archive / "labels.parquet"
        source_scoring = phase6_archive / "eligibility.parquet"
        with ExitStack() as stack:
            historical = pq.ParquetFile(historical_path)
            labels = pq.ParquetFile(source_labels)
            eligibility = pq.ParquetFile(source_scoring)
            if (
                historical.num_row_groups != 41
                or labels.num_row_groups != 42
                or eligibility.num_row_groups != 42
            ):
                raise ValueError("Phase 6 historical row groups are incompatible")
            for index in range(historical.num_row_groups):
                feature_frame = historical.read_row_group(index).to_pandas()
                label_frame = labels.read_row_group(index + 1).to_pandas()
                scoring_frame = eligibility.read_row_group(index + 1).to_pandas()
                target = pd.Timestamp(feature_frame["target_date"].iloc[0]).date()
                expected_target = FEATURE_START + timedelta(days=index)
                if (
                    target != expected_target
                    or feature_frame["target_date"].nunique() != 1
                    or not feature_frame["forecast_origin_date"]
                    .eq(pd.Timestamp(target - timedelta(days=1)))
                    .all()
                    or not feature_frame["history_cutoff"]
                    .eq(pd.Timestamp(target - timedelta(days=1)))
                    .all()
                    or not label_frame["target_date"].eq(pd.Timestamp(target)).all()
                    or not scoring_frame["target_date"].eq(pd.Timestamp(target)).all()
                ):
                    raise ValueError("Phase 6 feature and label dates are misaligned")
                feature_keys = pd.MultiIndex.from_frame(feature_frame[KEY])
                label_keys = pd.MultiIndex.from_frame(label_frame[KEY])
                scoring_keys = pd.MultiIndex.from_frame(scoring_frame[KEY])
                if (
                    not feature_keys.is_unique
                    or not feature_keys.equals(members)
                    or not label_keys.equals(members)
                    or not scoring_keys.equals(members)
                ):
                    raise ValueError("Phase 6 feature-label membership is misaligned")
                if (
                    (
                        feature_frame["latest_eligible_observation_date"]
                        > pd.Timestamp(target - timedelta(days=1))
                    ).any()
                    or not np.isfinite(label_frame[SALE].to_numpy(dtype=float)).all()
                    or (label_frame[SALE] < 0).any()
                    or not scoring_frame[STOCK].between(0, 16).all()
                ):
                    raise ValueError(
                        "Phase 6 training values violate their data contract"
                    )
                matrix_values = feature_frame.loc[:, list(names)].to_numpy(
                    dtype=np.float32
                )
                if np.isinf(matrix_values).any():
                    raise ValueError("Phase 6 predictors contain infinite values")
                feature_output = feature_frame[
                    [
                        *KEY,
                        "target_date",
                        "forecast_origin_date",
                        "history_cutoff",
                        "latest_eligible_observation_date",
                        *names,
                    ]
                ]
                label_output = label_frame[[*KEY, "target_date", SALE]]
                scoring_output = scoring_frame[[*KEY, "target_date", STOCK]]
                _emit(
                    "predictors",
                    feature_output,
                    stage,
                    writers,
                    hashes,
                    row_counts,
                    stack,
                )
                _emit(
                    "labels",
                    label_output,
                    stage,
                    writers,
                    hashes,
                    row_counts,
                    stack,
                )
                _emit(
                    "scoring_metadata",
                    scoring_output,
                    stage,
                    writers,
                    hashes,
                    row_counts,
                    stack,
                )
                feature_cursor = _store_feature_row(
                    matrix_file, target, matrix_values, series_count, feature_cursor
                )
                label_cursor = _store_label_row(
                    labels_file,
                    stock_file,
                    target,
                    label_frame.set_index(KEY)[[SALE]].join(
                        scoring_frame.set_index(KEY)[[STOCK]],
                        validate="one_to_one",
                    ),
                    series_count,
                    label_cursor,
                )
            if feature_cursor != label_cursor:
                raise ValueError("Phase 6 feature and label rows do not align")
            raw_path = verified["input"]["path"]
            for fold in config["folds"]:
                if scope == "sample":
                    selected, tuning_rows = _tune_fold(
                        config,
                        fold,
                        matrix_file,
                        labels_file,
                        label_cursor,
                        series_count,
                        names,
                    )
                    tuning_records.extend(tuning_rows)
                else:
                    selected = sample_selections[fold["number"]]
                    for model_name, parameters in selected.items():
                        tuning_records.append(
                            dict(
                                fold=fold["number"],
                                model=model_name,
                                selected_feature_set="A",
                                candidate_index=-1,
                                parameters=json.dumps(parameters, sort_keys=True),
                                inner_training_start=fold["inner_training_start"],
                                inner_training_end=fold["inner_training_end"],
                                inner_validation_start=fold["inner_validation_start"],
                                inner_validation_end=fold["inner_validation_end"],
                                training_rows=np.nan,
                                validation_rows=np.nan,
                                wape=np.nan,
                                mae=np.nan,
                                fit_seconds=0.0,
                                selected=True,
                                transfer_source=sample_manifest["run"],
                            )
                        )
                selected_parameters[str(fold["number"])] = selected
                training_rows = row_slice(
                    FEATURE_START.isoformat(),
                    fold["training_cutoff"],
                    series_count,
                )
                if training_rows.stop > label_cursor:
                    raise ValueError("Outer-fold training includes unrevealed labels")
                first_target = date.fromisoformat(fold["validation_start"])
                _, first_features, _ = _feature_day(
                    history, first_target, members, names
                )
                bundles = {}
                for feature_set_name in ("A", "B"):
                    for model_name in MODEL_NAMES:
                        if scope == "development":
                            _close_memmap(matrix_file)
                            matrix_file = np.memmap(
                                Path(matrix_temp) / "predictors.bin",
                                mode="r+",
                                dtype=np.float32,
                                shape=(rows_capacity, len(names)),
                            )
                            resources.callback(_close_memmap, matrix_file)
                            gc.collect()
                        try:
                            bundle, record = _train_model(
                                stage,
                                scope,
                                fold["number"],
                                fold["training_cutoff"],
                                model_name,
                                feature_set_name,
                                selected[model_name],
                                matrix_file,
                                labels_file,
                                training_rows,
                                series_count,
                                names,
                                first_features,
                                config,
                                lineage,
                            )
                        except RuntimeError as exc:
                            if (
                                scope != "development"
                                or model_name != "random_forest"
                                or not any(
                                    token in str(exc).lower()
                                    for token in (
                                        "projection",
                                        "budget",
                                        "headroom",
                                        "available memory",
                                    )
                                )
                            ):
                                raise
                            resource_restrictions.append(
                                dict(
                                    fold=fold["number"],
                                    feature_set=feature_set_name,
                                    model=model_name,
                                    reason=str(exc),
                                )
                            )
                            continue
                        bundles[(feature_set_name, model_name)] = (
                            stage / record["artifact"]
                        )
                        fit_records.append(record)
                        model_records.append(bundle.metadata)
                        del bundle
                for target_iso in date_range(
                    fold["validation_start"], fold["validation_end"]
                ):
                    target = date.fromisoformat(target_iso)
                    feature_output, feature_frame, matrix_values = _feature_day(
                        history, target, members, names
                    )
                    feature_cursor = _store_feature_row(
                        matrix_file,
                        target,
                        matrix_values,
                        series_count,
                        feature_cursor,
                    )
                    _emit(
                        "predictors",
                        feature_output,
                        stage,
                        writers,
                        hashes,
                        row_counts,
                        stack,
                    )
                    target_predictions = {}
                    for feature_set_name in ("A", "B"):
                        selected_names = features_by_set[feature_set_name]
                        input_frame = feature_frame.loc[:, list(selected_names)]
                        for model_name in MODEL_NAMES:
                            if (feature_set_name, model_name) not in bundles:
                                prediction = np.full(series_count, np.nan)
                                clipped = np.zeros(series_count, dtype=bool)
                            else:
                                prediction, clipped = _checkpoint_prediction(
                                    parent / ".prediction-checkpoints",
                                    bundles[(feature_set_name, model_name)],
                                    selected_names,
                                    input_frame,
                                    scope,
                                    dict(
                                        run=checkpoint_run,
                                        target=target_iso,
                                        fold=fold["number"],
                                        model=model_name,
                                        feature_set=feature_set_name,
                                    ),
                                )
                            target_predictions[(feature_set_name, model_name)] = (
                                prediction,
                                clipped,
                            )
                            prediction_output = members.to_frame(index=False)
                            prediction_output["target_date"] = pd.Timestamp(target)
                            prediction_output["fold"] = fold["number"]
                            prediction_output["feature_set"] = feature_set_name
                            prediction_output["model"] = model_name
                            prediction_output["prediction"] = prediction
                            prediction_output["clipped"] = clipped
                            _emit(
                                "predictions",
                                prediction_output,
                                stage,
                                writers,
                                hashes,
                                row_counts,
                                stack,
                            )
                    observed = _read_target_day(
                        raw_path, target, members, history.catalog, batch_size
                    )
                    label_output = (
                        observed[[SALE]]
                        .assign(target_date=pd.Timestamp(target))
                        .reset_index()
                    )
                    scoring_output = (
                        observed[[STOCK]]
                        .assign(target_date=pd.Timestamp(target))
                        .reset_index()
                    )
                    _emit(
                        "labels",
                        label_output[[*KEY, "target_date", SALE]],
                        stage,
                        writers,
                        hashes,
                        row_counts,
                        stack,
                    )
                    _emit(
                        "scoring_metadata",
                        scoring_output[[*KEY, "target_date", STOCK]],
                        stage,
                        writers,
                        hashes,
                        row_counts,
                        stack,
                    )
                    label_cursor = _store_label_row(
                        labels_file,
                        stock_file,
                        target,
                        observed,
                        series_count,
                        label_cursor,
                    )
                    actual = observed[SALE].to_numpy(dtype=float)
                    target_stock = observed[STOCK].to_numpy(dtype=int)
                    cohorts = {
                        "all": np.ones(series_count, dtype=bool),
                        "stockout_0": target_stock == 0,
                        "stockout_1_15": (target_stock >= 1) & (target_stock <= 15),
                        "stockout_16": target_stock == 16,
                    }
                    if len(actual) != series_count or not np.isfinite(actual).all():
                        raise ValueError("Target labels are incomplete or nonfinite")
                    for (feature_set_name, model_name), (
                        prediction,
                        clipped,
                    ) in target_predictions.items():
                        for cohort, mask in cohorts.items():
                            result = _checkpoint_scores(
                                parent / ".scoring-checkpoints",
                                dict(
                                    run=checkpoint_run,
                                    target=target_iso,
                                    feature_set=feature_set_name,
                                    model=model_name,
                                    cohort=cohort,
                                ),
                                actual,
                                prediction,
                                clipped,
                                mask,
                            )
                            for number in (fold["number"], 0):
                                entry = accumulators.setdefault(
                                    (feature_set_name, model_name, number, cohort),
                                    {
                                        "components": dict.fromkeys(
                                            METRIC_COMPONENTS, 0.0
                                        ),
                                        "clipped": 0,
                                    },
                                )
                                for name, value in zip(
                                    METRIC_COMPONENTS, result["totals"], strict=True
                                ):
                                    entry["components"][name] += float(value)
                                entry["clipped"] += int(result["clipped"][0])
                    history.observe(target, observed)
                    if scope == "development":
                        del (
                            feature_output,
                            feature_frame,
                            matrix_values,
                            target_predictions,
                            prediction_output,
                            input_frame,
                            label_output,
                            scoring_output,
                            actual,
                            target_stock,
                            cohorts,
                            observed,
                        )
                        gc.collect()
                del bundles
                gc.collect()
            final_training = row_slice(
                FEATURE_START.isoformat(), LAST_TARGET.isoformat(), series_count
            )
            if (
                feature_cursor != rows_capacity
                or label_cursor != rows_capacity
                or history.origin != LAST_TARGET
            ):
                raise ValueError("Extended feature replay did not reach May 29")
            final_features, final_frame, _ = _feature_day(
                history, INFERENCE_TARGET, members, names
            )
            _emit(
                "inference_features",
                final_features,
                stage,
                writers,
                hashes,
                row_counts,
                stack,
            )
            inference_predictions = []
            final_parameters = selected_parameters["3"]
            for feature_set_name in ("A", "B"):
                selected_names = features_by_set[feature_set_name]
                input_frame = final_frame.loc[:, list(selected_names)]
                for model_name in MODEL_NAMES:
                    if any(
                        item["model"] == model_name
                        and item["feature_set"] == feature_set_name
                        for item in resource_restrictions
                    ):
                        continue
                    if scope == "development":
                        _close_memmap(matrix_file)
                        matrix_file = np.memmap(
                            Path(matrix_temp) / "predictors.bin",
                            mode="r+",
                            dtype=np.float32,
                            shape=(rows_capacity, len(names)),
                        )
                        resources.callback(_close_memmap, matrix_file)
                        gc.collect()
                    try:
                        bundle, record = _train_model(
                            stage,
                            scope,
                            0,
                            LAST_TARGET.isoformat(),
                            model_name,
                            feature_set_name,
                            final_parameters[model_name],
                            matrix_file,
                            labels_file,
                            final_training,
                            series_count,
                            names,
                            final_frame,
                            config,
                            lineage,
                        )
                    except RuntimeError as exc:
                        if (
                            scope != "development"
                            or model_name != "random_forest"
                            or not any(
                                token in str(exc).lower()
                                for token in (
                                    "projection",
                                    "budget",
                                    "headroom",
                                    "available memory",
                                )
                            )
                        ):
                            raise
                        resource_restrictions.append(
                            dict(
                                fold=0,
                                feature_set=feature_set_name,
                                model=model_name,
                                reason=str(exc),
                            )
                        )
                        continue
                    fit_records.append(record)
                    model_records.append(bundle.metadata)
                    prediction, clipped = _checkpoint_prediction(
                        parent / ".prediction-checkpoints",
                        stage / record["artifact"],
                        selected_names,
                        input_frame,
                        scope,
                        dict(
                            run=checkpoint_run,
                            target=INFERENCE_TARGET.isoformat(),
                            fold=0,
                            model=model_name,
                            feature_set=feature_set_name,
                        ),
                    )
                    output = members.to_frame(index=False)
                    output["target_date"] = pd.Timestamp(INFERENCE_TARGET)
                    output["feature_set"] = feature_set_name
                    output["model"] = model_name
                    output["prediction"] = prediction
                    output["clipped"] = clipped
                    inference_predictions.append(output)
                    del bundle
            inference_output = pd.concat(inference_predictions, ignore_index=True)
            _emit(
                "inference_predictions",
                inference_output,
                stage,
                writers,
                hashes,
                row_counts,
                stack,
            )
            stack.close()
        matrix_file.flush()
        labels_file.flush()
        stock_file.flush()
        metrics_frame = _metrics_frame(accumulators, scope)
        leaderboard = _leaderboard(scope, baseline_folder, metrics_frame, fit_records)
        champions = _select_champions(leaderboard)
        metrics_frame.to_csv(stage / "metrics.csv", index=False)
        leaderboard.to_csv(stage / "leaderboard.csv", index=False)
        pd.DataFrame(tuning_records).to_csv(stage / "tuning.csv", index=False)
        (stage / "selected_parameters.json").write_text(
            json.dumps(selected_parameters, indent=2), encoding="utf-8"
        )
        (stage / "model_registry.json").write_text(
            json.dumps(model_records, indent=2), encoding="utf-8"
        )
        (stage / "feature_registry.json").write_text(
            json.dumps(definitions, indent=2), encoding="utf-8"
        )
        shutil.copyfile(config_path, stage / "frozen.toml")
        shutil.copyfile(baseline_path, stage / "baseline-frozen.toml")
        physical = {
            path.relative_to(stage).as_posix(): sha256(path)
            for path in stage.rglob("*")
            if path.is_file()
        }
        artifact_bytes = {
            path.relative_to(stage).as_posix(): path.stat().st_size
            for path in stage.rglob("*")
            if path.is_file()
        }
        logical = {name: digest.hexdigest() for name, digest in hashes.items()}
        current_peak = getattr(
            psutil.Process().memory_info(),
            "peak_wset",
            psutil.Process().memory_info().rss,
        )
        manifest = dict(
            status="complete",
            run=run,
            scope=scope,
            dataset_revision=REVISION,
            code_revision=revision,
            worktree_dirty=dirty,
            configuration_sha256=config_sha,
            baseline_configuration_sha256=baseline_config_sha,
            implementation_sha256=implementation_sha,
            lineage=lineage,
            folds=config["folds"],
            selected_parameters=selected_parameters,
            sample_tuning_source=None
            if sample_manifest is None
            else sample_manifest["run"],
            feature_sets={name: list(value) for name, value in features_by_set.items()},
            model_status={
                "linear_regression": "complete",
                "ridge": "complete",
                "random_forest": "resource_restricted"
                if resource_restrictions
                else "complete",
                "hist_gradient_boosting": "complete",
                "xgboost": (
                    "skipped_dependency_not_installed"
                    if importlib.util.find_spec("xgboost") is None
                    else "skipped_optional_candidate_not_enabled"
                ),
                "lightgbm": (
                    "skipped_dependency_not_installed"
                    if importlib.util.find_spec("lightgbm") is None
                    else "skipped_optional_candidate_not_enabled"
                ),
            },
            champions=champions,
            resource_restrictions=resource_restrictions,
            output_rows=row_counts,
            logical=logical,
            physical=physical,
            artifact_bytes=artifact_bytes,
            resources=dict(
                runtime_seconds=time.perf_counter() - started,
                source_batch_size=batch_size,
                fit_records=fit_records,
                available_memory_before=available_memory,
                free_disk_before=free_disk,
                process_peak_working_set_bytes=int(current_peak),
                process_peak_delta_bytes=max(0, int(current_peak) - int(initial_peak)),
                maximum_process_memory_bytes=config["resource_limits"][
                    "maximum_process_memory_bytes"
                ],
                memory_mapped_matrix_bytes=matrix_bytes,
                staged_bytes=sum(artifact_bytes.values()),
            ),
            software=dict(
                python=platform.python_version(),
                numpy=np.__version__,
                pandas=pd.__version__,
                pyarrow=pa.__version__,
                scikit_learn=__import__("sklearn").__version__,
                joblib=__import__("joblib").__version__,
                cpu_count=os.cpu_count(),
                platform=platform.platform(),
            ),
        )
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        if final.exists():
            _verify_existing_artifact(final, run, logical)
        else:
            stage.rename(final)
        del matrix_file, labels_file, stock_file
        gc.collect()
    return final
