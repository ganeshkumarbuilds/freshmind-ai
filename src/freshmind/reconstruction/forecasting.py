"""Canonical A/B/C Ridge comparisons using verified causal demand histories."""

import hashlib
import json
import shutil
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.features.history import CATEGORY, CONTEXT, KEY, SALE, STOCK, History
from freshmind.features.registry import registry
from freshmind.forecasting.inference import load_bundle, predict_batch, save_bundle
from freshmind.forecasting.memory_diagnostics import run_supervised_subprocess
from freshmind.forecasting.memory_efficient_preprocessing import (
    estimate_bounded_pipeline_memory,
)
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget
from freshmind.preprocessing.loading import REVISION

from .loading import DATES, verify_artifact
from .pipeline import DEMAND, sample_indices

KEY_DATE = [*KEY, "target_date"]
FEATURES = tuple(registry())
GROUP_A = tuple(n for n, r in registry().items() if r["family"] == "A")
FOLDS = ((1, 41), (2, 48), (3, 55), (0, 62))


def feature_replay(root, reconstruction):
    manifest = verify_artifact(reconstruction)
    if manifest["scope"] != "development":
        raise ValueError("Full pooled context requires development reconstruction")
    parent = reconstruction.parent
    final = parent / f"features-{reconstruction.name}"
    if final.exists():
        existing = verify_artifact(final)
        if existing["reconstruction_sha256"] != sha256(
            reconstruction / "manifest.json"
        ):
            raise ValueError("Stale reconstructed features")
        return final
    history = History()
    counts = 0
    peak = 0
    with tempfile.TemporaryDirectory(dir=parent) as tmp, ExitStack() as stack:
        stage = Path(tmp) / "result"
        stage.mkdir()
        writer = None
        labels_writer = None
        with pq.ParquetFile(reconstruction / "daily.parquet") as source:
            for i, stamp in enumerate(DATES):
                if i:
                    frame = (
                        history.predict(stamp.date())
                        .loc[:, list(FEATURES)]
                        .astype(np.float32)
                    )
                    frame = frame.reset_index().assign(
                        target_date=stamp,
                        forecast_origin_date=stamp - pd.Timedelta(days=1),
                        history_cutoff=stamp - pd.Timedelta(days=1),
                    )
                    table = pa.Table.from_pandas(frame, preserve_index=False)
                    if writer is None:
                        writer = stack.enter_context(
                            pq.ParquetWriter(
                                stage / "predictors.parquet",
                                table.schema,
                                compression="zstd",
                            )
                        )
                    writer.write_table(table)
                    counts += len(frame)
                observed = source.read_row_group(i).to_pandas()
                if (
                    not observed.local_date.eq(stamp).all()
                    or observed.duplicated(KEY).any()
                ):
                    raise ValueError("Invalid reconstructed daily keys")
                if i:
                    if not observed[KEY].equals(frame[KEY]):
                        raise ValueError("Misaligned reconstructed labels")
                    labels = observed[[*KEY, SALE, DEMAND, STOCK]].assign(
                        target_date=stamp
                    )
                    table = pa.Table.from_pandas(labels, preserve_index=False)
                    if labels_writer is None:
                        labels_writer = stack.enter_context(
                            pq.ParquetWriter(
                                stage / "labels.parquet",
                                table.schema,
                                compression="zstd",
                            )
                        )
                    labels_writer.write_table(table)
                state = (
                    observed[[*KEY, CATEGORY, *CONTEXT, STOCK, DEMAND]]
                    .rename(columns={DEMAND: SALE})
                    .set_index(KEY)
                )
                history.observe(stamp.date(), state)
                snapshot = capture_snapshot()
                check_memory_budget(snapshot, min_available_bytes=0)
                peak = max(peak, snapshot.tree_rss_bytes)
                print(f"Reconstructed feature replay {stamp.date()}", flush=True)
        target = pd.Timestamp("2024-05-30")
        inference = (
            history.predict(target.date())
            .loc[:, list(FEATURES)]
            .astype(np.float32)
            .reset_index()
            .assign(
                target_date=target,
                forecast_origin_date=target - pd.Timedelta(days=1),
                history_cutoff=target - pd.Timedelta(days=1),
            )
        )
        inference.to_parquet(stage / "inference_features.parquet", index=False)
        stack.close()
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    reconstruction_sha256=sha256(reconstruction / "manifest.json"),
                    method=manifest["method"],
                    lineage=manifest["lineage"],
                    predictors=list(FEATURES),
                    feature_registry_sha256=hashlib.sha256(
                        json.dumps(registry(), sort_keys=True).encode()
                    ).hexdigest(),
                    rows=counts,
                    inference_rows=len(inference),
                    cutoff="2024-05-29",
                    peak_tree_rss=peak,
                    physical={f.name: sha256(f) for f in stage.iterdir()},
                ),
                indent=2,
            )
        )
        stage.rename(final)
    return final


def prepare_arrays(folder, source, features, target, days, indices):
    rows = len(indices) * days
    x = np.lib.format.open_memmap(
        folder / "x.npy", mode="w+", dtype=np.float32, shape=(rows, len(features))
    )
    y = np.lib.format.open_memmap(
        folder / "y.npy", mode="w+", dtype=np.float32, shape=(rows,)
    )
    try:
        with (
            pq.ParquetFile(source / "predictors.parquet") as f,
            pq.ParquetFile(source / "labels.parquet") as labels,
        ):
            for i in range(days):
                a = f.read_row_group(i, columns=[*KEY_DATE, *features]).to_pandas()
                b = labels.read_row_group(i, columns=[*KEY_DATE, target]).to_pandas()
                if (
                    not a[KEY_DATE].equals(b[KEY_DATE])
                    or not a.target_date.eq(DATES[i + 1]).all()
                ):
                    raise ValueError("Fold input key or date mismatch")
                sl = slice(i * len(indices), (i + 1) * len(indices))
                x[sl] = a.loc[:, list(features)].to_numpy(dtype=np.float32)[indices]
                y[sl] = b[target].to_numpy(dtype=np.float32)[indices]
        x.flush()
        y.flush()
    finally:
        x._mmap.close()
        y._mmap.close()
    return {n: sha256(folder / f"{n}.npy") for n in ("x", "y")}


def fit_unit(root, source, output, experiment, fold, days, indices, members, scope):
    features = FEATURES if experiment == "C" else GROUP_A
    target = SALE if experiment == "A" else DEMAND
    source_sha = sha256(source / "manifest.json")
    unit = output / f"fold-{fold}-{experiment}"
    identity = dict(
        source_sha256=source_sha,
        experiment=experiment,
        fold=fold,
        days=days,
        scope=scope,
        alpha=10.0,
        features=list(features),
        membership_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
        implementation_sha256=sha256(Path(__file__)),
    )
    if unit.exists():
        m = verify_artifact(unit)
        if m["identity"] != identity:
            raise ValueError("Incompatible demand model checkpoint")
        return unit
    rows = len(indices) * days
    snapshot = capture_snapshot()
    check_memory_budget(snapshot, min_available_bytes=2500000000)
    estimate = (
        estimate_bounded_pipeline_memory(rows, len(features), input_is_memmap=True)[
            "total_additional_bytes"
        ]
        + 500_000_000
        + snapshot.tree_rss_bytes
        + rows * 12
    )
    if estimate > 2250000000:
        raise RuntimeError(f"Demand Ridge projection exceeds soft limit: {estimate}")
    if shutil.disk_usage(output).free < 3_000_000_000 + rows * (len(features) + 1) * 4:
        raise RuntimeError("Insufficient fit scratch disk")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        inputs = prepare_arrays(folder, source, features, target, days, indices)
        snapshot = capture_snapshot()
        check_memory_budget(snapshot, min_available_bytes=2500000000)
        estimate = (
            estimate_bounded_pipeline_memory(rows, len(features), input_is_memmap=True)[
                "total_additional_bytes"
            ]
            + 500_000_000
            + snapshot.tree_rss_bytes
            + rows * 12
        )
        if estimate > 2250000000:
            raise RuntimeError(
                f"Demand Ridge projection exceeds soft limit: {estimate}"
            )
        request = dict(model="ridge", parameters={"alpha": 10.0}, inputs=inputs)
        (folder / "request.json").write_text(json.dumps(request))
        result = run_supervised_subprocess(
            [
                sys.executable,
                "-B",
                "-m",
                "freshmind.forecasting.fit_worker",
                str(folder),
            ],
            timeout_seconds=3600,
            max_process_bytes=2250000000,
            parent_tree=True,
        )
        if (
            result["returncode"]
            or result["killed_reason"]
            or not result["accounting_complete"]
        ):
            raise RuntimeError(f"Demand Ridge worker failed: {result}")
        receipt = json.loads((folder / "receipt.json").read_text())
        if receipt["request"] != request or receipt["sha256"] != sha256(
            folder / "model.joblib"
        ):
            raise ValueError("Worker model checksum mismatch")
        estimator = joblib.load(folder / "model.joblib")
        stage = folder / "result"
        stage.mkdir()
        metadata = dict(
            scope=scope,
            model="ridge",
            experiment=experiment,
            fold="final" if fold == 0 else f"fold-{fold}",
            feature_names=list(features),
            feature_schema_version="1.0",
            dataset_revision=REVISION,
            training_cutoff=str(DATES[days].date()),
            training_rows=rows,
            training_policy="full_population"
            if scope == "development"
            else "frozen_sample",
            alpha=10.0,
            source_sha256=source_sha,
            target=target,
        )
        save_bundle(estimator, stage / "model.joblib", metadata)
        bundle = load_bundle(stage / "model.joblib", features, expected_scope=scope)
        frames = []
        with pq.ParquetFile(
            source
            / ("inference_features.parquet" if fold == 0 else "predictors.parquet")
        ) as file:
            for i in [0] if fold == 0 else range(days, days + 7):
                frame = (
                    file.read_row_group(i, columns=[*KEY_DATE, *features])
                    .to_pandas()
                    .iloc[indices]
                    .reset_index(drop=True)
                )
                if not frame[KEY].equals(members):
                    raise ValueError("Forecast membership mismatch")
                predicted, clipped = predict_batch(bundle, frame.loc[:, list(features)])
                np.testing.assert_allclose(
                    predicted,
                    np.maximum(
                        estimator.predict(
                            frame.loc[:, list(features)].to_numpy(dtype=np.float32)
                        ),
                        0,
                    ),
                    rtol=1e-10,
                    atol=1e-10,
                )
                frames.append(
                    frame[KEY_DATE].assign(
                        experiment=experiment,
                        fold=fold,
                        prediction=predicted,
                        clipped=clipped,
                        history_cutoff=frame.target_date - pd.Timedelta(days=1),
                        forecast_origin_date=frame.target_date - pd.Timedelta(days=1),
                        training_cutoff=pd.Timestamp(DATES[days]),
                    )
                )
        pd.concat(frames, ignore_index=True).to_parquet(
            stage / "predictions.parquet", index=False
        )
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    identity=identity,
                    training_rows=rows,
                    projected_bytes=estimate,
                    peak_tree_rss=result["peak_tree_rss_bytes_sampled"],
                    seconds=result["duration_seconds"],
                    physical={f.name: sha256(f) for f in stage.iterdir()},
                ),
                indent=2,
            )
        )
        stage.rename(unit)
    print(f"Completed {scope} {experiment} fold {fold}: {rows} fitted rows", flush=True)
    return unit


def train(root, scope, reconstruction):
    source = feature_replay(root, reconstruction)
    m = verify_artifact(reconstruction)
    verify_artifact(source)
    baseline = (
        root / "data/processed/baselines-v1" / m["lineage"]["phase7_baseline_run"]
    )
    members = pd.read_parquet(baseline / "membership.parquet", columns=KEY)
    indices = (
        sample_indices(root, members) if scope == "sample" else np.arange(len(members))
    )
    members = members.iloc[indices].reset_index(drop=True)
    output = source.parent / f"forecast-{scope}-{source.name}"
    output.mkdir(exist_ok=True)
    observed = root / "data/processed/ml-v1/development-causal-replay-v1"
    verify_artifact(observed)
    for fold, days in FOLDS:
        for experiment in ("A", "B", "C"):
            if experiment == "A" and scope == "development":
                continue
            fit_unit(
                root,
                observed if experiment == "A" else source,
                output,
                experiment,
                fold,
                days,
                indices,
                members,
                scope,
            )
    return output
