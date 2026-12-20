"""Refit full-population candidates from verified causal development artifacts.

The parent closes the training matrices before launching the worker. Each unit
is atomic and independently reusable. No raw observations are read here.
"""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.forecasting.fit_worker import projected_fit_bytes
from freshmind.forecasting.inference import load_bundle, predict_batch, save_bundle
from freshmind.forecasting.memory_diagnostics import run_supervised_subprocess
from freshmind.forecasting.memory_efficient_preprocessing import (
    estimate_bounded_pipeline_memory,
)
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget


def projection(model, rows, cols, resident):
    if model in ("linear_regression", "ridge"):
        extra = estimate_bounded_pipeline_memory(rows, cols, input_is_memmap=True)[
            "total_additional_bytes"
        ]
        return resident + 500_000_000 + extra + rows * 4 * 3
    return projected_fit_bytes(model, rows, cols, resident)


def prepare(folder, source, names, cutoff, count, fit_days):
    rows = count * fit_days
    if shutil.disk_usage(folder).free < 3_000_000_000 + rows * (len(names) + 1) * 4:
        raise RuntimeError("Insufficient scratch disk for full-population worker input")
    x = np.lib.format.open_memmap(
        folder / "x.npy", mode="w+", dtype=np.float32, shape=(rows, len(names))
    )
    y = np.lib.format.open_memmap(
        folder / "y.npy", mode="w+", dtype=np.float32, shape=(rows,)
    )
    try:
        with (
            pq.ParquetFile(source / "predictors.parquet") as f,
            pq.ParquetFile(source / "labels.parquet") as label_file,
        ):
            for j, day in enumerate(np.linspace(0, cutoff - 1, fit_days, dtype=int)):
                features = f.read_row_group(
                    day, columns=["store_id", "product_id", "target_date", *names]
                ).to_pandas()
                labels = label_file.read_row_group(day).to_pandas()
                assert (
                    features.iloc[:, :3].equals(labels.iloc[:, :3])
                    and len(labels) == count
                )
                assert features.target_date.max() <= pd.Timestamp("2024-05-29")
                sl = slice(j * count, (j + 1) * count)
                x[sl] = features[names].to_numpy(dtype=np.float32)
                y[sl] = labels.observed_sales_window.to_numpy(dtype=np.float32)
        x.flush()
        y.flush()
    finally:
        x._mmap.close()
        y._mmap.close()
    return {name: sha256(folder / f"{name}.npy") for name in ("x", "y")}


def run(root, source, resume=None):
    m = json.loads((source / "manifest.json").read_text())
    if (
        m["scope"] != "development"
        or m["status"] not in ("complete", "replay_complete")
        or m["output_rows"]["labels"] != 3_100_000
    ):
        raise ValueError("Expected verified complete development replay")
    for name, digest in m["physical"].items():
        if sha256(source / name) != digest:
            raise ValueError(f"Corrupt source artifact {name}")
    source_sha = sha256(source / "manifest.json")
    implementation = hashlib.sha256(
        Path(__file__).read_bytes()
        + b"".join(
            p.read_bytes()
            for p in sorted((root / "src/freshmind/forecasting").glob("*.py"))
        )
    ).hexdigest()
    output = (
        source.parent.parent
        / "ml-full-population"
        / f"{m['run']}-{implementation[:12]}"
    )
    compatible = {implementation}
    if resume is not None:
        prior = "cf5bd6e68f94404f55905e0f505e49cc4103496028bd00c346aed82b8ecbc158"
        expected = (
            source.parent.parent / "ml-full-population" / f"{m['run']}-{prior[:12]}"
        )
        if resume.resolve() != expected.resolve() or not expected.is_dir():
            raise ValueError("Unapproved prior full-population checkpoint directory")
        output = expected
        compatible.add(prior)
    output.mkdir(parents=True, exist_ok=True)
    for fold, days in ((1, 41), (2, 48), (3, 55), (0, 62)):
        for group, names in m["feature_sets"].items():
            with tempfile.TemporaryDirectory(dir=output) as temp:
                folder = Path(temp)
                inputs = None
                prepared_days = None
                models = ("linear_regression", "ridge", "hist_gradient_boosting")
                for model in models:
                    unit = output / f"fold-{fold}-{group}-{model}"
                    if unit.exists():
                        receipt = json.loads((unit / "manifest.json").read_text())
                        if (
                            receipt["source_manifest_sha256"] != source_sha
                            or receipt["implementation_sha256"] not in compatible
                            or any(
                                sha256(unit / n) != v
                                for n, v in receipt["physical"].items()
                            )
                        ):
                            raise ValueError("Invalid existing population unit")
                        continue
                    snapshot = capture_snapshot()
                    check_memory_budget(snapshot, min_available_bytes=2_500_000_000)
                    fit_days = min(days, 5) if model == "random_forest" else days
                    if fold == 0:
                        while (
                            fit_days > 0
                            and projection(
                                model,
                                fit_days * 50000,
                                len(names),
                                snapshot.tree_rss_bytes,
                            )
                            > 2_250_000_000
                        ):
                            fit_days -= 1
                    if fit_days < 1:
                        print(
                            json.dumps(
                                dict(
                                    status="resource_restricted",
                                    fold=fold,
                                    feature_set=group,
                                    model=model,
                                )
                            ),
                            flush=True,
                        )
                        continue
                    expected = projection(
                        model, fit_days * 50000, len(names), snapshot.tree_rss_bytes
                    )
                    if expected > 2_250_000_000:
                        print(
                            json.dumps(
                                dict(
                                    status="resource_restricted",
                                    fold=fold,
                                    feature_set=group,
                                    model=model,
                                    projected_bytes=expected,
                                )
                            ),
                            flush=True,
                        )
                        continue
                    if inputs is None or prepared_days != fit_days:
                        inputs = prepare(folder, source, names, days, 50000, fit_days)
                        prepared_days = fit_days
                    snapshot = capture_snapshot()
                    check_memory_budget(snapshot, min_available_bytes=2_500_000_000)
                    expected = projection(
                        model, fit_days * 50000, len(names), snapshot.tree_rss_bytes
                    )
                    if expected > 2_250_000_000:
                        print(
                            json.dumps(
                                dict(
                                    status="resource_restricted",
                                    fold=fold,
                                    feature_set=group,
                                    model=model,
                                    projected_bytes=expected,
                                )
                            ),
                            flush=True,
                        )
                        continue
                    params = m["selected_parameters"][str(fold or 3)][model]
                    request = dict(model=model, parameters=params, inputs=inputs)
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
                        max_process_bytes=2_250_000_000,
                        parent_tree=True,
                    )
                    if (
                        result["returncode"]
                        or result["killed_reason"]
                        or not result["accounting_complete"]
                    ):
                        print(
                            json.dumps(
                                dict(
                                    status="worker_failed",
                                    fold=fold,
                                    feature_set=group,
                                    model=model,
                                    result=result,
                                )
                            ),
                            flush=True,
                        )
                        continue
                    receipt = json.loads((folder / "receipt.json").read_text())
                    if (
                        receipt["request"] != request
                        or sha256(folder / "model.joblib") != receipt["sha256"]
                    ):
                        raise ValueError("Worker result mismatch")
                    import joblib

                    estimator = joblib.load(folder / "model.joblib")
                    with tempfile.TemporaryDirectory(dir=output) as staging:
                        stage = Path(staging) / "result"
                        stage.mkdir()
                        metadata = next(
                            row
                            for row in json.loads(
                                (source / "model_registry.json").read_text()
                            )
                            if row["model"] == model
                            and row["feature_set"] == group
                            and row["fold"] == f"fold-{fold or 3}"
                        )
                        policy = (
                            "full_population"
                            if fit_days == days
                            else "deterministic_complete_day_subsample"
                        )
                        metadata.update(
                            fold="final" if fold == 0 else f"fold-{fold}",
                            training_cutoff=str(
                                (
                                    pd.Timestamp("2024-03-29")
                                    + pd.Timedelta(days=days - 1)
                                ).date()
                            ),
                            training_policy=policy,
                            fitted_training_rows=fit_days * 50000,
                            eligible_training_rows=days * 50000,
                            worker_resources=dict(
                                projected_bytes=expected,
                                sampled_process_tree_peak=result[
                                    "peak_tree_rss_bytes_sampled"
                                ],
                                duration_seconds=result["duration_seconds"],
                            ),
                        )
                        probe = pd.read_parquet(
                            source / "inference_features.parquet", columns=names
                        ).head(100)
                        raw = np.maximum(
                            estimator.predict(probe.to_numpy(dtype=np.float32)), 0
                        )
                        save_bundle(estimator, stage / "model.joblib", metadata)
                        del estimator
                        bundle = load_bundle(
                            stage / "model.joblib", names, expected_scope="development"
                        )
                        np.testing.assert_allclose(
                            raw, predict_batch(bundle, probe)[0], rtol=1e-10, atol=1e-10
                        )
                        frames = []
                        with pq.ParquetFile(
                            source
                            / (
                                "inference_features.parquet"
                                if fold == 0
                                else "predictors.parquet"
                            )
                        ) as f:
                            for day in [0] if fold == 0 else range(days, days + 7):
                                frame = f.read_row_group(
                                    day,
                                    columns=[
                                        "store_id",
                                        "product_id",
                                        "target_date",
                                        *names,
                                    ],
                                ).to_pandas()
                                predicted, clipped = predict_batch(bundle, frame[names])
                                frames.append(
                                    frame.iloc[:, :3].assign(
                                        prediction=predicted,
                                        clipped=clipped,
                                        feature_set=group,
                                        model=model,
                                        fold=fold,
                                    )
                                )
                        del bundle
                        pd.concat(frames, ignore_index=True).to_parquet(
                            stage / "predictions.parquet", index=False
                        )
                        physical = {file.name: sha256(file) for file in stage.iterdir()}
                        (stage / "manifest.json").write_text(
                            json.dumps(
                                dict(
                                    source_manifest_sha256=source_sha,
                                    implementation_sha256=implementation,
                                    fold=fold,
                                    feature_set=group,
                                    model=model,
                                    training_rows=fit_days * 50000,
                                    eligible_training_rows=days * 50000,
                                    training_policy=policy,
                                    projected_bytes=expected,
                                    peak_tree_rss=result["peak_tree_rss_bytes_sampled"],
                                    seconds=result["duration_seconds"],
                                    physical=physical,
                                ),
                                indent=2,
                            )
                        )
                        stage.rename(unit)
                    print(
                        json.dumps(
                            dict(
                                status="complete",
                                fold=fold,
                                feature_set=group,
                                model=model,
                                training_rows=fit_days * 50000,
                                training_policy=policy,
                                projected_bytes=expected,
                                peak_tree_rss=result["peak_tree_rss_bytes_sampled"],
                                seconds=result["duration_seconds"],
                            )
                        ),
                        flush=True,
                    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    print(run(Path(__file__).resolve().parents[1], args.source, args.resume))
