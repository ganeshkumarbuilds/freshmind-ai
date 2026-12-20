"""Fit the selected development champions on deterministic completed-day samples."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.forecasting import ml_pipeline as p
from freshmind.forecasting.checkpoints import array_digest
from freshmind.forecasting.fit_worker import isolated_fit
from freshmind.forecasting.inference import load_bundle, predict_batch, save_bundle
from freshmind.forecasting.ml_models import feature_sets
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget


def finalize(root, partitions):
    parent = root / "data/processed/ml-v1"
    recovered = parent / "development-recovered-validation-v1"
    manifest = json.loads((recovered / "manifest.json").read_text())
    for name, digest in manifest["physical"].items():
        if sha256(recovered / name) != digest:
            raise ValueError("Recovered validation artifact checksum mismatch")
    prepared = parent / "development-champion-inputs-v1"
    if prepared.exists():
        return fit_prepared(root, recovered, prepared)
    config, _ = p.load_configuration(root)
    names = feature_sets(config)
    lineage = manifest["lineage"]
    baseline = root / "data/processed/baselines-v1" / lineage["phase7_baseline_run"]
    if sha256(baseline / "manifest.json") != lineage["phase7_baseline_manifest_sha256"]:
        raise ValueError("Baseline provenance mismatch")
    bm = json.loads((baseline / "manifest.json").read_text())
    for name in ("membership.parquet", "scoring.parquet"):
        if sha256(baseline / name) != bm["physical"][name]:
            raise ValueError("Baseline artifact checksum mismatch")
    members = pd.MultiIndex.from_frame(pd.read_parquet(baseline / "membership.parquet"))
    verified = p.verify_inputs(root, "development", membership_cutoff="2024-05-29")
    source, dates, receipt, _ = p.read_source(root, "development")
    if receipt["output_sha256"]["daily"] != lineage["source_daily_sha256"]:
        raise ValueError("Initial daily provenance mismatch")
    history = p._read_initial_history(source, dates, members)
    archive = root / "data/processed/features-v1" / lineage["phase6_feature_artifact"]
    if sha256(archive / "manifest.json") != lineage["phase6_feature_manifest_sha256"]:
        raise ValueError("Phase 6 provenance mismatch")
    pm = json.loads((archive / "manifest.json").read_text())
    for name in ("historical.parquet", "labels.parquet"):
        if sha256(archive / name) != pm["sha256"][name]:
            raise ValueError("Phase 6 artifact checksum mismatch")
    expected = {}
    for file in (parent / ".prediction-checkpoints").glob("*/manifest.json"):
        record = json.loads(file.read_text())
        identity = record["request"]["identity"].get("identity", {})
        if identity.get("run", "").startswith("development"):
            expected.setdefault(
                (identity["target"], identity["feature_set"]), set()
            ).add(record["request"]["inputs"]["predictors"])
    offsets = set(map(int, np.linspace(0, 61, 5, dtype=int)))
    all_names = tuple(p.ALL_FEATURES)
    training = []
    labels = []
    with (
        pq.ParquetFile(archive / "historical.parquet") as f,
        pq.ParquetFile(archive / "labels.parquet") as lab,
    ):
        for offset in sorted(offsets & set(range(41))):
            frame = f.read_row_group(offset).to_pandas()
            actual = lab.read_row_group(offset + 1).to_pandas()
            assert frame[[*p.KEY, "target_date"]].equals(
                actual[[*p.KEY, "target_date"]]
            )
            training.append(frame.loc[:, list(all_names)].to_numpy(dtype=np.float32))
            labels.append(actual[p.SALE].to_numpy(dtype=np.float32))
    partition_hashes = {}
    with pq.ParquetFile(baseline / "scoring.parquet") as scoring:
        for offset, stamp in enumerate(pd.date_range("2024-05-09", "2024-05-29")):
            target = stamp.date()
            if offset + 41 in offsets or offset == 20:
                _, frame, _ = p._feature_day(history, target, members, all_names)
                for group, columns in names.items():
                    value = array_digest(
                        frame.loc[:, list(columns)].to_numpy(dtype=np.float32)
                    )
                    if expected[(target.isoformat(), group)] != {value}:
                        raise ValueError("Training feature checkpoint mismatch")
                if offset + 41 in offsets:
                    training.append(
                        frame.loc[:, list(all_names)].to_numpy(dtype=np.float32)
                    )
            path = partitions / target.isoformat() / "train.parquet"
            partition_hashes[target.isoformat()] = sha256(path)
            actual = p._read_target_day(path, target, members, history.catalog, 8192)
            reference = scoring.read_row_group(offset).to_pandas()
            np.testing.assert_array_equal(actual[p.SALE], reference[p.SALE])
            np.testing.assert_array_equal(actual[p.STOCK], reference[p.STOCK])
            if offset == 20:
                authoritative = p._read_target_day(
                    verified["input"]["path"], target, members, history.catalog, 8192
                )
                pd.testing.assert_frame_equal(actual, authoritative)
            if offset + 41 in offsets:
                labels.append(actual[p.SALE].to_numpy(dtype=np.float32))
            history.observe(target, actual)
            print(f"Verified completed day {target}", flush=True)
    inference, features, _ = p._feature_day(
        history, p.INFERENCE_TARGET, members, all_names
    )
    del history, actual
    import gc

    gc.collect()
    x = np.concatenate(training)
    y = np.concatenate(labels)
    del training, labels
    assert x.shape == (250000, 57) and len(y) == 250000
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        stage = Path(temp) / "prepared"
        stage.mkdir()
        np.save(stage / "x.npy", x, allow_pickle=False)
        np.save(stage / "y.npy", y, allow_pickle=False)
        inference.to_parquet(stage / "inference_features.parquet", index=False)
        physical = {file.name: sha256(file) for file in stage.iterdir()}
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    validation_manifest_sha256=sha256(recovered / "manifest.json"),
                    offsets=sorted(offsets),
                    partition_sha256=partition_hashes,
                    physical=physical,
                ),
                indent=2,
            )
        )
        stage.rename(prepared)
    del x, y, features, inference
    gc.collect()
    return fit_prepared(root, recovered, prepared)


def fit_prepared(root, recovered, prepared):
    parent = recovered.parent
    manifest = json.loads((recovered / "manifest.json").read_text())
    lineage = manifest["lineage"]
    checkpoint = json.loads((prepared / "manifest.json").read_text())
    if checkpoint["validation_manifest_sha256"] != sha256(
        recovered / "manifest.json"
    ) or any(
        sha256(prepared / name) != digest
        for name, digest in checkpoint["physical"].items()
    ):
        raise ValueError("Prepared champion inputs checksum or lineage mismatch")
    config, _ = p.load_configuration(root)
    names = feature_sets(config)
    all_names = tuple(p.ALL_FEATURES)
    x = np.load(prepared / "x.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(prepared / "y.npy", mmap_mode="r", allow_pickle=False)
    inference = pd.read_parquet(prepared / "inference_features.parquet")
    members = pd.MultiIndex.from_frame(inference[p.KEY])
    features = inference.loc[:, list(all_names)]
    offsets = checkpoint["offsets"]
    partition_hashes = checkpoint["partition_sha256"]
    if (
        x.shape != (250000, 57)
        or y.shape != (250000,)
        or len(members) != 50000
        or not members.is_unique
        or not inference.target_date.eq(pd.Timestamp("2024-05-30")).all()
    ):
        raise ValueError("Prepared champion input shape or date mismatch")
    fit_records = json.loads((recovered / "fit_records.json").read_text())
    final = parent / "development-champion-inference-v1"
    if final.exists():
        raise FileExistsError(final)
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        inference.to_parquet(stage / "inference_features.parquet", index=False)
        predictions = []
        resources = []
        for group in ("A", "B"):
            record = next(
                r
                for r in fit_records
                if r["fold"] == "fold-3"
                and r["feature_set"] == group
                and r["model"] == "random_forest"
            )
            selected = list(names[group])
            check_memory_budget(capture_snapshot(), min_available_bytes=2_500_000_000)
            estimator = isolated_fit(
                "random_forest",
                record["hyperparameters"],
                x[:, [all_names.index(n) for n in selected]],
                y,
                stage,
                checkpoint=parent / ".final-champion-checkpoints",
                identity={
                    "lineage": lineage,
                    "cutoff": "2024-05-29",
                    "feature_set": group,
                    "offsets": sorted(offsets),
                },
            )
            metadata = dict(
                record,
                fold="final",
                training_cutoff="2024-05-29",
                fitted_training_rows=len(y),
                eligible_training_rows=3_100_000,
                training_policy="deterministic_complete_day_subsample",
                training_offsets=sorted(offsets),
            )
            model = stage / f"random_forest-{group}.joblib"
            save_bundle(estimator, model, metadata)
            resources.append(dict(feature_set=group, **estimator.worker_resources_))
            bundle = load_bundle(model, selected, expected_scope="development")
            prediction, clipped = predict_batch(bundle, features[selected])
            np.testing.assert_allclose(
                prediction,
                np.maximum(
                    estimator.predict(features[selected].to_numpy(dtype=np.float32)), 0
                ),
                rtol=1e-10,
                atol=1e-10,
            )
            predictions.append(
                members.to_frame(index=False).assign(
                    target_date=pd.Timestamp("2024-05-30"),
                    feature_set=group,
                    model="random_forest",
                    prediction=prediction,
                    clipped=clipped,
                )
            )
            del bundle, estimator
        pd.concat(predictions, ignore_index=True).to_parquet(
            stage / "inference_predictions.parquet", index=False
        )
        physical = {file.name: sha256(file) for file in stage.iterdir()}
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    status="champion_inference_complete",
                    scope="development",
                    training_policy="deterministic_complete_day_subsample",
                    training_rows=250000,
                    training_cutoff="2024-05-29",
                    inference_date="2024-05-30",
                    inference_rows=100000,
                    validation_manifest_sha256=sha256(recovered / "manifest.json"),
                    lineage=lineage,
                    offsets=sorted(offsets),
                    partition_sha256=partition_hashes,
                    resources=resources,
                    physical=physical,
                ),
                indent=2,
            )
        )
        stage.rename(final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("partitions", type=Path)
    args = parser.parse_args()
    print(finalize(Path(__file__).resolve().parents[1], args.partitions))
