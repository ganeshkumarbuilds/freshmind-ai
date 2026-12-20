"""Rebuild the completed causal feature replay in one bounded raw-data scan."""

import argparse
import json
import shutil
import tempfile
import tomllib
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.forecasting import ml_pipeline as p
from freshmind.forecasting.checkpoints import array_digest
from freshmind.forecasting.ml_models import feature_sets
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget


def rebuild(root, verified_partitions=None):
    parent = root / "data/processed/ml-v1"
    recovered = parent / "development-recovered-validation-v1"
    rm = json.loads((recovered / "manifest.json").read_text())
    for name, digest in rm["physical"].items():
        if sha256(recovered / name) != digest:
            raise ValueError("Corrupted recovered artifact")
    config, _ = p.load_configuration(root)
    features_by_set = feature_sets(config)
    baseline_cfg = tomllib.loads((root / "configs/baselines.toml").read_text())
    verified = p.verify_inputs(
        root, "development", membership_cutoff=p.LAST_TARGET.isoformat()
    )
    source, dates, receipt, _ = p.read_source(root, "development")
    archive, pm, feature_sha, definitions = p._verify_phase6(
        root, "development", baseline_cfg, receipt["output_sha256"]["daily"]
    )
    baseline, bm, members = p._verify_baseline(
        root, "development", verified, feature_sha
    )
    history = p._read_initial_history(source, dates, members)
    names = tuple(definitions)
    inputs = {}
    for file in (parent / ".prediction-checkpoints").glob("*/manifest.json"):
        rec = json.loads(file.read_text())
        identity = rec["request"]["identity"].get("identity", {})
        if identity.get("run", "").startswith("development"):
            key = (identity["target"], identity["feature_set"])
            inputs.setdefault(key, set()).add(rec["request"]["inputs"]["predictors"])
    final = parent / "development-causal-replay-v1"
    if final.exists():
        raise FileExistsError(final)
    check_memory_budget(capture_snapshot(), min_available_bytes=2_500_000_000)
    with tempfile.TemporaryDirectory(dir=parent) as temp, ExitStack() as stack:
        base = Path(temp)
        stage = base / "result"
        stage.mkdir()
        partition = (
            base / "days" if verified_partitions is None else verified_partitions
        )
        if verified_partitions is None:
            partition.mkdir()
        dates = p.date_range(p.FIRST_TARGET.isoformat(), p.LAST_TARGET.isoformat())
        # Materialize only the authorized date partitions, without passing later
        # outcomes into the chronological History state.
        columns = [
            *p.KEY,
            "dt",
            p.CATEGORY,
            "hours_sale",
            "hours_stock_status",
            *p.CONTEXT,
        ]
        writers = {}
        if verified_partitions is not None:
            prepared = parent / "development-champion-inputs-v1"
            checkpoint = json.loads((prepared / "manifest.json").read_text())
            if checkpoint["validation_manifest_sha256"] != sha256(
                recovered / "manifest.json"
            ):
                raise ValueError("Prepared partition provenance mismatch")
            for iso in dates:
                if (
                    sha256(partition / iso / "train.parquet")
                    != checkpoint["partition_sha256"][iso]
                ):
                    raise ValueError(f"Verified partition checksum mismatch: {iso}")
        else:
            _partition_raw(verified, columns, dates, partition)
        daily_checkpoints = parent / ".causal-day-checkpoints"
        daily_checkpoints.mkdir(exist_ok=True)
        writers = {}
        hashes = {}
        counts = {}
        with (
            pq.ParquetFile(archive / "historical.parquet") as f,
            pq.ParquetFile(archive / "labels.parquet") as label_file,
            pq.ParquetFile(archive / "eligibility.parquet") as s,
        ):
            for i in range(41):
                for name, file, offset, cols in (
                    (
                        "predictors",
                        f,
                        0,
                        [
                            *p.KEY,
                            "target_date",
                            "forecast_origin_date",
                            "history_cutoff",
                            "latest_eligible_observation_date",
                            *names,
                        ],
                    ),
                    ("labels", label_file, 1, [*p.KEY, "target_date", p.SALE]),
                    ("scoring_metadata", s, 1, [*p.KEY, "target_date", p.STOCK]),
                ):
                    frame = file.read_row_group(i + offset, columns=cols).to_pandas()
                    p._emit(name, frame, stage, writers, hashes, counts, stack)
        for iso in dates:
            day = pd.Timestamp(iso).date()
            cached = daily_checkpoints / iso
            identity = dict(
                validation=sha256(recovered / "manifest.json"),
                partition_sha256=sha256(partition / iso / "train.parquet"),
                target=iso,
            )
            if cached.exists():
                record = json.loads((cached / "manifest.json").read_text())
                if (
                    record["identity"] != identity
                    or sha256(cached / "predictors.parquet") != record["sha256"]
                ):
                    raise ValueError("Invalid causal day checkpoint")
                output = pd.read_parquet(cached / "predictors.parquet")
                frame = output.loc[:, list(names)]
            else:
                output, frame, _ = p._feature_day(history, day, members, names)
            for group, cols in features_by_set.items():
                digest = array_digest(
                    frame.loc[:, list(cols)].to_numpy(dtype=np.float32)
                )
                if inputs[(iso, group)] != {digest}:
                    raise ValueError(
                        f"Replay feature checkpoint mismatch: {iso} {group}"
                    )
            if not cached.exists():
                with tempfile.TemporaryDirectory(dir=daily_checkpoints) as temp_day:
                    ready = Path(temp_day) / "ready"
                    ready.mkdir()
                    output.to_parquet(ready / "predictors.parquet", index=False)
                    (ready / "manifest.json").write_text(
                        json.dumps(
                            dict(
                                identity=identity,
                                sha256=sha256(ready / "predictors.parquet"),
                            )
                        )
                    )
                    ready.rename(cached)
            p._emit("predictors", output, stage, writers, hashes, counts, stack)
            actual = p._read_target_day(
                partition / iso / "train.parquet", day, members, history.catalog, 8192
            )
            stamp = pd.Timestamp(day)
            p._emit(
                "labels",
                actual[[p.SALE]]
                .assign(target_date=stamp)
                .reset_index()[[*p.KEY, "target_date", p.SALE]],
                stage,
                writers,
                hashes,
                counts,
                stack,
            )
            p._emit(
                "scoring_metadata",
                actual[[p.STOCK]]
                .assign(target_date=stamp)
                .reset_index()[[*p.KEY, "target_date", p.STOCK]],
                stage,
                writers,
                hashes,
                counts,
                stack,
            )
            history.observe(day, actual)
            del output, frame, actual
            print(f"Verified replay {iso}", flush=True)
        inference, _, _ = p._feature_day(history, p.INFERENCE_TARGET, members, names)
        p._emit("inference_features", inference, stage, writers, hashes, counts, stack)
        stack.close()
        fit = json.loads((recovered / "fit_records.json").read_text())
        (stage / "model_registry.json").write_text(json.dumps(fit))
        selected = {
            str(fold): {
                row["model"]: row["hyperparameters"]
                for row in fit
                if row["fold"] == f"fold-{fold}"
            }
            for fold in (1, 2, 3)
        }
        shutil.copyfile(recovered / "leaderboard.csv", stage / "leaderboard.csv")
        physical = {file.name: sha256(file) for file in stage.iterdir()}
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    status="replay_complete",
                    run=final.name,
                    scope="development",
                    lineage=rm["lineage"],
                    folds=config["folds"],
                    feature_sets=features_by_set,
                    selected_parameters=selected,
                    output_rows=counts,
                    physical=physical,
                    logical={k: v.hexdigest() for k, v in hashes.items()},
                    validation_source_sha256=sha256(recovered / "manifest.json"),
                ),
                indent=2,
            )
        )
        stage.rename(final)
    return final


def _partition_raw(verified, columns, dates, partition):
    writers = {}
    with ExitStack() as partition_stack:
        for batch in ds.dataset(verified["input"]["path"], format="parquet").to_batches(
            columns=columns,
            filter=(ds.field("dt") >= dates[0]) & (ds.field("dt") <= dates[-1]),
            batch_size=8192,
            use_threads=False,
            batch_readahead=0,
            fragment_readahead=1,
        ):
            for value in pc.unique(batch["dt"]).to_pylist():
                if value not in dates:
                    raise ValueError("Out-of-prefix partition")
                selected = batch.filter(pc.equal(batch["dt"], value))
                if value not in writers:
                    folder = partition / value
                    folder.mkdir()
                    writers[value] = partition_stack.enter_context(
                        pq.ParquetWriter(
                            folder / "train.parquet",
                            selected.schema,
                            compression="zstd",
                        )
                    )
                writers[value].write_batch(selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partitions", type=Path)
    args = parser.parse_args()
    print(rebuild(Path(__file__).resolve().parents[1], args.partitions))
