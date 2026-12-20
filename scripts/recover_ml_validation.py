"""Recover the completed development validation from verified checkpoints."""

import json
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.forecasting import ml_pipeline as p
from freshmind.forecasting.inference import save_bundle


def recover(root):
    parent = root / "data/processed/ml-v1"
    fits = {}
    for receipt in (parent / ".checkpoints").glob("*/receipt.json"):
        record = json.loads(receipt.read_text())
        request = record["request"]
        identity = request.get("identity") or {}
        if identity.get("scope") != "development" or not identity.get("fold"):
            continue
        key = (identity["fold"], identity["feature_set"], request["model"])
        path = receipt.parent / "model.joblib"
        if sha256(path) != record["sha256"] or key in fits:
            raise ValueError("Invalid or ambiguous development fit checkpoint")
        fits[key] = (request, path)
    if len(fits) != 24:
        raise ValueError("Expected all 24 validation fits")
    lineage = next(iter(fits.values()))[0]["identity"]["lineage"]
    baseline = root / "data/processed/baselines-v1" / lineage["phase7_baseline_run"]
    bm = json.loads((baseline / "manifest.json").read_text())
    if sha256(baseline / "manifest.json") != lineage["phase7_baseline_manifest_sha256"]:
        raise ValueError("Baseline lineage mismatch")
    for name in ("targets.parquet", "scoring.parquet", "membership.parquet"):
        if sha256(baseline / name) != bm["physical"][name]:
            raise ValueError("Corrupt baseline artifact")
    index = {}
    for receipt in (parent / ".prediction-checkpoints").glob("*/manifest.json"):
        record = json.loads(receipt.read_text())
        identity = record["request"]["identity"].get("identity", {})
        if not identity.get("run", "").startswith("development"):
            continue
        path = receipt.parent / "arrays.npz"
        if sha256(path) != record["sha256"]:
            raise ValueError("Corrupt prediction checkpoint")
        key = (identity["target"], identity["feature_set"], identity["model"])
        index.setdefault(key, []).append(path)
    if len(index) != 168:
        raise ValueError("Expected 168 validation prediction units")
    config, _ = p.load_configuration(root)
    final = parent / "development-recovered-validation-v1"
    if final.exists():
        raise FileExistsError(final)
    counts = {}
    acc = {}
    records = []
    hashes = {}
    writers = {}
    with tempfile.TemporaryDirectory(dir=parent) as temp, ExitStack() as stack:
        stage = Path(temp) / "result"
        stage.mkdir()
        (stage / "models").mkdir()
        for (fold, group, model), (request, path) in sorted(fits.items()):
            identity = request["identity"]
            estimator = joblib.load(path)
            resource = estimator.worker_resources_
            if model in ("linear_regression", "ridge"):
                n = estimator.training_rows_
            else:
                n, remainder = divmod(
                    resource["projected_bytes"] - resource["parent_rss"] - 500_000_000,
                    6 * (len(identity["features"]) + 1) * 4,
                )
                assert not remainder
            eligible = (41 + 7 * (fold - 1)) * 50000
            artifact = stage / "models" / f"fold-{fold}-{group}-{model}.joblib"
            metadata = dict(
                scope="development",
                fold=f"fold-{fold}",
                feature_set=group,
                model=model,
                feature_names=identity["features"],
                feature_schema_version="1.0",
                dataset_revision=p.REVISION,
                training_cutoff=identity["cutoff"],
                training_start="2024-03-29",
                eligible_training_rows=eligible,
                fitted_training_rows=n,
                training_policy="full_population"
                if n == eligible
                else "deterministic_complete_day_subsample",
                hyperparameters=request["parameters"],
                lineage=identity["lineage"],
            )
            save_bundle(estimator, artifact, metadata)
            del estimator
            records.append(
                dict(
                    **metadata,
                    artifact=artifact.relative_to(stage).as_posix(),
                    fit_seconds=resource["duration_seconds"],
                    artifact_bytes=artifact.stat().st_size,
                    worker_resources=resource,
                )
            )
        with (
            pq.ParquetFile(baseline / "targets.parquet") as targets,
            pq.ParquetFile(baseline / "scoring.parquet") as scoring,
        ):
            for day in range(21):
                expected = targets.read_row_group(day).to_pandas()
                observed = scoring.read_row_group(day).to_pandas()
                keys = [*p.KEY, "target_date"]
                assert (
                    expected[keys].equals(observed[keys])
                    and len(expected) == 50000
                    and not expected.duplicated(keys).any()
                )
                date = expected.target_date.iloc[0]
                actual = observed[p.SALE].to_numpy()
                flags = observed[p.STOCK].to_numpy()
                fold = day // 7 + 1
                for group in ("A", "B"):
                    for model in p.MODEL_NAMES:
                        paths = index[(date.date().isoformat(), group, model)]
                        with np.load(paths[0], allow_pickle=False) as arrays:
                            prediction = arrays["prediction"]
                            clipped = arrays["clipped"]
                        for other in paths[1:]:
                            with np.load(other, allow_pickle=False) as arrays:
                                np.testing.assert_array_equal(
                                    prediction, arrays["prediction"]
                                )
                                np.testing.assert_array_equal(
                                    clipped, arrays["clipped"]
                                )
                        assert (
                            prediction.shape == (50000,)
                            and np.isfinite(prediction).all()
                            and (prediction >= 0).all()
                        )
                        output = expected.assign(
                            feature_set=group,
                            model=model,
                            prediction=prediction,
                            clipped=clipped,
                        )
                        p._emit(
                            "predictions", output, stage, writers, hashes, counts, stack
                        )
                        for cohort, mask in dict(
                            all=np.ones(len(actual), bool),
                            stockout_0=flags == 0,
                            stockout_1_15=(flags >= 1) & (flags <= 15),
                            stockout_16=flags == 16,
                            zero=actual == 0,
                            nonzero=actual != 0,
                            weekday=np.full(len(actual), date.weekday() < 5),
                            weekend=np.full(len(actual), date.weekday() >= 5),
                        ).items():
                            for number in (0, fold):
                                p._add_score(
                                    acc,
                                    group,
                                    model,
                                    number,
                                    cohort,
                                    mask,
                                    actual,
                                    prediction,
                                    clipped,
                                )
        stack.close()
        metrics = p._metrics_frame(acc, "development")
        leaderboard = p._leaderboard("development", baseline, metrics, records)
        metrics.to_csv(stage / "metrics.csv", index=False)
        leaderboard.to_csv(stage / "leaderboard.csv", index=False)
        shutil.copyfile(root / "configs/ml_models.toml", stage / "frozen.toml")
        (stage / "fit_records.json").write_text(json.dumps(records, indent=2))
        physical = {
            file.relative_to(stage).as_posix(): sha256(file)
            for file in stage.rglob("*")
            if file.is_file()
        }
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    status="validation_complete",
                    scope="development",
                    lineage=lineage,
                    folds=config["folds"],
                    output_rows=counts,
                    champions=p._select_champions(leaderboard),
                    physical=physical,
                    logical={k: v.hexdigest() for k, v in hashes.items()},
                    full_population_training=False,
                ),
                indent=2,
            )
        )
        stage.rename(final)
    return final


if __name__ == "__main__":
    print(recover(Path(__file__).resolve().parents[1]))
