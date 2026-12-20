"""Score full-population model units independently on frozen validation keys."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.forecasting import ml_pipeline as p


def compare(root, units, source, destination):
    manifest = json.loads((source / "manifest.json").read_text())
    source_hash = sha256(source / "manifest.json")
    baseline = (
        root
        / "data/processed/baselines-v1"
        / manifest["lineage"]["phase7_baseline_run"]
    )
    baseline_manifest = json.loads((baseline / "manifest.json").read_text())
    if (
        sha256(baseline / "manifest.json")
        != manifest["lineage"]["phase7_baseline_manifest_sha256"]
    ):
        raise ValueError("Baseline manifest mismatch")
    for name in ("scoring.parquet", "targets.parquet"):
        if sha256(baseline / name) != baseline_manifest["physical"][name]:
            raise ValueError("Baseline artifact mismatch")
    records = []
    accum = {}
    inference = []
    with pq.ParquetFile(baseline / "scoring.parquet") as scoring:
        for path in sorted(units.glob("fold-*/manifest.json")):
            receipt = json.loads(path.read_text())
            unit = path.parent
            if receipt["source_manifest_sha256"] != source_hash or any(
                sha256(unit / name) != digest
                for name, digest in receipt["physical"].items()
            ):
                raise ValueError("Unit provenance mismatch")
            fold = receipt["fold"]
            model = receipt["model"]
            group = receipt["feature_set"]
            frame = pd.read_parquet(unit / "predictions.parquet")
            keys = [*p.KEY, "target_date"]
            assert (
                not frame.duplicated(keys).any()
                and np.isfinite(frame.prediction).all()
                and frame.prediction.ge(0).all()
            )
            if fold == 0:
                assert (
                    len(frame) == 50000
                    and frame.target_date.eq(pd.Timestamp("2024-05-30")).all()
                )
                inference.append(frame)
                continue
            for target, day in frame.groupby("target_date", sort=True):
                offset = (target - pd.Timestamp("2024-05-09")).days
                actual = scoring.read_row_group(offset).to_pandas()
                for f in (day, actual):
                    f["target_date"] = f.target_date.astype("datetime64[ns]")
                assert (
                    day[keys].reset_index(drop=True).equals(actual[keys])
                    and len(day) == 50000
                )
                sales = actual[p.SALE].to_numpy()
                stock = actual[p.STOCK].to_numpy()
                for cohort, mask in dict(
                    all=np.ones(len(day), bool),
                    stockout_0=stock == 0,
                    stockout_1_15=(stock >= 1) & (stock <= 15),
                    stockout_16=stock == 16,
                    zero=sales == 0,
                    nonzero=sales != 0,
                    weekday=np.full(len(day), target.weekday() < 5),
                    weekend=np.full(len(day), target.weekday() >= 5),
                ).items():
                    for number in (0, fold):
                        p._add_score(
                            accum,
                            group,
                            model,
                            number,
                            cohort,
                            mask,
                            sales,
                            day.prediction.to_numpy(),
                            day.clipped.to_numpy(),
                        )
            records.append(
                dict(
                    feature_set=group,
                    model=model,
                    fold=fold,
                    training_policy=receipt["training_policy"],
                    training_rows=receipt["training_rows"],
                    fit_seconds=receipt["seconds"],
                    artifact_bytes=(unit / "model.joblib").stat().st_size,
                    peak_tree_rss=receipt["peak_tree_rss"],
                )
            )
    metrics = p._metrics_frame(accum, "development")
    eligible = metrics.query("fold==0 and cohort=='all'").copy()
    eligible["coverage_pct"] = 100 * eligible.matched / 1_050_000
    eligible["training_policy"] = "full_population"
    fallback = pd.read_csv(
        root
        / "data/processed/ml-v1/development-recovered-validation-v1/leaderboard.csv"
    )
    selected = []
    for _, r in fallback.iterrows():
        full = eligible[
            (eligible.model == r.model)
            & (eligible.feature_set == r.feature_set)
            & (eligible.coverage_pct == 100)
        ]
        if len(full):
            row = full.iloc[0].to_dict()
            row["candidate_type"] = "machine_learning"
            row["absolute_bias"] = abs(row["bias"])
            selected.append(row)
        else:
            selected.append(r.to_dict())
    comparison = pd.DataFrame(selected).sort_values(
        ["wape", "mae", "absolute_bias", "candidate_type", "model", "feature_set"]
    )
    champion = p._select_champions(comparison)
    destination.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(destination / "full-population-metrics.csv", index=False)
    comparison.to_csv(destination / "leaderboard.csv", index=False)
    pd.DataFrame(records).to_csv(destination / "fit-records.csv", index=False)
    champion_dir = root / "data/processed/ml-v1/development-champion-inference-v1"
    champion_manifest = json.loads((champion_dir / "manifest.json").read_text())
    if (
        sha256(champion_dir / "inference_predictions.parquet")
        != champion_manifest["physical"]["inference_predictions.parquet"]
    ):
        raise ValueError("Champion inference artifact checksum mismatch")
    rf = pd.read_parquet(champion_dir / "inference_predictions.parquet").assign(fold=0)
    inference.append(rf)
    inference_frame = pd.concat(inference, ignore_index=True)
    assert not inference_frame.duplicated(
        [*p.KEY, "target_date", "model", "feature_set"]
    ).any()
    inference_frame.to_parquet(
        destination / "inference_predictions.parquet", index=False
    )
    physical = {file.name: sha256(file) for file in destination.iterdir()}
    (destination / "manifest.json").write_text(
        json.dumps(
            dict(
                source_manifest_sha256=source_hash,
                champions=champion,
                full_population_combinations=int((eligible.coverage_pct == 100).sum()),
                physical=physical,
            ),
            indent=2,
        )
    )
    print(
        comparison[
            [
                "model",
                "feature_set",
                "training_policy",
                "coverage_pct",
                "wape",
                "mae",
                "rmse",
                "mape",
                "bias",
            ]
        ].to_string(index=False)
    )
    print(champion)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("units", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    compare(
        Path(__file__).resolve().parents[1], args.units, args.source, args.destination
    )
