"""Independently reconcile a published run in chronological row groups."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.evaluation.benchmark import components, metrics


def reconcile(root, folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, digest in manifest["physical"].items():
        if sha256(folder / name) != digest:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    baseline = (
        root
        / "data/processed/baselines-v1"
        / manifest["lineage"]["phase7_baseline_run"]
    )
    bm = json.loads((baseline / "manifest.json").read_text())
    if (
        sha256(baseline / "manifest.json")
        != manifest["lineage"]["phase7_baseline_manifest_sha256"]
    ):
        raise ValueError("Baseline manifest mismatch")
    for name in ("targets.parquet", "membership.parquet", "scoring.parquet"):
        if sha256(baseline / name) != bm["physical"][name]:
            raise ValueError("Baseline key artifact mismatch")
    keys = ["store_id", "product_id", "target_date"]
    members = pd.read_parquet(baseline / "membership.parquet")
    assert not members.duplicated().any()
    phase6 = (
        root
        / "data/processed/features-v1"
        / manifest["lineage"]["phase6_feature_artifact"]
    )
    pm = json.loads((phase6 / "manifest.json").read_text())
    assert (
        pm["cutoff"] == "2024-05-08"
        and sha256(phase6 / "labels.parquet") == pm["sha256"]["labels.parquet"]
    )
    total = np.zeros(len(members))
    count = np.zeros(len(members))
    with pq.ParquetFile(phase6 / "labels.parquet") as f:
        for i in range(f.num_row_groups):
            day = f.read_row_group(
                i, columns=keys + ["observed_sales_window"]
            ).to_pandas()
            assert day[keys[:2]].equals(members[keys[:2]])
            total += day.observed_sales_window.to_numpy()
            count += 1
    lo, hi = bm["lineage"]["volume_thresholds"]
    volume = np.select(
        [total / count <= lo, total / count <= hi], ["low", "middle"], default="high"
    )
    accum = {}
    independent = {}
    seen = set()
    rows = 0
    recovered = manifest["status"] == "validation_complete"
    label_path = (
        baseline / "scoring.parquet" if recovered else folder / "labels.parquet"
    )
    stock_path = label_path if recovered else folder / "scoring_metadata.parquet"
    offset = 0 if recovered else 41
    with (
        pq.ParquetFile(folder / "predictions.parquet") as pred,
        pq.ParquetFile(label_path) as lab,
        pq.ParquetFile(stock_path) as stock,
        pq.ParquetFile(baseline / "targets.parquet") as targets,
    ):
        assert targets.num_row_groups == 21
        for i in range(pred.num_row_groups):
            p = pred.read_row_group(i).to_pandas()
            date = p.target_date.iloc[0]
            day = (date - pd.Timestamp("2024-05-09")).days
            assert 0 <= day < 21 and p.target_date.eq(date).all()
            model = p.model.iloc[0]
            group = p.feature_set.iloc[0]
            identity = (model, group, day)
            assert (
                identity not in seen
                and p.model.eq(model).all()
                and p.feature_set.eq(group).all()
            )
            seen.add(identity)
            expected = targets.read_row_group(day, columns=keys).to_pandas()
            actual = lab.read_row_group(day + offset).to_pandas()
            flags = stock.read_row_group(day + offset).to_pandas()
            for frame in (p, expected, actual, flags):
                frame["target_date"] = frame["target_date"].astype("datetime64[ns]")
            assert (
                p[keys].equals(expected)
                and actual[keys].equals(expected)
                and flags[keys].equals(expected)
            )
            assert not np.isinf(p.prediction).any() and not (p.prediction < 0).any()
            y = actual.observed_sales_window.to_numpy()
            forecast = p.prediction.to_numpy()
            valid = np.isfinite(forecast) & np.isfinite(y)
            error = forecast[valid] - y[valid]
            nonzero = y[valid] != 0
            sums = np.array(
                [
                    len(error),
                    np.abs(error).sum(),
                    np.square(error).sum(),
                    np.abs(y[valid]).sum(),
                    error.sum(),
                    np.abs(error[nonzero] / y[valid][nonzero]).sum(),
                    nonzero.sum(),
                ]
            )
            independent[(group, model)] = independent.get((group, model), 0) + sums
            s = flags.stockout_hours_window.to_numpy()
            strata = {
                "all": np.ones(len(y), bool),
                "stockout_0": s == 0,
                "stockout_1_15": (s >= 1) & (s <= 15),
                "stockout_16": s == 16,
                "zero": y == 0,
                "nonzero": y != 0,
                "weekend": np.full(len(y), date.weekday() >= 5),
                "weekday": np.full(len(y), date.weekday() < 5),
                **{f"volume_{v}": volume == v for v in ("low", "middle", "high")},
            }
            for cohort, mask in strata.items():
                for fold in (0, day // 7 + 1):
                    key = (group, model, fold, cohort)
                    v = components(y[mask], p.prediction.to_numpy()[mask]).sum()
                    v["clipped"] = p.clipped.to_numpy()[mask].sum()
                    accum[key] = accum.get(key, 0) + v
            rows += len(p)
    assert rows == manifest["output_rows"]["predictions"]
    report = []
    for key, val in accum.items():
        row = metrics(val.to_frame().T).iloc[0].to_dict()
        row.update(zip(["feature_set", "model", "fold", "cohort"], key, strict=True))
        report.append(row)
    result = pd.DataFrame(report)
    for (group, model), (n, ae, se, volume_sum, bias, ape, nz) in independent.items():
        row = result.loc[
            (result.feature_set == group)
            & (result.model == model)
            & (result.fold == 0)
            & (result.cohort == "all")
        ].iloc[0]
        np.testing.assert_allclose(
            [row.mae, row.rmse, row.wape, row.bias, row.mape],
            [ae / n, np.sqrt(se / n), 100 * ae / volume_sum, bias / n, 100 * ape / nz],
            rtol=1e-10,
            atol=1e-10,
        )
    published = pd.read_csv(folder / "metrics.csv")
    merged = published.merge(
        result,
        on=["feature_set", "model", "fold", "cohort"],
        suffixes=("_published", "_independent"),
        validate="one_to_one",
    )
    assert len(merged) == len(published)
    for metric in ("wape", "mae", "rmse", "mape", "bias", "coverage_pct", "clipped"):
        np.testing.assert_allclose(
            merged[f"{metric}_published"],
            merged[f"{metric}_independent"],
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )
    inference_count = 0
    if not recovered:
        inference = pd.read_parquet(folder / "inference_predictions.parquet")
        assert (
            inference.target_date.eq(pd.Timestamp("2024-05-30")).all()
            and not inference.duplicated(keys + ["model", "feature_set"]).any()
        )
        assert (
            np.isfinite(inference.prediction).all() and inference.prediction.ge(0).all()
        )
        inference_count = len(inference)
    print(
        f"Verified {rows:,} prediction rows, {len(seen)} model-date units, {len(merged)} published cohort rows and {inference_count:,} unlabeled inference rows."
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    reconcile(Path(__file__).resolve().parents[1], a.artifact).to_csv(
        a.output, index=False
    )
