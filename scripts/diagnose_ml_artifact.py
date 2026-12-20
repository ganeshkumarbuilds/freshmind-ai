"""Descriptive diagnostics from a verified local supervised sample artifact."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.evaluation.benchmark import components
from freshmind.forecasting.inference import load_bundle, predict_batch


def diagnostics(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    if (
        manifest["scope"] not in ("sample", "development")
        or manifest["status"] != "complete"
    ):
        raise ValueError("Expected a complete supervised artifact")
    for name, digest in manifest["physical"].items():
        if sha256(folder / name) != digest:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    keys = ["store_id", "product_id", "target_date"]
    members = (
        pd.read_parquet(folder / "inference_features.parquet", columns=keys[:2])
        .sort_values(keys[:2])
        .head(100)
    )
    membership = pd.MultiIndex.from_frame(members)

    def bounded(name):
        parts = []
        with pq.ParquetFile(folder / name) as file:
            for batch in file.iter_batches(batch_size=8192):
                frame = batch.to_pandas()
                parts.append(
                    frame.loc[
                        pd.MultiIndex.from_frame(frame[keys[:2]]).isin(membership)
                    ]
                )
        return pd.concat(parts, ignore_index=True)

    labels = bounded("labels.parquet")
    if labels.target_date.max() > pd.Timestamp("2024-05-29"):
        raise ValueError("Unauthorized label date")
    predictors = bounded("predictors.parquet").merge(
        labels, on=keys, validate="one_to_one"
    )
    predictions = bounded("predictions.parquet").merge(
        labels, on=keys, validate="many_to_one"
    )
    predictions["residual"] = predictions.prediction - predictions.observed_sales_window
    lines = [
        "# Descriptive supervised diagnostics",
        "",
        f"Run `{manifest['run']}`. Diagnostics use the lexicographically first 100 frozen series. Positive residuals indicate overforecasting. Feature importance is descriptive and is not a causal measure. Outer-validation diagnostics do not affect model selection.",
        "",
        "| Feature set | Model | Residual p10 | Median | p90 | Overforecast % | Underforecast % |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (group, model), frame in predictions.groupby(["feature_set", "model"]):
        e = frame.residual
        lines.append(
            f"| {group} | {model} | {e.quantile(0.1):.5f} | {e.median():.5f} | {e.quantile(0.9):.5f} | {100 * (e > 0).mean():.2f} | {100 * (e < 0).mean():.2f} |"
        )
    lines.extend(
        [
            "",
            "## Fold-specific training and held-out diagnostics",
            "",
            "Training WAPE uses the fitted outer-fold model on its eligible training history. Inner-validation WAPE is the recorded selected Group A candidate, shared with Group A+ according to the frozen transfer policy. Permutation importance is the increase in outer-validation MAE on the same held-out rows, using a fixed seed and no model refits.",
            "",
            "| Fold | Feature set | Model | Training WAPE % | Inner validation WAPE % | Outer WAPE % | Top three permutation features (MAE increase) |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    tuning_folder = folder
    if manifest["scope"] == "development":
        tuning_folder = folder.parent / manifest["sample_tuning_source"]
        source = json.loads((tuning_folder / "manifest.json").read_text())
        if sha256(tuning_folder / "tuning.csv") != source["physical"]["tuning.csv"]:
            raise ValueError("Transferred tuning artifact checksum mismatch")
    tuning = pd.read_csv(tuning_folder / "tuning.csv")
    tuning = tuning[tuning.selected]
    scores = pd.read_csv(folder / "metrics.csv").query("fold>0 and cohort=='all'")
    for record in manifest["resources"]["fit_records"]:
        if record["fold"] == "final":
            continue
        fold = int(record["fold"].split("-")[1])
        group = record["feature_set"]
        model = record["model"]
        bundle = load_bundle(
            folder / record["artifact"],
            manifest["feature_sets"][group],
            expected_scope=manifest["scope"],
        )
        names = list(bundle.metadata["feature_names"])
        train = predictors[
            predictors.target_date <= pd.Timestamp(record["training_cutoff"])
        ]
        fit, _ = predict_batch(bundle, train[names])
        t = components(train.observed_sales_window, fit).sum()
        val = predictors[
            predictors.target_date.between(
                pd.Timestamp(manifest["folds"][fold - 1]["validation_start"]),
                pd.Timestamp(manifest["folds"][fold - 1]["validation_end"]),
            )
        ]
        base, _ = predict_batch(bundle, val[names])
        actual = val.observed_sales_window.to_numpy()
        mae = np.mean(abs(base - actual))
        rng = np.random.default_rng(42)
        order = rng.permutation(len(val))
        importance = {}
        matrix = val[names].copy()
        for name in names:
            saved = matrix[name].to_numpy(copy=True)
            matrix[name] = saved[order]
            changed, _ = predict_batch(bundle, matrix)
            importance[name] = float(np.mean(abs(changed - actual)) - mae)
            matrix[name] = saved
        top = ", ".join(
            f"{k} ({v:.5f})"
            for k, v in sorted(importance.items(), key=lambda item: -item[1])[:3]
        )
        inner = tuning.loc[
            (tuning.fold == fold) & (tuning.model == model), "wape"
        ].iloc[0]
        outer = scores.loc[
            (scores.fold == fold)
            & (scores.model == model)
            & (scores.feature_set == group),
            "wape",
        ].iloc[0]
        lines.append(
            f"| {fold} | {group} | {model} | {100 * t.ae / t.actual_abs:.4f} | {inner:.4f} | {outer:.4f} | {top} |"
        )
        del bundle
    lines.extend(
        [
            "",
            "## Linear coefficients",
            "",
            "Absolute standardized coefficients below describe the final fitted sample models. Correlated features can redistribute coefficient magnitude; the sign is conditional on the other predictors.",
            "",
        ]
    )
    for record in manifest["resources"]["fit_records"]:
        if record["fold"] != "final" or record["model"] not in (
            "ridge",
            "linear_regression",
        ):
            continue
        bundle = load_bundle(
            folder / record["artifact"],
            manifest["feature_sets"][record["feature_set"]],
            expected_scope=manifest["scope"],
        )
        estimator = bundle.estimator
        coefficients = estimator.coef_
        pairs = sorted(
            zip(bundle.metadata["feature_names"], coefficients, strict=True),
            key=lambda item: -abs(item[1]),
        )[:5]
        lines.append(
            f"- {record['model']} {record['feature_set']}: "
            + ", ".join(f"{k} ({v:+.5f})" for k, v in pairs)
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    args.report.write_text(diagnostics(args.artifact), encoding="utf8")
