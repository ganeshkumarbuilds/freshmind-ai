"""Render measured explanation fidelity and global behavior summaries."""

import json
from pathlib import Path

import pandas as pd

from freshmind.reconstruction.loading import verify_artifact


def render(parent):
    artifact = parent / "june06"
    m = verify_artifact(artifact)
    verify_artifact(parent / "evaluation")
    d = json.loads((parent / "evaluation/diagnostics.json").read_text())
    g = pd.read_csv(artifact / "ridge-global.csv")
    g = g.loc[g.aggregation == "feature-family"].sort_values(
        "mean_absolute", ascending=False
    )
    lines = ["# Explainable AI results", "", "## Published coverage", ""]
    for field in (
        "summary_rows",
        "ridge_details",
        "ridge_feature_rows",
        "neural_details",
        "neural_day_rows",
        "sample_details",
        "alternate_details",
    ):
        lines.append(f"- {field}: {m[field]:,}")
    lines += [
        "",
        "## Global Ridge behavior",
        "",
        "| Feature | Mean absolute contribution | Mean signed contribution | Positive fraction |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in g.itertuples():
        lines.append(
            f"| {row.feature} | {row.mean_absolute:.6f} | {row.mean_signed:.6f} | {row.positive_rate:.6f} |"
        )
    lines += [
        "",
        "## LSTM counterfactual window diagnostics",
        "",
        "| Historical days | Mean absolute IG | Mean absolute ablation | Mean absolute discrepancy |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for k, v in d["windows"].items():
        lines.append(
            f"| {k} | {v['mean_absolute_ig']:.6f} | {v['mean_absolute_ablation']:.6f} | {v['mean_absolute_difference']:.6f} |"
        )
    lines += [
        "",
        f"Primary IG mean absolute residual: {d['primary_mean_absolute_residual']:.8f}. Maximum: {d['primary_max_absolute_residual']:.8f}. Failed tolerance cases: {m['ig_failed']}.",
        f"Ridge maximum additivity residual: {m['linear_max_residual']:.3g}. Inventory reconciliation residual: {m['inventory']['order_error']:.3g}.",
        "",
        "Attributions depend on the chosen baseline and describe model behavior. Inventory quantities are simulated, and latent demand is estimated.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(
        render(
            Path(__file__).resolve().parents[1] / "data/processed/explainability-v1"
        ),
        end="",
    )
