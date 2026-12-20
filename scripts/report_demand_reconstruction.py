"""Render measured reconstruction and forecast results from local artifacts."""

import argparse
from pathlib import Path

import pandas as pd

from freshmind.reconstruction.loading import verify_artifact


def render(reconstruction, evaluation):
    m = verify_artifact(reconstruction)
    e = verify_artifact(evaluation)
    synthetic = pd.read_csv(reconstruction / "synthetic-metrics.csv")
    forecast = pd.read_csv(evaluation / "metrics.csv")
    lines = [
        "# Demand reconstruction results",
        "",
        f"Selected method: {m['method']}. All quantities are normalized units. Estimates are latent-demand scenarios.",
        "",
        "## Reconstruction totals",
        "",
    ]
    lines.extend(f"- {key}: {value:,.6g}" for key, value in m["rows"].items())
    lines.extend(
        [
            "",
            "## Synthetic inner validation",
            "",
            "| Method | WAPE % | MAE | RMSE | Bias | Interval coverage % |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in synthetic.loc[synthetic.cohort == "all"].itertuples():
        lines.append(
            f"| {row.method} | {row.wape:.4f} | {row.mae:.6f} | {row.rmse:.6f} | {row.bias:.6f} | {row.interval_coverage_pct:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Full-population matched forecasts",
            "",
            "| View | Experiment | Targets | WAPE % | MAE | RMSE | MAPE % | Bias | Coverage % |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in forecast.loc[
        (forecast.fold == "pooled") & forecast.cohort.isin(["all", "unflagged_proxy"])
    ].itertuples():
        lines.append(
            f"| {row.cohort} | {row.experiment} | {row.targets:,.0f} | {row.wape:.4f} | {row.mae:.6f} | {row.rmse:.6f} | {row.mape:.4f} | {row.bias:.6f} | {row.coverage_pct:.2f} |"
        )
    lines.extend(
        [
            "",
            f"Provisional demand-aware candidate: {e['provisional_demand_candidate']}. May 30 unlabeled forecasts: {e['inference_rows']:,}.",
            "",
            f"Reconstruction artifact: `{reconstruction.as_posix()}`.",
            "",
            f"Evaluation artifact: `{evaluation.as_posix()}`.",
            "",
            "Fully unflagged sales are an imperfect demand proxy. The development folds have been examined previously. Historical quantile scenarios are empirical sensitivity ranges. True lost demand remains unobserved.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    args = parser.parse_args()
    print(render(args.reconstruction, args.evaluation))
