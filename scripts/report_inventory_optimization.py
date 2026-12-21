"""Render measured inventory simulation tables from checked artifacts."""

from pathlib import Path

import pandas as pd

from freshmind.reconstruction.loading import verify_artifact


def render(parent):
    simulation = parent / "simulation-development"
    final = parent / "final"
    verify_artifact(simulation)
    receipt = verify_artifact(final)
    metrics = pd.read_csv(simulation / "metrics.csv")
    primary = metrics.query(
        "cohort == 'all' and ratio == 3 and stock == 0.5 and incoming == 0"
    )
    lines = [
        "# Inventory optimization results",
        "",
        "All costs and stock quantities are simulation inputs and outputs in normalized units.",
        "",
        "| Demand world | Policy | Targets | Shortage | Surplus | Fill rate % | Simulated cost | Change vs A-point % |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in primary.itertuples():
        lines.append(
            f"| {row.world} | {row.policy} | {row.targets:,.0f} | {row.shortage:,.2f} | {row.surplus:,.2f} | {row.fill_rate * 100:.4f} | {row.total_cost:,.2f} | {row.relative_cost_change:.4f} |"
        )
    lines += [
        "",
        "## Calibration diagnostics (in-sample)",
        "",
        "| Model | View | Nominal | Empirical coverage | Mean width | Median width | Pinball |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in pd.read_csv(final / "calibration-summary.csv").itertuples():
        lines.append(
            f"| {row.model} | {row.view} | {row.level:.2f} | {row.coverage:.4f} | {row.mean_width:.4f} | {row.median_width:.4f} | {row.pinball:.4f} |"
        )
    lines += [
        "",
        f"June 6 unlabeled model-series recommendations: {receipt['rows']:,}.",
        "",
        "The full metrics artifact includes all cost and starting inventory sensitivities, cohorts, and additive quantity/cost totals.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(
        render(Path(__file__).resolve().parents[1] / "data/processed/inventory-v1"),
        end="",
    )
