"""Render the measured neural leaderboard from verified artifacts."""

from pathlib import Path

import pandas as pd

from freshmind.reconstruction.loading import verify_artifact


def render(output):
    evaluation = output / "evaluation"
    receipt = verify_artifact(evaluation)
    metrics = pd.read_csv(evaluation / "metrics.csv")
    lines = [
        "# Deep learning forecasting results",
        "",
        "| View | Model | Targets | WAPE % | MAE | RMSE | MAPE % | Bias | Coverage % |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics.loc[
        (metrics.fold == "pooled") & metrics.cohort.isin(["all", "unflagged_proxy"])
    ].itertuples():
        lines.append(
            f"| {row.cohort} | {row.experiment} | {row.targets:,.0f} | {row.wape:.4f} | {row.mae:.6f} | {row.rmse:.6f} | {row.mape:.4f} | {row.bias:.6f} | {row.coverage_pct:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Training and resource evidence",
            "",
            "| Fit | Rows | Series | Epochs | Fit seconds | Inference and parity seconds | Sampled RSS bytes | Model bytes |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for path in sorted(output.glob("development-*-fold-*")):
        m = verify_artifact(path)
        lines.append(
            f"| {path.name} | {m['training_rows']:,} | {m['training_series']:,} | {len(m['stats']['history'])} | {m['stats']['seconds']:.2f} | {m['inference_seconds']:.2f} | {m['peak_rss']:,} | {m['model_bytes']:,} |"
        )
    lines.extend(
        [
            "",
            f"May 30 unlabeled inference rows: {receipt['inference_rows']:,}.",
            "",
            "## Adoption decision",
            "",
        ]
    )
    for name, decision in receipt["decisions"].items():
        lines.append(
            f"- {name}: {'adopt' if decision['adopted'] else 'retain Ridge'}; relative WAPE improvement {decision['relative_improvement']:.4f}% against {decision['reference']} on {decision['cohort']}."
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(
        render(Path(__file__).resolve().parents[1] / "data/processed/deep-learning-v1"),
        end="",
    )
