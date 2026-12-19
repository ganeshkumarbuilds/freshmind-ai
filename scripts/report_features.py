"""Summarize two explicit published runs without accessing source outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from freshmind.data.acquisition import sha256


def report(sample, development):
    lines = [
        "# Phase 6 feature engineering report",
        "",
        "Historical rows require a series known at the origin and a matching development label. March 28 labels are retained separately. Every inference row targets May 9.",
        "",
    ]
    for folder in (sample, development):
        m = json.loads((folder / "manifest.json").read_bytes())
        if any(
            sha256(folder / name) != expected for name, expected in m["sha256"].items()
        ):
            raise ValueError("Artifact checksum mismatch")
        lines.extend(
            [
                f"## {m['scope'].title()}",
                "",
                f"Published directory `{folder.name}`. Runtime {m['runtime_seconds']:.2f} s. Peak process memory {m['peak_memory_bytes']:,} bytes. Free disk at start {m['free_disk_before']:,} bytes. Published files occupy {sum(p.stat().st_size for p in folder.iterdir()):,} bytes.",
                "",
                f"Labels {m['rows']['labels']:,}; evaluation metadata {m['rows']['eligibility']:,}; historical predictors {m['rows']['historical']:,}; unavailable at origin {m['unavailable_history']:,}; incomplete 28-day history {sum(x['warmup'] for x in m['daily_support']):,}; inference {m['rows']['inference']:,}.",
                "",
                "| Artifact | SHA-256 |",
                "|---|---|",
                *[f"| {name} | `{value}` |" for name, value in m["sha256"].items()],
                "",
                f"Input daily SHA-256 `{m['input_sha256']}`. Configuration `{m['configuration_fingerprint']}`. Implementation `{m['implementation_fingerprint']}`.",
                "",
                "| Table | Logical fingerprint |",
                "|---|---|",
                *[f"| {name} | `{value}` |" for name, value in m["logical"].items()],
                "",
            ]
        )
    lines.extend(
        [
            "## Development coverage by target date",
            "",
            "| Target | Known series with labels | Fewer than 28 days |",
            "|---|---:|---:|",
            *[
                f"| {x['date']} | {x['eligible']:,} | {x['warmup']:,} |"
                for x in m["daily_support"]
            ],
            "",
        ]
    )
    s = pd.read_parquet(sample / "historical.parquet")
    definitions = json.loads((development / "registry.json").read_bytes())
    lines.extend(
        [
            "## Predictor profile",
            "",
            "Distribution summaries are for the 100-series historical sample. Missing percentages use all development historical predictor rows. Count and indicator columns remain available during warm-up.",
            "",
            "| Predictor | Family | Type | Development missing | Sample min | Sample median | Sample max |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for name, v in definitions.items():
        x = s[name].astype(float)
        lines.append(
            f"| {name} | {v['family']} | {v['data_type']} | {100 * m['missing'][name] / m['rows']['historical']:.2f}% | {x.min():.4g} | {x.median():.4g} | {x.max():.4g} |"
        )
    x = s[list(definitions)]
    dominant = [
        c for c in x if x[c].value_counts(normalize=True, dropna=False).iloc[0] >= 0.99
    ]
    corr = x.astype(float).corr()
    pairs = (
        corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        .stack()
        .abs()
        .nlargest(5)
    )
    lines.extend(
        [
            "",
            "## Redundancy and historical example",
            "",
            "At least 99% of sample rows share one value (including missing) for "
            + ", ".join(dominant)
            + ".",
            "",
            "Largest absolute sample Pearson correlations among nonconstant predictors (pairwise complete rows):",
            "",
            *[f"- {a} and {b}: {v:.4f}" for (a, b), v in pairs.items()],
            "",
            "Support counts and exposure denominators can be mechanically related. These descriptive correlations do not measure predictive importance.",
            "",
            "One sample series at the final historical target:",
            "",
            "```text",
            s.iloc[-1][
                [
                    "store_id",
                    "product_id",
                    "target_date",
                    "sales_lag_1",
                    "sales_mean_7",
                    "sales_count_7",
                    "stockout_eligible_hours_7",
                    "stockout_fraction_7",
                    "category_count_7",
                ]
            ].to_string(),
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sample", type=Path)
    p.add_argument("development", type=Path)
    args = p.parse_args()
    target = (
        Path(__file__).resolve().parents[1] / "reports/feature-engineering-report.md"
    )
    target.write_text(report(args.sample, args.development), encoding="utf8")
