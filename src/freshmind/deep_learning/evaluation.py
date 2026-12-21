"""Matched full-population scoring with additive cohort metrics."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.evaluation.benchmark import components, metrics
from freshmind.features.history import KEY, SALE, STOCK
from freshmind.reconstruction.evaluation import aligned_predictions
from freshmind.reconstruction.forecasting import KEY_DATE
from freshmind.reconstruction.loading import DATES, verify_artifact

from .pipeline import FOLDS, SOURCE


def score(root, output):
    final = output / "evaluation"
    if final.exists():
        verify_artifact(final)
        return final
    source = root / SOURCE
    rm = verify_artifact(source)
    membership_count = rm["lineage"]["membership_count"]
    base = root / "data/processed/baselines-v1" / rm["lineage"]["phase7_baseline_run"]
    verify_artifact(base)
    prior = (
        root
        / "data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94"
    )
    reconstructed = (
        root
        / "data/processed/reconstruction-v1/forecast-development-features-development-2f3e5fabb1-94e951c371"
    )
    features = (
        root
        / "data/processed/reconstruction-v1/features-development-2f3e5fabb1-94e951c371"
    )
    verify_artifact(features)
    totals = {}
    inference = []
    references = {}
    with (
        pq.ParquetFile(source / "daily.parquet") as daily,
        pq.ParquetFile(features / "predictors.parquet") as historical,
    ):
        for fold, cutoff in FOLDS:
            forecasts = {}
            for experiment in (
                ("DL-A", "DL-B") if not fold else ("A", "B", "C", "DL-A", "DL-B")
            ):
                unit = (
                    prior / f"fold-{fold}-A-ridge"
                    if experiment == "A"
                    else reconstructed / f"fold-{fold}-{experiment}"
                    if experiment in ("B", "C")
                    else output / f"development-{experiment}-fold-{fold}"
                )
                receipt = verify_artifact(unit)
                references[f"{fold}-{experiment}"] = sha256(unit / "manifest.json")
                forecasts[experiment] = pd.read_parquet(
                    unit / "predictions.parquet", columns=[*KEY_DATE, "prediction"]
                )
                if len(forecasts[experiment]) != membership_count * (7 if fold else 1):
                    raise ValueError("Incomplete forecast panel")
                if not fold:
                    keys = (
                        daily.read_row_group(62, columns=KEY)
                        .to_pandas()
                        .assign(target_date=pd.Timestamp("2024-05-30"))
                    )
                    pred = aligned_predictions(forecasts[experiment], keys)
                    inference.append(
                        keys.assign(
                            experiment=experiment,
                            prediction=pred,
                            training_cutoff=pd.Timestamp("2024-05-29"),
                            history_cutoff=pd.Timestamp("2024-05-29"),
                            forecast_origin_date=pd.Timestamp("2024-05-29"),
                            model_sha256=receipt["physical"]["weights.pt"],
                            source_sha256=receipt["identity"]["source_sha256"],
                            sequence_version="1.0",
                        )
                    )
            if not fold:
                continue
            for day in range(cutoff + 1, cutoff + 8):
                date = DATES[day]
                actual = daily.read_row_group(
                    day, columns=[*KEY, SALE, STOCK]
                ).to_pandas()
                keys = actual[KEY].assign(target_date=date)
                past = historical.read_row_group(
                    day - 1,
                    columns=[*KEY_DATE, "stockout_fraction_28", "sales_mean_28"],
                ).to_pandas()
                previous = daily.read_row_group(
                    day - 1, columns=[*KEY, "insufficient_hours"]
                ).to_pandas()
                if not keys.equals(past[KEY_DATE]) or not actual[KEY].equals(
                    previous[KEY]
                ):
                    raise ValueError("Historical cohort alignment failure")
                y = actual[SALE].to_numpy()
                flags = actual[STOCK].to_numpy()
                exposure = past.stockout_fraction_28.to_numpy()
                volume = past.sales_mean_28.to_numpy()
                cohorts = {
                    "all": np.ones(len(y), bool),
                    "unflagged_proxy": flags == 0,
                    "partial_stockout": (flags > 0) & (flags < 16),
                    "full_stockout": flags == 16,
                    "zero_sales": y == 0,
                    "nonzero_sales": y > 0,
                    "exposure_low": exposure < 0.1,
                    "exposure_medium": (exposure >= 0.1) & (exposure < 0.5),
                    "exposure_high": exposure >= 0.5,
                    "volume_low": volume < 0.5,
                    "volume_medium": (volume >= 0.5) & (volume < 2),
                    "volume_high": volume >= 2,
                    "prior_insufficient": previous.insufficient_hours.to_numpy() > 0,
                    "prior_supported": previous.insufficient_hours.to_numpy() == 0,
                    "weekend" if date.dayofweek >= 5 else "weekday": np.ones(
                        len(y), bool
                    ),
                }
                ma7 = pd.read_parquet(
                    base / "predictions.parquet",
                    columns=[*KEY_DATE, "prediction"],
                    filters=[("model", "==", "ma7"), ("target_date", "==", date)],
                )
                predictions = {
                    name: aligned_predictions(
                        frame.loc[frame.target_date == date], keys
                    )
                    for name, frame in forecasts.items()
                }
                predictions["MA7"] = aligned_predictions(ma7, keys)
                for name, pred in predictions.items():
                    comp = components(y, pred)
                    for cohort, mask in cohorts.items():
                        part = comp.loc[mask].sum()
                        for period in (fold, "pooled"):
                            key = (name, period, cohort)
                            totals[key] = totals.get(key, 0) + part
    rows = []
    for (experiment, fold, cohort), part in totals.items():
        rows.append(
            dict(
                metrics(part.to_frame().T).iloc[0].to_dict(),
                experiment=experiment,
                fold=fold,
                cohort=cohort,
            )
        )
    report = pd.DataFrame(rows)
    for reference in ("A", "B", "MA7"):
        ref = report.loc[
            report.experiment == reference, ["fold", "cohort", "wape"]
        ].rename(columns={"wape": f"wape_{reference}"})
        report = report.merge(ref, on=["fold", "cohort"], validate="many_to_one")
        report[f"difference_pp_{reference}"] = report.wape - report[f"wape_{reference}"]
        report[f"relative_improvement_{reference}"] = (
            -100
            * report[f"difference_pp_{reference}"]
            / report[f"wape_{reference}"].replace(0, np.nan)
        )
    decisions = {}
    pooled = report.loc[report.fold == "pooled"]
    for name, reference, cohort in (
        ("DL-A", "A", "all"),
        ("DL-B", "B", "unflagged_proxy"),
    ):
        pair = pooled.loc[pooled.cohort == cohort].set_index("experiment")
        candidate = pair.loc[name]
        baseline = pair.loc[reference]
        operational = pooled.loc[
            pooled.experiment.eq(name)
            & pooled.cohort.isin(
                ["unflagged_proxy", "partial_stockout", "exposure_high"]
            )
        ]
        cohort_gate = (
            bool(
                (operational[f"relative_improvement_{reference}"].dropna() >= -5).all()
            )
            if name == "DL-A"
            else True
        )
        adopted = bool(
            candidate[f"relative_improvement_{reference}"] >= 1
            and candidate.coverage_pct >= baseline.coverage_pct
            and abs(candidate.bias) <= abs(baseline.bias) + 0.02
            and candidate.rmse <= baseline.rmse * 1.01
            and cohort_gate
        )
        decisions[name] = dict(
            adopted=adopted,
            relative_improvement=float(candidate[f"relative_improvement_{reference}"]),
            reference=reference,
            cohort=cohort,
            operational_cohort_gate=cohort_gate,
        )
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        report.to_csv(stage / "metrics.csv", index=False)
        predictions = pd.concat(inference, ignore_index=True)
        assert (
            len(predictions) == 2 * membership_count
            and not predictions.duplicated([*KEY_DATE, "experiment"]).any()
        )
        predictions.to_parquet(stage / "may30_predictions.parquet", index=False)
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    decisions=decisions,
                    references=references,
                    validation_rows=42 * membership_count,
                    inference_rows=len(predictions),
                    physical={p.name: sha256(p) for p in stage.iterdir()},
                ),
                indent=2,
            )
        )
        stage.rename(final)
    return final
