"""Bounded reconciliation and pooled common-target scoring."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.evaluation.benchmark import components, metrics
from freshmind.features.history import CATEGORY, KEY, SALE, STOCK
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget

from .forecasting import FOLDS, KEY_DATE
from .loading import DATES, verify_artifact
from .pipeline import DEMAND


def reconcile(reconstruction):
    manifest = verify_artifact(reconstruction)
    counts = 0
    with (
        pq.ParquetFile(reconstruction / "hourly.parquet") as hourly,
        pq.ParquetFile(reconstruction / "daily.parquet") as daily,
    ):
        group = 0
        for i, day in enumerate(DATES):
            expected = daily.read_row_group(i).to_pandas()
            parts = []
            remaining = len(expected) * 16
            while remaining:
                frame = hourly.read_row_group(group).to_pandas()
                group += 1
                if (
                    len(frame) > remaining
                    or not frame.local_date.eq(day).all()
                    or not frame.history_cutoff.eq(day - pd.Timedelta(days=1)).all()
                ):
                    raise ValueError("Hourly temporal alignment failure")
                numeric = frame[
                    [
                        "observed_sales",
                        "estimated_demand",
                        "estimated_lost_demand",
                        "lower",
                        "upper",
                    ]
                ].to_numpy()
                if not np.isfinite(numeric).all() or (numeric < 0).any():
                    raise ValueError("Invalid reconstruction quantities")
                np.testing.assert_array_equal(
                    frame.loc[~frame.stockout, "estimated_demand"],
                    frame.loc[~frame.stockout, "observed_sales"],
                )
                assert (
                    (frame.observed_sales <= frame.lower).all()
                    and (frame.lower <= frame.estimated_demand).all()
                    and (frame.estimated_demand <= frame.upper).all()
                )
                np.testing.assert_allclose(
                    frame.estimated_demand - frame.observed_sales,
                    frame.estimated_lost_demand,
                    atol=1e-12,
                )
                assert np.array_equal(
                    frame.hour.to_numpy(), np.tile(np.arange(6, 22), len(frame) // 16)
                )
                parts.append(
                    frame.groupby(KEY, sort=False, as_index=False)[
                        [
                            "observed_sales",
                            "estimated_demand",
                            "estimated_lost_demand",
                            "lower",
                            "upper",
                            "stockout",
                        ]
                    ].sum()
                )
                remaining -= len(frame)
                counts += len(frame)
            actual = pd.concat(parts, ignore_index=True)
            if not actual[KEY].equals(expected[KEY]) or actual.duplicated(KEY).any():
                raise ValueError("Daily reconstruction membership mismatch")
            np.testing.assert_allclose(
                actual.iloc[:, 2:],
                expected[
                    [
                        SALE,
                        DEMAND,
                        "estimated_lost_demand",
                        "lower_demand",
                        "upper_demand",
                        STOCK,
                    ]
                ],
                rtol=1e-12,
                atol=1e-12,
            )
            check_memory_budget(capture_snapshot(), min_available_bytes=0)
        assert (
            group == hourly.num_row_groups and counts == manifest["rows"]["hourly_rows"]
        )
    return counts


def aligned_predictions(frame, keys):
    if frame.duplicated(KEY_DATE).any() or len(frame) != len(keys):
        raise ValueError("Duplicate or incomplete forecast membership")
    indexed = frame.set_index(KEY_DATE).reindex(pd.MultiIndex.from_frame(keys))
    values = indexed.prediction.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Missing or invalid common-target prediction")
    return values


def score(root, reconstruction, output):
    rm = verify_artifact(reconstruction)
    membership_count = rm["lineage"]["membership_count"]
    source = reconstruction.parent / f"features-{reconstruction.name}"
    verify_artifact(source)
    prior = (
        root
        / "data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94"
    )
    final = output / "evaluation"
    if final.exists():
        verify_artifact(final)
        return final
    totals = {}
    references = {}
    inference = []
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        with (
            pq.ParquetFile(source / "labels.parquet") as labels,
            pq.ParquetFile(source / "predictors.parquet") as predictors,
            pq.ParquetFile(reconstruction / "daily.parquet") as daily,
        ):
            for fold, days in FOLDS:
                forecasts = {}
                versions = {}
                for experiment in "ABC":
                    unit = (
                        prior / f"fold-{fold}-A-ridge"
                        if experiment == "A"
                        else output / f"fold-{fold}-{experiment}"
                    )
                    receipt = verify_artifact(unit)
                    if receipt["training_rows"] != days * membership_count:
                        raise ValueError("Unexpected fitted row count")
                    if experiment == "A" and receipt[
                        "source_manifest_sha256"
                    ] != sha256(
                        root
                        / "data/processed/ml-v1/development-causal-replay-v1/manifest.json"
                    ):
                        raise ValueError("Phase 8 reference provenance mismatch")
                    forecasts[experiment] = pd.read_parquet(
                        unit / "predictions.parquet", columns=[*KEY_DATE, "prediction"]
                    )
                    versions[experiment] = receipt["physical"]["model.joblib"]
                    references[f"{fold}-{experiment}"] = sha256(unit / "manifest.json")
                    if len(forecasts[experiment]) != membership_count * (
                        7 if fold else 1
                    ):
                        raise ValueError("Unexpected forecast count")
                if fold == 0:
                    history = daily.read_row_group(62).to_pandas()
                    keys = history[KEY].assign(target_date=pd.Timestamp("2024-05-30"))
                    for experiment, frame in forecasts.items():
                        pred = aligned_predictions(frame, keys)
                        inference.append(
                            keys.assign(
                                experiment=experiment,
                                prediction=pred,
                                forecast_origin_date=pd.Timestamp("2024-05-29"),
                                history_cutoff=pd.Timestamp("2024-05-29"),
                                training_cutoff=pd.Timestamp("2024-05-29"),
                                model_version=versions[experiment],
                                reconstruction_version="observed"
                                if experiment == "A"
                                else rm["implementation_sha256"],
                                feature_schema_version="1.0",
                                historical_insufficient_hours=history.insufficient_hours,
                                historical_support=history.historical_support,
                            )
                        )
                    continue
                for i in range(days, days + 7):
                    target = DATES[i + 1]
                    label = labels.read_row_group(i).to_pandas()
                    history = daily.read_row_group(i).to_pandas()
                    feature = predictors.read_row_group(
                        i, columns=[*KEY_DATE, "stockout_fraction_28", "sales_mean_28"]
                    ).to_pandas()
                    if (
                        not label.target_date.eq(target).all()
                        or not label[KEY].equals(history[KEY])
                        or not label[KEY_DATE].equals(feature[KEY_DATE])
                    ):
                        raise ValueError("Scoring target alignment failure")
                    actual = label[SALE].to_numpy()
                    flag = label[STOCK].to_numpy()
                    exposure = feature.stockout_fraction_28.to_numpy()
                    volume = feature.sales_mean_28.to_numpy()
                    cohorts = {
                        "all": np.ones(len(label), bool),
                        "unflagged_proxy": flag == 0,
                        "partial_stockout": (flag > 0) & (flag < 16),
                        "full_stockout": flag == 16,
                        "zero_sales": actual == 0,
                        "nonzero_sales": actual > 0,
                        "exposure_low": exposure < 0.1,
                        "exposure_medium": (exposure >= 0.1) & (exposure < 0.5),
                        "exposure_high": exposure >= 0.5,
                        "volume_low": volume < 0.5,
                        "volume_medium": (volume >= 0.5) & (volume < 2),
                        "volume_high": volume >= 2,
                        "prior_insufficient": history.insufficient_hours.to_numpy() > 0,
                        "prior_supported": history.insufficient_hours.to_numpy() == 0,
                        "weekend" if target.dayofweek >= 5 else "weekday": np.ones(
                            len(label), bool
                        ),
                    }
                    for category in history[CATEGORY].unique():
                        cohorts[f"category_{category:g}"] = (
                            history[CATEGORY].to_numpy() == category
                        )
                    for level in range(1, 6):
                        cohorts[f"prior_fallback_{level}"] = (
                            history[f"fallback_{level}_hours"].to_numpy() > 0
                        )
                    for experiment, frame in forecasts.items():
                        pred = aligned_predictions(
                            frame.loc[frame.target_date == target], label[KEY_DATE]
                        )
                        comp = components(actual, pred)
                        for cohort, mask in cohorts.items():
                            values = comp.loc[mask].sum()
                            for period in (fold, "pooled"):
                                key = (experiment, period, cohort)
                                totals[key] = totals.get(key, 0) + values
                    check_memory_budget(capture_snapshot(), min_available_bytes=0)
        rows = []
        for (experiment, fold, cohort), values in totals.items():
            row = metrics(values.to_frame().T).iloc[0].to_dict()
            rows.append(dict(row, experiment=experiment, fold=fold, cohort=cohort))
        report = pd.DataFrame(rows)
        baseline = report.loc[
            report.experiment == "A", ["fold", "cohort", "wape"]
        ].rename(columns={"wape": "reference_wape"})
        report = report.merge(baseline, on=["fold", "cohort"], validate="many_to_one")
        report["wape_difference_pp"] = report.wape - report.reference_wape
        report["relative_improvement_pct"] = (
            -100 * report.wape_difference_pp / report.reference_wape.replace(0, np.nan)
        )
        report.to_csv(stage / "metrics.csv", index=False)
        inference_frame = pd.concat(inference, ignore_index=True)
        assert (
            len(inference_frame) == 3 * membership_count
            and not inference_frame.duplicated([*KEY_DATE, "experiment"]).any()
        )
        inference_frame.to_parquet(stage / "may30_predictions.parquet", index=False)
        proxy = report.loc[
            (report.fold == "pooled")
            & (report.cohort == "unflagged_proxy")
            & report.experiment.isin(["B", "C"])
        ].copy()
        proxy["absolute_bias"] = proxy.bias.abs()
        champion = (
            proxy.sort_values(
                ["coverage_pct", "wape", "absolute_bias", "experiment"],
                ascending=[False, True, True, True],
            )
            .iloc[0]
            .experiment
        )
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    reconstruction_sha256=sha256(reconstruction / "manifest.json"),
                    references=references,
                    validation_rows=63 * membership_count,
                    inference_rows=len(inference_frame),
                    provisional_demand_candidate=champion,
                    physical={p.name: sha256(p) for p in stage.iterdir()},
                ),
                indent=2,
            )
        )
        stage.rename(final)
    return final
