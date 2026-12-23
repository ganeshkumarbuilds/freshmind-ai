"""Chronological drift diagnostics; thresholds flag investigation, not model degradation."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def psi(reference, monitored):
    reference = np.asarray(reference, dtype=float)
    monitored = np.asarray(monitored, dtype=float)
    r = reference[np.isfinite(reference)]
    m = monitored[np.isfinite(monitored)]
    if not len(r) or not len(m):
        return None
    unique = np.unique(np.quantile(r, np.linspace(0, 1, 11)))
    if len(unique) == 1:
        edges = [-np.inf, unique[0], np.nextafter(unique[0], np.inf), np.inf]
    else:
        edges = np.r_[-np.inf, unique[1:-1], np.inf]
    a = np.histogram(r, bins=edges)[0] / len(r)
    b = np.histogram(m, bins=edges)[0] / len(m)
    a, b = np.maximum(a, 1e-6), np.maximum(b, 1e-6)
    return float(np.sum((b - a) * np.log(b / a)))


def compare(reference, monitored):
    a, b = np.asarray(reference, dtype=float), np.asarray(monitored, dtype=float)
    score = psi(a, b)
    return dict(
        reference_support=len(a),
        monitored_support=len(b),
        reference_mean=float(np.nanmean(a)) if np.isfinite(a).any() else None,
        monitored_mean=float(np.nanmean(b)) if np.isfinite(b).any() else None,
        reference_missing=float((~np.isfinite(a)).mean()),
        monitored_missing=float((~np.isfinite(b)).mean()),
        psi=score,
        status="unavailable"
        if score is None
        else "investigate"
        if score >= 0.25
        else "watch"
        if score >= 0.1
        else "stable",
    )


def chronological_drift(path):
    columns = [
        "observed_sales_window",
        "reconstructed_demand",
        "stockout_hours_window",
        "discount",
        "avg_temperature",
        "historical_support",
        "uncertainty_width",
        "insufficient_hours",
    ]
    starting = date(2024, 3, 28)
    windows = [
        (date(2024, 5, 1), date(2024, 5, 7)),
        (date(2024, 5, 23), date(2024, 5, 29)),
    ]
    values = []
    with pq.ParquetFile(path) as file:
        for start, end in windows:
            samples = {c: [] for c in columns}
            day = start
            while day <= end:
                table = file.read_row_group((day - starting).days, columns=columns)
                for c in columns:
                    samples[c].append(table[c].to_numpy())
                day += timedelta(days=1)
            values.append({c: np.concatenate(v) for c, v in samples.items()})
    return dict(
        reference=[str(d) for d in windows[0]],
        monitored=[str(d) for d in windows[1]],
        metrics={c: compare(values[0][c], values[1][c]) for c in columns},
        limitations="Historical demand and reconstruction/feature distributions; PSI is an investigation signal. No future outcomes or observed production drift.",
    )


def model_drift(artifacts):
    """Compare authorized predictions and fully unflagged development residuals."""
    from freshmind.reconstruction.loading import verify_artifact

    previous = pd.read_parquet(
        artifacts.neural / "may30_predictions.parquet",
        columns=["prediction", "experiment"],
        filters=[("experiment", "==", "DL-B")],
    )
    final = pd.read_parquet(
        artifacts.inventory / "recommendations.parquet",
        columns=["prediction", "model"],
        filters=[("model", "==", "DL-B")],
    )
    result = {
        "forecast_windows": ["2024-05-30", "2024-06-06"],
        "DL-B_forecast_distribution": compare(previous.prediction, final.prediction),
    }
    residuals = []
    periods = []
    start = pd.Timestamp("2024-03-28")
    with pq.ParquetFile(artifacts.reconstruction / "daily.parquet") as daily:
        for fold in (1, 3):
            source = (
                artifacts.root
                / f"data/processed/deep-learning-v1/development-DL-B-fold-{fold}"
            )
            verify_artifact(source)
            predictions = pd.read_parquet(
                source / "predictions.parquet",
                columns=["store_id", "product_id", "target_date", "prediction"],
            )
            predictions["target_date"] = pd.to_datetime(predictions.target_date)
            days = sorted(predictions.target_date.unique())
            if (
                not days
                or pd.Timestamp(days[-1]) > pd.Timestamp("2024-05-29")
                or pd.Timestamp(days[0]) < start
            ):
                raise ValueError("Residual comparison violates development cutoff")
            parts = []
            for day in days:
                frame = daily.read_row_group(
                    (pd.Timestamp(day) - start).days,
                    columns=[
                        "store_id",
                        "product_id",
                        "local_date",
                        "observed_sales_window",
                        "stockout_hours_window",
                    ],
                ).to_pandas()
                frame["target_date"] = pd.to_datetime(frame.pop("local_date"))
                parts.append(frame.loc[frame.stockout_hours_window == 0])
            matched = predictions.merge(
                pd.concat(parts, ignore_index=True),
                on=["store_id", "product_id", "target_date"],
                validate="one_to_one",
            )
            residuals.append(
                (matched.prediction - matched.observed_sales_window).to_numpy()
            )
            periods.append(
                [str(pd.Timestamp(days[0]).date()), str(pd.Timestamp(days[-1]).date())]
            )
    result.update(
        residual_windows=periods,
        DL_B_unflagged_proxy_residual=compare(*residuals),
        limitations="Prediction distributions compare unlabeled May 30 and June 6. Residuals use only fully unflagged development observations through May 29.",
    )
    return result
