"""Historical evidence, with unavailable calibration-hour provenance explicit."""

import numpy as np
import pandas as pd

from freshmind.features.history import KEY, SALE, STOCK
from freshmind.reconstruction.pipeline import DEMAND


def reconcile_hours(hourly, daily):
    if (
        not np.isfinite(
            hourly[
                [
                    "observed_sales",
                    "estimated_demand",
                    "estimated_lost_demand",
                    "lower",
                    "upper",
                ]
            ].to_numpy()
        ).all()
        or (hourly.estimated_demand < hourly.observed_sales).any()
        or not np.array_equal(
            hourly.loc[~hourly.stockout, "observed_sales"],
            hourly.loc[~hourly.stockout, "estimated_demand"],
        )
    ):
        raise ValueError("Invalid historical reconstruction evidence")
    group = (
        hourly.groupby(KEY, sort=True)
        .agg(
            observed_sales=("observed_sales", "sum"),
            estimated_demand=("estimated_demand", "sum"),
            estimated_lost_demand=("estimated_lost_demand", "sum"),
            flagged=("stockout", "sum"),
            lower=("lower", "sum"),
            upper=("upper", "sum"),
            hours=("hour", "count"),
        )
        .reset_index()
    )
    merged = group.merge(daily, on=KEY, validate="one_to_one")
    if len(merged) != len(daily) or not merged.hours.eq(16).all():
        raise ValueError("Incomplete reconstruction day")
    for left, right in [
        ("observed_sales", SALE),
        ("estimated_demand", DEMAND),
        ("estimated_lost_demand_x", "estimated_lost_demand_y"),
        ("flagged", STOCK),
        ("lower", "lower_demand"),
        ("upper", "upper_demand"),
    ]:
        np.testing.assert_allclose(merged[left], merged[right], rtol=1e-12, atol=1e-12)
    return group


def historical_evidence(row):
    return dict(
        observed_sales=float(row[SALE]),
        reconstructed_demand=float(row[DEMAND]),
        estimated_hidden_demand=float(row[DEMAND] - row[SALE]),
        flagged_hours=int(row[STOCK]),
        lower=float(row.lower_demand),
        upper=float(row.upper_demand),
        uncertainty_width=float(row.upper_demand - row.lower_demand),
        support=None
        if "historical_support" not in row
        else int(row.historical_support),
        fallback=None if "fallback_4_hours" not in row else int(row.fallback_4_hours),
        method="median",
        unconstrained_hourly_estimate=None,
    )


def hour_evidence(row):
    return dict(
        observed=float(row.observed_sales),
        stockout=bool(row.stockout),
        reconstructed=float(row.estimated_demand),
        estimated_lost=float(row.estimated_lost_demand),
        support=int(row.support),
        fallback=int(row.fallback),
        lower=float(row.lower),
        upper=float(row.upper),
        history_cutoff=str(pd.Timestamp(row.history_cutoff).date()),
        method=row.method,
        estimated_unconstrained_demand=None,
        explanation="Historical median estimate bounded below by fulfilled sales."
        if row.stockout
        else "Recorded unflagged sales preserved.",
    )
