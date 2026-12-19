"""Frozen one-day-ahead benchmarks using only registered raw-sales features."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from freshmind.features.history import KEY
from freshmind.features.registry import registry

MODELS = {
    "persistence": ("sales_lag_1", 1),
    "seasonal_naive": ("sales_lag_7", 1),
    "ma7": ("sales_mean_7", 7),
    "ma28": ("sales_mean_28", 28),
}
START = date(2024, 5, 9)
END = date(2024, 5, 29)

_FROZEN_CONFIG = {
    "version": "1",
    "history_start": "2024-03-28",
    "history_end": "2024-05-08",
    "maximum_outcome_date": "2024-05-29",
    "target": "observed_sales_window",
    "selling_window": "[06:00, 22:00)",
    "fold_starts": ["2024-05-09", "2024-05-16", "2024-05-23"],
    "fold_ends": ["2024-05-15", "2024-05-22", "2024-05-29"],
    "models": ["persistence", "seasonal_naive", "ma7", "ma28"],
    "features": ["sales_lag_1", "sales_lag_7", "sales_mean_7", "sales_mean_28"],
    "windows": [1, 1, 7, 28],
    "minimum_support": 1,
    "sample_seed": 42,
    "sample_series_count": 100,
    "development_series_count": 50000,
    "missing_day_policy": "exclude from available-case mean denominator",
    "candidate_policy": "known in the initial history through 2024-05-08",
    "scoring_eligibility": "finite available forecast and observed target label",
    "primary_comparison": "pooled WAPE on the strict common-target intersection",
    "selection": "lowest common-target WAPE; then lowest MAE; then configured model order",
    "metric_policy": "pool additive error sums and denominators; undefined ratios are null with a reason",
    "cohorts": [
        "all",
        "stockout_0",
        "stockout_1_15",
        "stockout_16",
        "zero_sales",
        "nonzero_sales",
        "weekday",
        "weekend",
        "product",
        "historical_volume_tertile",
        "support_full",
        "support_partial",
        "support_missing",
        "primary",
        "fallback",
        "prior_stockout",
    ],
    "illustration": "lexicographically first frozen store-product",
    "membership": "known by May 8, frozen across folds; every member times every validation day",
    "scoring": "finite available forecast and observed label; primary comparison on strict common keys",
    "metrics": "MAE, RMSE, WAPE percent, nonzero-only MAPE percent, mean forecast minus actual; undefined denominators are null",
    "phase6_suffix": "9fbe511c90-e0be6aba4929",
    "fallback": {
        "persistence": ["latest_eligible", "unavailable"],
        "seasonal_naive": ["persistence", "latest_eligible", "unavailable"],
        "ma7": ["persistence", "latest_eligible", "unavailable"],
        "ma28": ["persistence", "latest_eligible", "unavailable"],
    },
    "model_definitions": {
        "persistence": "observed_sales_window at exact target_date minus 1 calendar day",
        "seasonal_naive": "observed_sales_window at exact target_date minus 7 calendar days",
        "ma7": "available-case mean over exact calendar dates target_date minus 7 through target_date minus 1",
        "ma28": "available-case mean over exact calendar dates target_date minus 28 through target_date minus 1",
    },
}


def schedule(config):
    if config != _FROZEN_CONFIG:
        raise ValueError("Incompatible frozen benchmark design")
    starts = [START + timedelta(days=7 * i) for i in range(3)]
    entries = registry()
    if any(entries[name]["family"] != "A" for name, _ in MODELS.values()):
        raise ValueError("Feature outside raw-history allowlist")
    return [
        (i + 1, start + timedelta(days=j))
        for i, start in enumerate(starts)
        for j in range(7)
    ]


def frozen_schedule():
    return schedule(_FROZEN_CONFIG)


def forecast(features, model, latest):
    """Latest values must come from the same origin-known series index."""
    if (
        model not in MODELS
        or not features.index.is_unique
        or features.index.names != KEY
        or not features.index.equals(latest.index)
    ):
        raise ValueError("Invalid or misaligned forecast keys")
    col, width = MODELS[model]
    primary = features[col]
    support = primary.notna().astype(int)
    if width > 1:
        support = features[f"sales_count_{width}"]
        if (
            support.isna().any()
            or (support < 0).any()
            or (support > width).any()
            or (support != support.astype(int)).any()
            or (primary.notna() != support.gt(0)).any()
        ):
            raise ValueError("Invalid moving-average support")
    prev = features["sales_lag_1"]
    pred = primary.fillna(prev).fillna(latest)
    if np.isinf(pred).any() or (pred < 0).any():
        raise ValueError("Invalid forecast")
    primary_available = primary.notna()
    previous_available = prev.notna()
    latest_available = latest.notna()
    effective = np.select(
        [primary_available, previous_available, latest_available],
        [model, "persistence", "latest"],
        default="unavailable",
    )
    fallback_reason = np.select(
        [
            primary_available,
            (model != "persistence") & previous_available,
            latest_available,
        ],
        ["none", "exact_previous_day", "latest_eligible"],
        default="no_history",
    )
    return pd.DataFrame(
        dict(
            prediction=pred,
            effective_method=effective,
            fallback_reason=fallback_reason,
            support=support,
            full_support=support.eq(width),
            available=pred.notna(),
        ),
        index=features.index,
    )
