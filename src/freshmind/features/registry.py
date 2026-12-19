"""Explicit model input contract. Unregistered columns cannot enter the matrix."""

from .history import CATEGORY, CONTEXT, KEY, SALE, STOCK


def registry():
    rows = {}

    def add(name, family, source, calculation, unit, days, nullable=True):
        rows[name] = dict(
            family=family,
            source_columns=source,
            calculation=calculation,
            units=unit,
            required_history_days=days,
            nullable=nullable,
            earliest_availability="target calendar" if days == 0 else "close of origin",
            leakage_risk="calendar only"
            if days == 0
            else "exclude target and later observations",
            predictor_eligible=True,
        )

    for k in (1, 7, 14):
        add(
            f"sales_lag_{k}",
            "A",
            [SALE],
            f"Exact target minus {k} days",
            "normalized sales",
            k,
        )
        add(
            f"sales_lag_{k}_missing",
            "A",
            [SALE],
            "Exact day unavailable",
            "indicator",
            k,
            False,
        )
    for w in (7, 28):
        for stat, formula, unit, nullable in [
            ("mean", "Mean of known selling-window totals", "normalized sales", True),
            (
                "sd",
                "Sample standard deviation, minimum two days",
                "normalized sales",
                True,
            ),
            ("count", "Number of known daily totals", "days", False),
            ("missing_days", "Window width minus known days", "days", False),
        ]:
            add(f"sales_{stat}_{w}", "A", [SALE], formula, unit, w, nullable)
        for name, formula, unit, nullable in [
            ("stockout_valid_days", "Known flag observations", "days", False),
            ("stockout_missing_days", "Window width minus known days", "days", False),
            ("stockout_eligible_hours", "16 times known days", "hours", False),
            (
                "stockout_fraction",
                "Flagged hours divided by eligible hours",
                "fraction",
                True,
            ),
            (
                "unflagged_day_fraction",
                "Zero-flag days divided by known days",
                "fraction",
                True,
            ),
        ]:
            add(f"{name}_{w}", "stockout", [STOCK], formula, unit, w, nullable)
    for name, unit in [("hours", "hours"), ("fraction", "fraction")]:
        add(
            f"stockout_{name}_lag_1",
            "stockout",
            [STOCK],
            "Previous day flagged hours" + (" / 16" if unit == "fraction" else ""),
            unit,
            1,
        )
    for name in CONTEXT:
        for suffix, formula, w in [
            ("lag_1", "Exact previous day", 1),
            ("lag_1_missing", "Previous measurement unavailable", 1),
            ("mean_7", "Mean over known measurements", 7),
        ]:
            flag = suffix.endswith("missing")
            add(
                f"{name}_{suffix}",
                "promotion/calendar" if name in CONTEXT[:3] else "weather",
                [name],
                formula,
                "indicator" if flag else "publisher scale",
                w,
                not flag,
            )
    for level, key in [("store", KEY[0]), ("product", KEY[1]), ("category", CATEGORY)]:
        for stat in ("mean", "count"):
            add(
                f"{level}_{stat}_7",
                "pooled",
                [key, SALE],
                "Equal weight per known series-day, membership as observed",
                "normalized sales" if stat == "mean" else "series-days",
                7,
                stat == "mean",
            )
    for name in ("month", "day_of_month", "weekday", "weekend"):
        add(
            name,
            "A",
            ["target_date"],
            "Local calendar; Monday=0, weekend=Saturday/Sunday",
            "calendar",
            0,
            False,
        )
    return rows
