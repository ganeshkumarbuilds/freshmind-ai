"""Next-day features from completed local days, with a bounded observation cache."""

from datetime import timedelta

import numpy as np
import pandas as pd

KEY = ["store_id", "product_id"]
SALE = "observed_sales_window"
STOCK = "stockout_hours_window"
CATEGORY = "first_category_id"
CONTEXT = (
    "discount",
    "activity_flag",
    "holiday_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
)


class History:
    def __init__(self):
        self.days = {}
        self.catalog = pd.Series(
            dtype="float64", index=pd.MultiIndex.from_arrays([[], []], names=KEY)
        )
        self.latest = self.catalog.astype("datetime64[ns]")
        self.origin = None

    def observe(self, when, frame):
        if self.origin is not None and when <= self.origin:
            raise ValueError("Observations must advance chronologically")
        if not frame.index.is_unique or frame.index.names != KEY:
            raise ValueError("Expected unique series keys")
        frame = frame.sort_index()
        index = self.catalog.index.union(frame.index)
        self.catalog = self.catalog.reindex(index)
        self.catalog.loc[frame.index] = frame[CATEGORY].astype("float64")
        self.latest = self.latest.reindex(index)
        self.latest.loc[frame.index] = pd.Timestamp(when)
        self.days = {d: f for d, f in self.days.items() if (when - d).days < 28}
        self.days[when] = frame
        self.origin = when

    def predict(self, target, history_column=SALE):
        if self.origin is None or target <= self.origin:
            raise ValueError("Forecast date must follow accepted history")
        index = self.catalog.index
        columns = {}
        frames = [self.days.get(target - timedelta(days=k)) for k in range(1, 29)]

        def matrix(name, width):
            return np.stack(
                [
                    np.full(len(index), np.nan)
                    if f is None
                    else f[name].reindex(index).to_numpy(dtype=float)
                    for f in frames[:width]
                ]
            )

        def average(total, count):
            return np.divide(
                total, count, out=np.full(len(index), np.nan), where=count > 0
            )

        sales = matrix(history_column, 28)
        stock = matrix(STOCK, 28)
        for k in (1, 7, 14):
            columns[f"sales_lag_{k}"] = sales[k - 1]
            columns[f"sales_lag_{k}_missing"] = np.isnan(sales[k - 1])
        for w in (7, 28):
            values = sales[:w]
            n = np.isfinite(values).sum(axis=0)
            mean = average(np.nansum(values, axis=0), n)
            columns[f"sales_mean_{w}"] = mean
            columns[f"sales_sd_{w}"] = np.sqrt(
                average(np.nansum((values - mean) ** 2, axis=0), n - 1)
            )
            columns[f"sales_count_{w}"] = n
            columns[f"sales_missing_days_{w}"] = w - n
            flags = stock[:w]
            valid = np.isfinite(flags).sum(axis=0)
            columns[f"stockout_valid_days_{w}"] = valid
            columns[f"stockout_missing_days_{w}"] = w - valid
            columns[f"stockout_eligible_hours_{w}"] = valid * 16
            columns[f"stockout_fraction_{w}"] = average(
                np.nansum(flags, axis=0), valid * 16
            )
            columns[f"unflagged_day_fraction_{w}"] = average(
                (flags == 0).sum(axis=0), valid
            )
        columns["stockout_hours_lag_1"] = stock[0]
        columns["stockout_fraction_lag_1"] = stock[0] / 16
        for name in CONTEXT:
            values = matrix(name, 7)
            columns[f"{name}_lag_1"] = values[0]
            columns[f"{name}_lag_1_missing"] = np.isnan(values[0])
            columns[f"{name}_mean_7"] = average(
                np.nansum(values, axis=0), np.isfinite(values).sum(axis=0)
            )
        for level, key in (
            ("product", "product_id"),
            ("store", "store_id"),
            ("category", CATEGORY),
        ):
            pieces = [
                f.groupby(key)[history_column].agg(["sum", "count"])
                for f in frames[:7]
                if f is not None
            ]
            keys = self.catalog if key == CATEGORY else index.get_level_values(key)
            counts = np.zeros(len(index))
            totals = counts.copy()
            if pieces:
                pool = pd.concat(pieces).groupby(level=0).sum().reindex(keys)
                counts = pool["count"].fillna(0).to_numpy()
                totals = pool["sum"].fillna(0).to_numpy()
            columns[f"{level}_count_7"] = counts.astype("int64")
            columns[f"{level}_mean_7"] = average(totals, counts)
        columns.update(
            weekday=target.weekday(),
            weekend=target.weekday() >= 5,
            month=target.month,
            day_of_month=target.day,
        )
        return pd.DataFrame(columns, index=index)
