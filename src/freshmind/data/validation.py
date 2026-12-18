"""Projected evaluation reads and bounded full-training integrity checks."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .calendar import Calendar, observe, summary
from .calendar import compare_splits as compare_splits
from .schema import IDS, KEYS, SCHEMA, WEATHER, check_schema

ATOL, RTOL = 1e-6, 1e-6
WARNING_RULES = {"discount_range", "missing_weather"}
ISSUES = (
    "invalid_identifier",
    "invalid_date",
    "negative_sales",
    "nonfinite",
    "sales_length",
    "status_length",
    "stock_indicator",
    "stock_count",
    "count_mismatch",
    "sales_mismatch",
    "binary_flag",
    "missing_hourly",
    "discount_range",
    "missing_required",
    "missing_weather",
)


def matrix(column: pa.Array) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand one 24-slot field in this batch. Malformed rows stay unscored."""
    lengths = pc.list_value_length(column).to_numpy(zero_copy_only=False)
    good = lengths == 24
    flat = pc.list_flatten(column if good.all() else pc.filter(column, pa.array(good)))
    values = flat.to_numpy(zero_copy_only=False).reshape(-1, 24)
    missing = np.zeros(len(column), dtype=np.int64)
    if flat.null_count:
        missing[good] = (
            flat.is_null().to_numpy(zero_copy_only=False).reshape(-1, 24).sum(axis=1)
        )
    if good.all():
        return values, good, missing
    expanded = np.full((len(column), 24), np.nan)
    expanded[good] = values
    return expanded, good, missing


def audit_batch(
    b: pa.RecordBatch, counts: Counter, issues: Counter, missing: Counter, maxima: dict
) -> np.ndarray:
    """Count affected rows per rule. Hour counts always name their window."""
    data = {
        k: b[k].to_numpy(zero_copy_only=False)
        for k in (
            *IDS,
            *WEATHER,
            "discount",
            "sale_amount",
            "stock_hour6_22_cnt",
            "holiday_flag",
            "activity_flag",
        )
    }
    nulls = {k: b[k].is_null().to_numpy(zero_copy_only=False) for k in SCHEMA.names}
    missing.update({k: b[k].null_count for k in SCHEMA.names})
    sales, sales_ok, sales_nulls = matrix(b["hours_sale"])
    stock, stock_ok, stock_nulls = matrix(b["hours_stock_status"])
    finite_hours = np.isfinite(sales)
    binary_hours = (stock == 0) | (stock == 1)
    window = slice(6, 22)
    sw, flags = sales[:, window], stock[:, window]
    valid_s = sales_ok & finite_hours.all(axis=1)
    valid_f = stock_ok & binary_hours.all(axis=1)
    daily = data["sale_amount"]
    cnt = data["stock_hour6_22_cnt"]
    finite_daily = np.isfinite(daily)
    window_count = (flags == 1).sum(axis=1)
    daily_sum = np.sum(sales, axis=1)
    comparable = valid_s & finite_daily
    checks = {
        "invalid_identifier": np.logical_or.reduce(
            [nulls[k] | (data[k] < 0) for k in IDS]
        ),
        "missing_required": np.logical_or.reduce(
            [v for k, v in nulls.items() if k not in WEATHER]
        ),
        "missing_weather": np.logical_or.reduce([nulls[k] for k in WEATHER]),
        "sales_length": ~sales_ok,
        "status_length": ~stock_ok,
        "missing_hourly": (sales_nulls + stock_nulls > 0)
        | nulls["hours_sale"]
        | nulls["hours_stock_status"],
        "nonfinite": np.logical_or.reduce(
            [~np.isfinite(v) & ~nulls[k] for k, v in data.items()]
        )
        | (sales_ok & ((~finite_hours).sum(axis=1) > sales_nulls)),
        "negative_sales": (daily < 0) | (sales < 0).any(axis=1),
        "stock_indicator": stock_ok & ((~binary_hours).sum(axis=1) > stock_nulls),
        "stock_count": ~nulls["stock_hour6_22_cnt"] & ((cnt < 0) | (cnt > 16)),
        "count_mismatch": valid_f & np.isfinite(cnt) & (window_count != cnt),
        "sales_mismatch": comparable
        & ~np.isclose(daily_sum, daily, rtol=RTOL, atol=ATOL),
        "binary_flag": np.logical_or.reduce(
            [
                ~nulls[k] & ~np.isin(data[k], [0, 1])
                for k in ("holiday_flag", "activity_flag")
            ]
        ),
        "discount_range": (data["discount"] < 0) | (data["discount"] > 1),
    }
    issues.update({k: int(v.sum()) for k, v in checks.items()})
    residual = np.abs(daily_sum[comparable] - daily[comparable])
    maxima["max_abs_sales_difference"] = max(
        maxima["max_abs_sales_difference"], float(residual.max(initial=0))
    )
    valid_window = valid_f & (sales_ok & np.isfinite(sw).all(axis=1))
    counts.update(
        {
            "rows": b.num_rows,
            "sales_comparable_rows": int(comparable.sum()),
            "stock_comparable_rows": int((valid_f & np.isfinite(cnt)).sum()),
            "positive_flagged_hours": int(
                ((sw[valid_window] > 0) & (flags[valid_window] == 1)).sum()
            ),
            "zero_unflagged_hours": int(
                ((sw[valid_window] == 0) & (flags[valid_window] == 0)).sum()
            ),
            "missing_sale_elements": int(sales_nulls.sum()),
            "missing_status_elements": int(stock_nulls.sum()),
            "discount_below_zero": int((data["discount"] < 0).sum()),
            "discount_above_one": int((data["discount"] > 1).sum()),
            "positive_flagged_hours_24h": int(((sales > 0) & (stock == 1)).sum()),
            "zero_unflagged_hours_24h": int(((sales == 0) & (stock == 0)).sum()),
            "fully_stocked_days": int((valid_f & (window_count == 0)).sum()),
            "partially_stocked_days": int(
                (valid_f & (window_count > 0) & (window_count < 16)).sum()
            ),
            "fully_flagged_days": int((valid_f & (window_count == 16)).sum()),
            "window_sales": float(sw[sales_ok & np.isfinite(sw).all(axis=1)].sum()),
        }
    )
    # Eligibility for the structural development sample is stricter than shape alone.
    return np.logical_or.reduce(
        [v for k, v in checks.items() if k not in WARNING_RULES]
    )


def audit_train(path: Path, batch_size: int) -> tuple[dict, Calendar]:
    calendar: Calendar = {}
    counts, issues, missing = Counter(), Counter(dict.fromkeys(ISSUES, 0)), Counter()
    maxima = {"max_abs_sales_difference": 0.0}
    mappings = defaultdict(set)
    cities = set()
    with pq.ParquetFile(path) as file:
        check_schema(file.schema_arrow)
        for batch in file.iter_batches(
            batch_size=batch_size, columns=SCHEMA.names, use_threads=False
        ):
            invalid = audit_batch(batch, counts, issues, missing, maxima)
            observe(batch, calendar, counts, invalid)
            cities.update(
                n for n in pc.unique(batch["city_id"]).to_pylist() if n is not None
            )
            # Keep only distinct merchandising paths, never all source rows.
            hierarchy = ["product_id", *IDS[2:6]]
            paths = set(zip(*(batch[k].to_pylist() for k in hierarchy), strict=True))
            for product, *categories in paths:
                if product is not None and None not in categories:
                    mappings[product].add(tuple(categories))
    issues["invalid_date"] = counts["invalid_date"]
    hierarchy_parents = [defaultdict(set) for _ in range(3)]
    for paths in mappings.values():
        for categories in paths:
            for i, parents in enumerate(hierarchy_parents):
                parents[categories[i + 1]].add(categories[i])
    result = {
        **counts,
        **summary(calendar, counts),
        **maxima,
        "cities": len(cities),
        "checks": dict(issues),
        "missing": dict(missing),
        "products_multiple_category_paths": sum(len(v) > 1 for v in mappings.values()),
        "category_codes_multiple_parents": [
            sum(len(v) > 1 for v in parents.values()) for parents in hierarchy_parents
        ],
    }
    return result, calendar


def audit_eval(file: pq.ParquetFile, batch_size: int) -> tuple[dict, Calendar]:
    """Never request a sales, stock, weather or promotional evaluation column."""
    counts = Counter()
    calendar: Calendar = {}
    for batch in file.iter_batches(
        batch_size=batch_size, columns=KEYS, use_threads=False
    ):
        counts["rows"] += batch.num_rows
        observe(batch, calendar, counts)
    return summary(calendar, counts), calendar
