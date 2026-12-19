"""Pure transformations from validated source rows to daily and hourly records."""

import math
from datetime import date

from .rules import WINDOW
from .schema import POLICY_VERSION, SCHEMA_VERSION


def build_daily_record(
    row: dict, source_revision: str, source_sha256: str = ""
) -> dict:
    """Build a completed-day summary while retaining observed sales unchanged."""
    sales = row["hours_sale"]
    stock = row["hours_stock_status"]
    window_sales = sales[WINDOW]
    window_stock = stock[WINDOW]
    flagged = sum(window_stock)
    unflagged = len(window_stock) - flagged
    warnings = set()
    missing = []

    for name in (
        "discount",
        "holiday_flag",
        "activity_flag",
        "precpt",
        "avg_temperature",
        "avg_humidity",
        "avg_wind_level",
    ):
        value = row[name]
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            missing.append(name)
    if missing:
        warnings.add("MISSING_CONTEXT")
    discount = row["discount"]
    if (
        discount is not None
        and math.isfinite(float(discount))
        and (discount < 0 or discount > 1)
    ):
        warnings.add("UNUSUAL_DISCOUNT_FACTOR")
    if any(
        window_sales[index] > 0 and window_stock[index] == 1
        for index in range(len(window_sales))
    ):
        warnings.add("FLAGGED_HOUR_WITH_POSITIVE_SALES")

    fields = {
        name: row[name]
        for name in (
            "city_id",
            "store_id",
            "management_group_id",
            "first_category_id",
            "second_category_id",
            "third_category_id",
            "product_id",
        )
    }
    fields.update(
        {
            "local_date": date.fromisoformat(row["dt"]),
            "source_sale_amount_24h": row["sale_amount"],
            "observed_sales_24h": sum(sales),
            "observed_sales_window": sum(window_sales),
            "stockout_hours_publisher": row["stock_hour6_22_cnt"],
            "stockout_hours_window": flagged,
            "unflagged_hours_window": unflagged,
            "stockout_fraction_window": flagged / 16,
            "has_stockout": flagged > 0,
            "stockout_state": (
                "none" if flagged == 0 else "full" if flagged == 16 else "partial"
            ),
            "fully_unflagged_window": flagged == 0,
            "fully_flagged_window": flagged == 16,
            "observed_sales_zero": sum(window_sales) == 0,
            "positive_sales_flagged_hours": sum(
                sales[hour] > 0 and stock[hour] == 1 for hour in range(6, 22)
            ),
            "zero_sales_unflagged_hours": sum(
                sales[hour] == 0 and stock[hour] == 0 for hour in range(6, 22)
            ),
            "discount": _context_value(discount),
            "holiday_flag": _context_value(row["holiday_flag"]),
            "activity_flag": _context_value(row["activity_flag"]),
            "precpt": _context_value(row["precpt"]),
            "avg_temperature": _context_value(row["avg_temperature"]),
            "avg_humidity": _context_value(row["avg_humidity"]),
            "avg_wind_level": _context_value(row["avg_wind_level"]),
            "missing_context": bool(missing),
            "missing_context_fields": sorted(missing),
            "warning_codes": sorted(warnings),
            "source_revision": source_revision,
            "source_sha256": source_sha256,
            "schema_version": SCHEMA_VERSION,
            "policy_version": POLICY_VERSION,
        }
    )
    return fields


def _context_value(value: object) -> object:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return value


def expand_hourly(row: dict) -> list[dict]:
    """Expand only the 16 observed selling-window hours in chronological order."""
    return [
        {
            "store_id": row["store_id"],
            "product_id": row["product_id"],
            "local_date": date.fromisoformat(row["dt"]),
            "hour": hour,
            "observed_sales": row["hours_sale"][hour],
            "is_stockout": row["hours_stock_status"][hour],
        }
        for hour in range(6, 22)
    ]
