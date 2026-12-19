"""Row-level structural checks and advisory quality classifications."""

import math
from dataclasses import dataclass
from datetime import date
from numbers import Integral, Real

from freshmind.data.schema import IDS, WEATHER
from freshmind.data.schema import SCHEMA as RAW_SCHEMA

WINDOW = slice(6, 22)
WINDOW_HOURS = 16
ATOL = 1e-6
RTOL = 1e-6


@dataclass(frozen=True)
class Classification:
    reject_codes: tuple[str, ...]
    warning_codes: tuple[str, ...]
    missing_context_fields: tuple[str, ...]


def _finite_number(value: object) -> bool:
    return isinstance(value, Real) and math.isfinite(float(value))


def _valid_date(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def classify_record(row: dict) -> Classification:
    """Classify a raw observation without modifying its values."""
    reject: set[str] = set()
    warnings: set[str] = set()
    missing_context: list[str] = []
    if set(RAW_SCHEMA.names) - row.keys():
        return Classification(("MISSING_REQUIRED_COLUMN",), (), ())

    if any(not isinstance(row.get(name), Integral) or row[name] < 0 for name in IDS):
        reject.add("INVALID_IDENTIFIER")

    if not _valid_date(row.get("dt")):
        reject.add("INVALID_DATE")

    daily = row.get("sale_amount")
    if daily is None:
        reject.add("MISSING_SALES")
    elif not _finite_number(daily):
        reject.add("NONFINITE_SALES")
    elif daily < 0:
        reject.add("NEGATIVE_SALES")

    sales = row.get("hours_sale")
    statuses = row.get("hours_stock_status")
    sales_valid = isinstance(sales, (list, tuple)) and len(sales) == 24
    statuses_valid = isinstance(statuses, (list, tuple)) and len(statuses) == 24
    if not sales_valid or not statuses_valid:
        reject.add("MALFORMED_HOURLY_ARRAY")

    sales_complete = sales_valid
    statuses_complete = statuses_valid
    if sales_valid:
        if any(value is None for value in sales):
            reject.add("MISSING_HOURLY_VALUE")
            sales_complete = False
        elif any(not _finite_number(value) for value in sales):
            reject.add("NONFINITE_SALES")
            sales_complete = False
        elif any(value < 0 for value in sales):
            reject.add("NEGATIVE_SALES")
        if sales_complete and any(value < 0 for value in sales):
            sales_complete = False

    if statuses_valid:
        if any(value is None for value in statuses):
            reject.add("MISSING_HOURLY_VALUE")
            statuses_complete = False
        elif any(
            not isinstance(value, Integral) or value not in (0, 1) for value in statuses
        ):
            reject.add("INVALID_STOCKOUT_FLAG")
            statuses_complete = False

    stock_count = row.get("stock_hour6_22_cnt")
    if stock_count is None:
        reject.add("MISSING_STOCKOUT_COUNT")
    elif not isinstance(stock_count, Integral) or not 0 <= stock_count <= WINDOW_HOURS:
        reject.add("INVALID_STOCKOUT_COUNT")
    elif statuses_complete and sum(statuses[WINDOW]) != stock_count:
        reject.add("STOCKOUT_COUNT_MISMATCH")

    if (
        sales_complete
        and daily is not None
        and _finite_number(daily)
        and not math.isclose(
            math.fsum(float(value) for value in sales),
            float(daily),
            rel_tol=RTOL,
            abs_tol=ATOL,
        )
    ):
        reject.add("SALES_TOTAL_MISMATCH")

    for name in ("holiday_flag", "activity_flag"):
        value = row.get(name)
        if value is not None and (
            not isinstance(value, Integral) or value not in (0, 1)
        ):
            reject.add("INVALID_CONTEXT_FLAG")
        elif value is None:
            missing_context.append(name)

    for name in ("discount", *WEATHER):
        value = row.get(name)
        if name == "discount" and value is not None and not _finite_number(value):
            reject.add("NONFINITE_VALUE")
        elif value is None or (
            name in WEATHER and isinstance(value, Real) and not math.isfinite(value)
        ):
            missing_context.append(name)
        elif not _finite_number(value):
            reject.add("INVALID_CONTEXT_VALUE")
        elif name == "discount" and (value < 0 or value > 1):
            warnings.add("UNUSUAL_DISCOUNT_FACTOR")

    if missing_context:
        warnings.add("MISSING_CONTEXT")
    if (
        sales_complete
        and statuses_complete
        and any(sales[hour] > 0 and statuses[hour] == 1 for hour in range(6, 22))
    ):
        warnings.add("FLAGGED_HOUR_WITH_POSITIVE_SALES")

    return Classification(
        tuple(sorted(reject)),
        tuple(sorted(warnings)),
        tuple(sorted(missing_context)),
    )
