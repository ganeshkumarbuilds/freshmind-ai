from datetime import date, timedelta

import pandas as pd
import pytest

from freshmind.features.history import CONTEXT, History


def day(values):
    frame = pd.DataFrame(
        values,
        columns=[
            "store_id",
            "product_id",
            "observed_sales_window",
            "stockout_hours_window",
            "first_category_id",
        ],
    )
    for name in CONTEXT:
        frame[name] = 1.25
    return frame.set_index(["store_id", "product_id"])


def test_as_of_gaps_pools_and_origin_membership():
    h = History()
    start = date(2024, 3, 28)
    h.observe(start, day([(2, 1, 6, 8, 2), (1, 1, 0, 0, 2)]))
    first = h.predict(start + timedelta(days=1))
    assert first.loc[(1, 1), "sales_lag_1"] == 0
    assert first.loc[(1, 1), "product_mean_7"] == 3
    assert first.loc[(2, 1), "stockout_fraction_7"] == 0.5
    assert first.loc[(1, 1), "discount_lag_1"] == 1.25
    assert pd.isna(first.loc[(1, 1), "sales_sd_7"])
    h.observe(start + timedelta(days=2), day([(1, 1, 4, 16, 2), (3, 2, 2, 0, 2)]))
    result = h.predict(start + timedelta(days=3))
    row = result.loc[(1, 1)]
    assert row.sales_mean_7 == 2 and row.sales_sd_7 == pytest.approx(8**0.5)
    assert row.sales_missing_days_7 == 5 and row.stockout_eligible_hours_7 == 32
    assert row.category_mean_7 == 3 and row.category_count_7 == 4
    assert pd.isna(result.loc[(2, 1), "sales_lag_1"])
    assert (3, 2) not in first.index
    with pytest.raises(ValueError):
        h.predict(start)
    assert h.predict(start + timedelta(days=7)).loc[(2, 1), "sales_lag_7"] == 6
    assert h.predict(start + timedelta(days=14)).loc[(2, 1), "sales_lag_14"] == 6


def test_missing_measurement_unknown_group_and_expired_history():
    h = History()
    start = date(2024, 3, 28)
    frame = day([(1, 2, 0, 0, None)])
    frame["discount"] = float("nan")
    h.observe(start, frame)
    with pytest.raises(ValueError, match="chronologically"):
        h.observe(start, frame)
    row = h.predict(start + timedelta(days=1)).iloc[0]
    assert row.discount_lag_1_missing and pd.isna(row.discount_mean_7)
    assert row.category_count_7 == 0 and pd.isna(row.category_mean_7)
    assert row.sales_mean_28 == 0 and row.stockout_fraction_28 == 0
    late = h.predict(start + timedelta(days=29)).iloc[0]
    assert late.stockout_eligible_hours_28 == late.product_count_7 == 0
    assert pd.isna(late.stockout_fraction_28) and pd.isna(late.sales_mean_28)
