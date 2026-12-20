import numpy as np
import pytest

from freshmind.forecasting.training import (
    FEATURE_START,
    bounded_random_forest_rows,
    date_range,
    date_slice,
    resource_training_days,
    row_slice,
)


def test_resource_training_days_distinguishes_model_families():
    a = resource_training_days(
        "ridge", 2_050_000, 57, 50_000, 300_000_000, 2_500_000_000
    )
    b = resource_training_days(
        "hist_gradient_boosting", 2_050_000, 57, 50_000, 300_000_000, 2_500_000_000
    )
    assert a == 41 and 0 < b < a
    with pytest.raises(RuntimeError, match="No complete"):
        resource_training_days(
            "ridge", 50_000, 57, 50_000, 2_400_000_000, 2_500_000_000
        )


def test_date_ranges_and_day_major_slices_are_inclusive():
    assert date_range("2024-03-29", "2024-03-31") == (
        "2024-03-29",
        "2024-03-30",
        "2024-03-31",
    )
    assert date_slice("2024-03-30", 3) == slice(3, 6)
    assert row_slice("2024-03-30", "2024-03-31", 3) == slice(3, 9)


def test_invalid_training_dates_and_membership_are_rejected():
    with pytest.raises(ValueError, match="ends before"):
        date_range("2024-04-02", "2024-04-01")
    with pytest.raises(ValueError, match="Invalid feature date"):
        date_slice((FEATURE_START.replace(day=28)).isoformat(), 3)
    with pytest.raises(ValueError, match="complete daily panels"):
        bounded_random_forest_rows(
            np.ones((5, 2)), np.ones(5), series_count=2, maximum_rows=4
        )
    with pytest.raises(ValueError, match="complete daily panels"):
        bounded_random_forest_rows(
            np.ones((6, 2)), np.ones(6), series_count=2, maximum_rows=1
        )


def test_random_forest_subsampling_keeps_every_series_on_even_dates():
    features = np.array(
        [[day, series] for day in range(6) for series in range(2)], dtype=float
    )
    labels = np.arange(12, dtype=float)

    selected_x, selected_y = bounded_random_forest_rows(
        features, labels, series_count=2, maximum_rows=6
    )

    np.testing.assert_array_equal(selected_y, [0, 1, 4, 5, 10, 11])
    np.testing.assert_array_equal(selected_x, features[[0, 1, 4, 5, 10, 11]])
    selected_x, selected_y = bounded_random_forest_rows(
        features, labels, series_count=2, maximum_rows=4
    )
    np.testing.assert_array_equal(selected_y, [0, 1, 10, 11])
    assert len(selected_x) == 4
    assert selected_x[0, 0] == selected_x[1, 0]
    assert selected_x[2, 0] == selected_x[3, 0]
