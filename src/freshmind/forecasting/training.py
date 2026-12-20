"""Chronological row selection and bounded training utilities."""

from datetime import date, timedelta

import numpy as np

FEATURE_START = date(2024, 3, 29)


def date_range(start, end):
    """Return inclusive ISO dates after validating their order."""
    first = date.fromisoformat(start)
    last = date.fromisoformat(end)
    if last < first:
        raise ValueError("Training date range ends before it starts")
    return tuple(
        (first + timedelta(days=offset)).isoformat()
        for offset in range((last - first).days + 1)
    )


def date_slice(target_date, series_count):
    """Map one complete target day to its day-major matrix slice."""
    target = date.fromisoformat(target_date)
    offset = (target - FEATURE_START).days
    if offset < 0 or series_count < 1:
        raise ValueError("Invalid feature date or series count")
    start = offset * series_count
    return slice(start, start + series_count)


def row_slice(start_date, end_date, series_count):
    """Map a chronological inclusive date interval to matrix row positions."""
    dates = date_range(start_date, end_date)
    first = date_slice(dates[0], series_count).start
    last = date_slice(dates[-1], series_count).stop
    return slice(first, last)


def bounded_random_forest_rows(features, labels, series_count, maximum_rows):
    """Keep every series on evenly spaced dates when a forest needs a cap."""
    if (
        features.ndim != 2
        or labels.ndim != 1
        or len(features) != len(labels)
        or series_count < 1
        or len(features) % series_count
        or maximum_rows < series_count
    ):
        raise ValueError("Random-forest training rows are not complete daily panels")
    if len(features) <= maximum_rows:
        return features, labels
    day_count = len(features) // series_count
    keep_days = max(1, maximum_rows // series_count)
    offsets = np.unique(np.linspace(0, day_count - 1, keep_days, dtype=int))
    selected = np.concatenate(
        [np.arange(day * series_count, (day + 1) * series_count) for day in offsets]
    )
    return features[selected], labels[selected]


def resource_training_days(model, rows, cols, series_count, resident, limit):
    """Largest whole-day training count allowed by the current fit projection."""
    from freshmind.forecasting.fit_worker import projected_fit_bytes

    days = rows // series_count
    for count in range(days, 0, -1):
        if (
            projected_fit_bytes(model, count * series_count, cols, resident)
            <= limit * 0.9
        ):
            return count
    raise RuntimeError(
        f"No complete training day fits the resource projection for {model}"
    )
