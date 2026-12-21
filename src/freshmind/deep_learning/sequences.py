"""Lazy causal calendar-aligned sequences from compact daily arrays."""

import numpy as np
import pandas as pd

START = pd.Timestamp("2024-03-28")


def fit_scale(values, cutoff, members):
    if not 1 <= cutoff < len(values):
        raise ValueError("Invalid training cutoff")
    selected = values[: cutoff + 1, members]
    if not np.isfinite(selected).all() or (selected < 0).any():
        raise ValueError("Invalid training history")
    return max(float(np.log1p(selected).mean(dtype=np.float64)), 0.1)


def batch(values, days, members, scale, lookback=28):
    days = np.asarray(days, dtype=int)
    members = np.asarray(members, dtype=int)
    if (
        days.shape != members.shape
        or (days < 1).any()
        or (days > len(values)).any()
        or (members < 0).any()
        or (members >= values.shape[1]).any()
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Invalid sequence request")
    offsets = days[:, None] - np.arange(lookback, 0, -1)
    actual = values[np.maximum(offsets, 0), members[:, None]]
    available = (offsets >= 0) & np.isfinite(actual)
    if (actual[available] < 0).any():
        raise ValueError("Negative historical observation")
    normalized = np.log1p(np.where(available, actual, 0)) / scale
    sequence = np.stack([normalized, available], axis=-1).astype(np.float32)
    dates = START + pd.to_timedelta(days, unit="D")
    calendar = np.stack(
        [dates.month / 12, dates.day / 31, dates.dayofweek / 6, dates.dayofweek >= 5],
        axis=1,
    ).astype(np.float32)
    return sequence, calendar


def batches(days, members, size, rng=None):
    count = days * len(members)
    order = np.arange(count)
    if rng is not None:
        rng.shuffle(order)
    for start in range(0, count, size):
        indices = order[start : start + size]
        yield indices // len(members) + 1, members[indices % len(members)]
