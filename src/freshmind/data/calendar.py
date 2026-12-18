"""Compact cross-batch business-key tracking using one bit per observed date."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache

import numpy as np
import pyarrow as pa

from .schema import KEYS


@dataclass(slots=True)
class Series:
    days: dict[int, int] = field(default_factory=dict)
    first: int = date.max.toordinal()
    last: int = 0
    previous: int = 0
    distinct: int = 0
    eligible: bool = True


Calendar = dict[tuple[int, int], Series]


@lru_cache(maxsize=512)
def ordinal(text: str | None) -> int:
    try:
        day = date.fromisoformat(text)
    except (TypeError, ValueError):
        return 0
    return day.toordinal() if day.isoformat() == text else 0


def observe(
    batch: pa.RecordBatch,
    calendar: Calendar,
    counts: Counter,
    invalid: np.ndarray | None = None,
) -> None:
    """Count duplicate dates and reversals within each series, including across batches."""
    stores, products, dates = (batch[name].to_pylist() for name in KEYS)
    for i, (store, product, text) in enumerate(
        zip(stores, products, dates, strict=True)
    ):
        day = ordinal(text)
        if not day:
            counts["invalid_date"] += 1
        if store is None or product is None or min(store, product) < 0:
            counts["invalid_key_id"] += 1
            continue
        key = store, product
        entry = calendar.get(key)
        if entry is None:
            entry = calendar[key] = Series()
        if not day or (invalid is not None and invalid[i]):
            entry.eligible = False
        if not day:
            continue
        block, bit = divmod(day, 64)
        mask = 1 << bit
        seen = entry.days.get(block, 0)
        if seen & mask:
            counts["duplicates"] += 1
            entry.eligible = False
        else:
            entry.days[block] = seen | mask
            entry.distinct += 1
        if day < entry.previous:
            counts["out_of_order"] += 1
        entry.first = min(entry.first, day)
        entry.last = max(entry.last, day)
        entry.previous = day


def boundaries(calendar: Calendar) -> tuple[int, int]:
    valid = [entry for entry in calendar.values() if entry.distinct]
    return (
        (min(e.first for e in valid), max(e.last for e in valid)) if valid else (0, 0)
    )


def summary(calendar: Calendar, counts: Counter) -> dict:
    first, last = boundaries(calendar)
    return {
        "stores": len({k[0] for k in calendar}),
        "products": len({k[1] for k in calendar}),
        "series": len(calendar),
        "rows": counts["rows"],
        "start": date.fromordinal(first).isoformat() if first else None,
        "end": date.fromordinal(last).isoformat() if last else None,
        "duplicates": counts["duplicates"],
        "out_of_order": counts["out_of_order"],
        "invalid_key_id": counts["invalid_key_id"],
        "invalid_date": counts["invalid_date"],
        "internal_gap_days": sum(
            e.last - e.first + 1 - e.distinct for e in calendar.values() if e.distinct
        ),
        "missing_panel_days": sum(
            last - first + 1 - e.distinct for e in calendar.values()
        )
        if first
        else 0,
    }


def compare_splits(train: Calendar, evaluation: Calendar) -> dict:
    """Check full date-key overlap independently of shared series membership."""
    shared = train.keys() & evaluation.keys()
    overlaps = sum(
        (bits & train[key].days.get(block, 0)).bit_count()
        for key in shared
        for block, bits in evaluation[key].days.items()
    )
    _, last = boundaries(train)
    first, _ = boundaries(evaluation)
    ordered = bool(last and first and last < first)
    return {
        "shared_series": len(shared),
        "train_only": len(train) - len(shared),
        "eval_only": len(evaluation) - len(shared),
        "overlapping_keys": overlaps,
        "strictly_later": ordered,
        "suitable": ordered
        and not overlaps
        and bool(shared)
        and len(shared) == len(evaluation),
    }
