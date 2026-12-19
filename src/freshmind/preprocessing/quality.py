"""Compact duplicate-key preflight and aggregate quality metrics."""

from collections.abc import Iterable
from datetime import date


def duplicate_business_keys(
    batches: Iterable[Iterable[dict]],
) -> set[tuple[int, int, str]]:
    """Return every duplicated store-product-date key, independent of batch order."""
    counts: dict[tuple[int, int, str], int] = {}
    for batch in batches:
        for row in batch:
            store, product, text = (
                row.get("store_id"),
                row.get("product_id"),
                row.get("dt"),
            )
            if (
                isinstance(store, int)
                and isinstance(product, int)
                and store >= 0
                and product >= 0
                and isinstance(text, str)
            ):
                try:
                    if date.fromisoformat(text).isoformat() != text:
                        continue
                except ValueError:
                    continue
                key = (store, product, text)
                counts[key] = counts.get(key, 0) + 1
    return {key for key, count in counts.items() if count > 1}
