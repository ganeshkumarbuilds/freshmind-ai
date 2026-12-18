"""Select complete training series without expanding or sampling individual hours."""

import hashlib
import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .acquisition import sha256, temporary_target, write_json
from .calendar import Calendar, boundaries
from .schema import IDS


def select_series(calendar: Calendar, count: int, seed: int) -> list[tuple[int, int]]:
    first, last = boundaries(calendar)
    complete = [
        key
        for key, e in calendar.items()
        if e.eligible
        and first
        and e.distinct == last - first + 1
        and e.first == first
        and e.last == last
    ]
    if count < 1 or len(complete) < count:
        raise ValueError(f"Requested {count} complete series, found {len(complete)}")

    def rank(key: tuple[int, int]) -> tuple[bytes, tuple[int, int]]:
        return hashlib.sha256(f"{seed}:{key[0]}:{key[1]}".encode("ascii")).digest(), key

    return sorted(complete, key=rank)[:count]


def write_sample(
    train: Path,
    directory: Path,
    selected: list[tuple[int, int]],
    batch_size: int,
    provenance: dict,
) -> dict:
    """Publish compressed training rows after verifying every member's exact date set."""
    if train.name != "train.parquet" or sha256(train) != provenance["source_sha256"]:
        raise ValueError("Sample requires the verified training file")
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Invalid sample membership")
    members = set(selected)
    seen = {key: set() for key in members}
    directory.mkdir(parents=True, exist_ok=True)
    with (
        temporary_target(directory / "sample.parquet") as tmp,
        pq.ParquetFile(train) as source,
    ):
        with pq.ParquetWriter(tmp, source.schema_arrow, compression="zstd") as writer:
            for batch in source.iter_batches(batch_size=batch_size, use_threads=False):
                pairs = zip(
                    batch["store_id"].to_pylist(),
                    batch["product_id"].to_pylist(),
                    strict=True,
                )
                keep = np.fromiter(
                    (key in members for key in pairs), bool, count=batch.num_rows
                )
                if not keep.any():
                    continue
                subset = batch.filter(pa.array(keep))
                for row in subset.to_pylist():
                    key = row["store_id"], row["product_id"]
                    day = row["dt"]
                    if (
                        day in seen[key]
                        or any(row[k] is None or row[k] < 0 for k in IDS)
                        or any(
                            row[k] is None or len(row[k]) != 24
                            for k in ("hours_sale", "hours_stock_status")
                        )
                    ):
                        raise ValueError("Invalid sample row")
                    seen[key].add(day)
                writer.write_batch(subset)
        first = date.fromisoformat(provenance["start"])
        last = date.fromisoformat(provenance["end"])
        expected = {
            (first + timedelta(days=i)).isoformat()
            for i in range((last - first).days + 1)
        }
        if any(days != expected for days in seen.values()):
            raise ValueError("Incomplete sample dates")
        digest = sha256(tmp)
        name = f"train-sample-{digest}.parquet"
        os.replace(tmp, directory / name)
    manifest = {
        **provenance,
        "file": name,
        "sha256": digest,
        "series_count": len(selected),
        "series": selected,
        "rows": len(expected) * len(selected),
        "bytes": (directory / name).stat().st_size,
        "selection": "Lowest SHA-256 of ASCII seed:store_id:product_id among complete eligible training series; ties by IDs.",
    }
    write_json(directory / "membership.json", manifest)
    return manifest
