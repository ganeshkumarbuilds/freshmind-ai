"""Pinned inputs and a chronological boundary for exploratory analysis."""

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from freshmind.data.acquisition import settings, sha256
from freshmind.data.schema import KEYS, SCHEMA, check_schema

REVISION = "01a4be637d72261d180f14a96c3c1aec8c0c1e1e"
START, LIMIT = "2024-03-28", "2024-05-08"
REFERENCES = {
    "fully_stocked_days": 2507994,
    "partially_stocked_days": 1810215,
    "fully_flagged_days": 181791,
    "positive_flagged_hours": 417269,
    "zero_unflagged_hours": 35831089,
}


def approved(path: Path, allowed: tuple[Path, ...]) -> Path:
    resolved = path.resolve()
    if resolved.name.casefold() == "eval.parquet" or resolved not in (
        p.resolve() for p in allowed
    ):
        raise ValueError("EDA permits only verified training inputs")
    return resolved


def validate_members(keys: pd.DataFrame, members: list, start: str, end: str) -> None:
    expected = set(map(tuple, members))
    days = set(pd.date_range(start, end).strftime("%Y-%m-%d"))
    groups = keys.groupby(["store_id", "product_id"]).dt
    if (
        len(expected) != len(members)
        or set(groups.groups) != expected
        or keys.duplicated().any()
        or len(keys) != len(days) * len(expected)
        or any(set(group) != days for _, group in groups)
    ):
        raise ValueError("Incomplete or incompatible sample membership")


def verify(root: Path, seed: int) -> dict:
    cfg = settings(root / "configs/dataset.toml")
    rev = cfg["revision"]
    if rev != REVISION or seed != 42:
        raise ValueError("Expected pinned release and existing seed-42 membership")
    base = root / cfg["interim_root"] / rev
    manifest = json.loads((base / "dataset-manifest.json").read_text())
    member = json.loads((base / "membership.json").read_text())
    train = manifest["train"]
    pin = cfg["files"]["train"]
    digest = pin["sha256"]
    source = manifest["files"]["train"]
    expected = {
        "rows": 4500000,
        "series": 50000,
        "stores": 898,
        "products": 865,
        "cities": 18,
        "start": START,
        "end": "2024-06-25",
        "duplicates": 0,
        "missing_panel_days": 0,
        "out_of_order": 0,
        "products_multiple_category_paths": 0,
        **REFERENCES,
    }
    if (
        manifest["revision"] != rev
        or manifest["validation_status"] != "WARNING"
        or any(train.get(k) != v for k, v in expected.items())
        or {k: v for k, v in train["checks"].items() if v} != {"discount_range": 34}
        or train["discount_above_one"] != 34
        or any(train["missing"].values())
        or any(train["category_codes_multiple_parents"])
        or not manifest["repeat_sample_verified"]
    ):
        raise ValueError("Unexpected validation status, warning or training contract")
    if (
        source["sha256"] != digest
        or source["expected_sha256"] != digest
        or source["rows"] != 4500000
        or source["columns"] != 19
        or source["bytes"] != pin["size"]
        or member["source_revision"] != rev
        or member["source_sha256"] != digest
        or member["start"] != START
        or member["end"] != train["end"]
        or member["seed"] != seed
        or member["rows"] != 9000
        or member["series_count"] != 100
        or len(member["series"]) != 100
        or manifest["sample"] != {k: v for k, v in member.items() if k != "series"}
    ):
        raise ValueError("Incompatible manifest provenance")
    if member["file"] != f"train-sample-{member['sha256']}.parquet":
        raise ValueError("Invalid sample filename")
    paths = (root / cfg["raw_root"] / rev / "train.parquet", base / member["file"])
    for path, meta in zip(paths, (source, member), strict=True):
        if path.is_symlink():
            raise ValueError("Unexpected symbolic link")
        with approved(path, paths).open("rb") as stream, pq.ParquetFile(stream) as file:
            check_schema(file.schema_arrow)
            if (
                file.metadata.num_rows != meta["rows"]
                or path.stat().st_size != meta["bytes"]
                or sha256(path) != meta["sha256"]
            ):
                raise ValueError("Stale or corrupted training input")
            if path == paths[1]:
                validate_members(
                    file.read(columns=KEYS).to_pandas(),
                    member["series"],
                    member["start"],
                    member["end"],
                )
    return dict(
        paths=paths,
        train_checksum=digest,
        sample_checksum=member["sha256"],
        references=REFERENCES,
        revision=rev,
    )


def batches(path: Path, allowed: tuple, cutoff: str, size: int):
    """Apply the date mask before converting any outcomes to analysis arrays."""
    if (
        cutoff != date.fromisoformat(cutoff).isoformat()
        or not START <= cutoff <= LIMIT
        or size <= 0
    ):
        raise ValueError("Cutoff outside the first 42 dates or nonpositive batch size")
    with approved(path, allowed).open("rb") as stream, pq.ParquetFile(stream) as file:
        for batch in file.iter_batches(
            batch_size=size, columns=SCHEMA.names, use_threads=False
        ):
            selected = batch.filter(
                pc.and_(
                    pc.greater_equal(batch["dt"], START),
                    pc.less_equal(batch["dt"], cutoff),
                )
            )
            if selected.num_rows:
                yield selected
