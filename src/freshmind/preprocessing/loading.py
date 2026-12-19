"""Input allowlisting and current fingerprint checks for training artifacts only."""

import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import pyarrow.dataset as ds
import pyarrow.parquet as pq

from freshmind.data.acquisition import settings, sha256
from freshmind.data.schema import KEYS, check_schema

REVISION = "01a4be637d72261d180f14a96c3c1aec8c0c1e1e"
START = "2024-03-28"
TRAIN_END = "2024-06-25"
SAMPLE_FILE = "train-sample-a53d9c61bde0522efa302311e1d5acddc4c2a8664fe4a0ceb993a3ff7c92263b.parquet"


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _check_file(path: Path, expected: dict) -> dict:
    if path.is_symlink() or path.name.casefold() == "eval.parquet":
        raise ValueError("Only immutable training inputs are permitted")
    digest = sha256(path)
    if digest != expected["sha256"] or path.stat().st_size != expected["size"]:
        raise ValueError(f"Current source fingerprint mismatch: {path.name}")
    with pq.ParquetFile(path) as parquet:
        check_schema(parquet.schema_arrow)
        if parquet.metadata.num_rows != expected["rows"]:
            raise ValueError(f"Unexpected source row count: {path.name}")
        return {
            "path": path,
            "sha256": digest,
            "bytes": path.stat().st_size,
            "rows": parquet.metadata.num_rows,
        }


def verify_inputs(
    root: Path,
    scope: str,
    seed: int = 42,
    *,
    membership_cutoff: str | None = None,
) -> dict:
    """Verify pinned training and sample provenance without opening evaluation data."""
    root = root.resolve()
    config = settings(root / "configs" / "dataset.toml")
    if config["revision"] != REVISION or seed != 42:
        raise ValueError("Preprocessing requires the pinned release and seed 42")

    raw_dir = (root / config["raw_root"] / REVISION).resolve()
    interim_dir = (root / config["interim_root"] / REVISION).resolve()
    expected_raw = (root / config["raw_root"]).resolve()
    expected_interim = (root / config["interim_root"]).resolve()
    if (
        not expected_raw.is_relative_to(root)
        or not expected_interim.is_relative_to(root)
        or not raw_dir.is_relative_to(expected_raw)
        or not interim_dir.is_relative_to(expected_interim)
    ):
        raise ValueError("Input path escapes the configured training-data locations")

    source_manifest = _read_json(interim_dir / "dataset-manifest.json")
    membership = _read_json(interim_dir / "membership.json")
    train_spec = config["files"]["train"]
    train_path = raw_dir / "train.parquet"
    train_receipt = _read_json(raw_dir / "train.json")
    train_meta = source_manifest.get("files", {}).get("train", {})
    if (
        source_manifest.get("revision") != REVISION
        or train_meta.get("sha256") != train_spec["sha256"]
        or train_meta.get("expected_sha256") != train_spec["sha256"]
        or train_meta.get("rows") != train_spec["rows"]
        or train_meta.get("bytes") != train_spec["size"]
        or train_receipt.get("revision") != REVISION
        or train_receipt.get("expected_sha256") != train_spec["sha256"]
        or train_receipt.get("actual_sha256") != train_spec["sha256"]
    ):
        raise ValueError("Training acquisition provenance is stale or incompatible")
    train = _check_file(train_path, train_spec)

    member = source_manifest.get("sample", {})
    if (
        membership.get("source_revision") != REVISION
        or membership.get("source_sha256") != train_spec["sha256"]
        or membership.get("seed") != seed
        or membership.get("start") != START
        or membership.get("end") != TRAIN_END
        or membership.get("rows") != 9000
        or membership.get("series_count") != 100
        or len(membership.get("series", [])) != 100
        or membership.get("file") != SAMPLE_FILE
        or membership.get("sha256")
        != SAMPLE_FILE.removeprefix("train-sample-").removesuffix(".parquet")
        or member
        != {key: value for key, value in membership.items() if key != "series"}
    ):
        raise ValueError("Seed-42 sample membership provenance is incompatible")

    sample_spec = {
        "sha256": membership["sha256"],
        "size": membership["bytes"],
        "rows": membership["rows"],
    }
    sample_path = interim_dir / SAMPLE_FILE
    sample = _check_file(sample_path, sample_spec)
    membership_end = TRAIN_END if membership_cutoff is None else membership_cutoff
    try:
        membership_end_date = date.fromisoformat(membership_end)
    except ValueError as exc:
        raise ValueError("Invalid sample membership cutoff") from exc
    if (
        not date.fromisoformat(START)
        <= membership_end_date
        <= date.fromisoformat(TRAIN_END)
    ):
        raise ValueError("Sample membership cutoff is outside the training prefix")

    counts = Counter()
    expected_series = {tuple(pair) for pair in membership["series"]}
    observed_dates: dict[tuple[int, int], set[str]] = {
        pair: set() for pair in expected_series
    }
    dataset = ds.dataset(sample_path, format="parquet")
    for batch in dataset.to_batches(
        batch_size=10000,
        columns=KEYS,
        filter=ds.field("dt") <= membership_end,
        use_threads=False,
        batch_readahead=0,
        fragment_readahead=1,
    ):
        for store, product, dt in zip(
            batch["store_id"].to_pylist(),
            batch["product_id"].to_pylist(),
            batch["dt"].to_pylist(),
            strict=True,
        ):
            pair = (store, product)
            if pair not in observed_dates or dt in observed_dates[pair]:
                raise ValueError("Sample membership contains an unexpected key")
            observed_dates[pair].add(dt)
            counts[pair] += 1
    expected_dates = {
        (date.fromisoformat(START) + timedelta(days=offset)).isoformat()
        for offset in range((membership_end_date - date.fromisoformat(START)).days + 1)
    }
    if (
        set(observed_dates) != expected_series
        or any(days != expected_dates for days in observed_dates.values())
        or any(count != len(expected_dates) for count in counts.values())
    ):
        raise ValueError("Current sample does not contain 100 complete series")

    if scope not in ("sample", "development"):
        raise ValueError(f"Unsupported preprocessing scope: {scope}")
    selected = sample if scope == "sample" else train
    selected["path"] = sample_path if scope == "sample" else train_path
    selected["membership_fingerprint"] = sha256_membership(membership["series"])
    return {
        "revision": REVISION,
        "train_sha256": train["sha256"],
        "sample_sha256": sample["sha256"],
        "sample_membership_fingerprint": sha256_membership(membership["series"]),
        "membership_cutoff": membership_end,
        "sample_series": sorted(expected_series),
        "input": selected,
        "train_path": train_path,
    }


def sha256_membership(series: list) -> str:
    """Fingerprint membership independent of JSON whitespace and list order."""
    import hashlib

    encoded = json.dumps(sorted(map(tuple, series)), separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()
