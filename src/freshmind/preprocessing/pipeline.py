"""Memory-bounded preprocessing with duplicate preflight and atomic publication."""

import hashlib
import json
import logging
import math
import os
import platform
import shutil
import sqlite3
import subprocess
import tempfile
import time
from collections import Counter
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from freshmind.data.acquisition import settings, sha256
from freshmind.data.schema import KEYS
from freshmind.data.schema import SCHEMA as RAW_SCHEMA
from freshmind.data.validation import audit_batch, matrix

from .loading import START, verify_inputs
from .rules import classify_record
from .schema import (
    DAILY_SCHEMA,
    HOURLY_SCHEMA,
    POLICY_VERSION,
    QUARANTINE_SCHEMA,
    SCHEMA_VERSION,
    describe_schema,
)
from .transforms import build_daily_record

LOG = logging.getLogger(__name__)
EPOCH = date(1970, 1, 1)


def _selected_batches(
    path: Path, cutoff: str, batch_size: int, columns: list[str] | None = None
):
    projected = columns or RAW_SCHEMA.names
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(
            batch_size=batch_size,
            columns=projected,
            use_threads=False,
        ):
            selected = batch.filter(
                pc.and_(
                    pc.greater_equal(batch["dt"], START),
                    pc.less_equal(batch["dt"], cutoff),
                )
            )
            if selected.num_rows:
                yield selected


def _preflight(path: Path, cutoff: str, batch_size: int, database_path: Path) -> dict:
    """Track unique daily keys on disk, marking every occurrence of duplicates."""
    database = sqlite3.connect(database_path)
    try:
        database.execute("PRAGMA journal_mode=OFF")
        database.execute("PRAGMA synchronous=OFF")
        database.execute(
            "CREATE TABLE keys (store INTEGER, product INTEGER, dt TEXT, "
            "occurrences INTEGER NOT NULL, PRIMARY KEY (store, product, dt))"
        )
        selected_rows = 0
        statement = (
            "INSERT INTO keys VALUES (?, ?, ?, 1) "
            "ON CONFLICT(store, product, dt) DO UPDATE "
            "SET occurrences = occurrences + 1"
        )
        for batch in _selected_batches(path, cutoff, batch_size, columns=KEYS):
            selected_rows += batch.num_rows
            stores = batch["store_id"].to_pylist()
            products = batch["product_id"].to_pylist()
            dates = batch["dt"].to_pylist()
            entries = []
            for store, product, text in zip(stores, products, dates, strict=True):
                if (
                    isinstance(store, int)
                    and isinstance(product, int)
                    and store >= 0
                    and product >= 0
                    and isinstance(text, str)
                ):
                    try:
                        if date.fromisoformat(text).isoformat() == text:
                            entries.append((store, product, text))
                    except ValueError:
                        continue
            database.executemany(statement, entries)
            database.commit()

        duplicates = {
            (store, product, text)
            for store, product, text in database.execute(
                "SELECT store, product, dt FROM keys WHERE occurrences > 1"
            )
        }
        duplicate_rows = database.execute(
            "SELECT COALESCE(SUM(occurrences), 0) FROM keys WHERE occurrences > 1"
        ).fetchone()[0]

        date_gaps = 0
        missing_panel_days = 0
        bounds = database.execute("SELECT MIN(dt), MAX(dt) FROM keys").fetchone()
        if bounds[0] is not None:
            global_days = (
                date.fromisoformat(bounds[1]) - date.fromisoformat(bounds[0])
            ).days + 1
            series_rows = database.execute(
                "SELECT MIN(dt), MAX(dt), COUNT(*) FROM keys GROUP BY store, product"
            )
            for first, last, distinct_dates in series_rows:
                span = (date.fromisoformat(last) - date.fromisoformat(first)).days + 1
                date_gaps += span - distinct_dates
                missing_panel_days += global_days - distinct_dates

        return {
            "input_rows": selected_rows,
            "duplicate_keys": duplicates,
            "duplicate_key_count": len(duplicates),
            "duplicate_rows": int(duplicate_rows),
            "date_gaps": date_gaps,
            "missing_panel_days": missing_panel_days,
            "start": bounds[0],
            "end": bounds[1],
            "series_count": database.execute(
                "SELECT COUNT(*) FROM (SELECT store, product FROM keys GROUP BY store, product)"
            ).fetchone()[0],
            "key_index_bytes_peak": database_path.stat().st_size,
        }
    finally:
        database.close()
        database_path.unlink(missing_ok=True)


def _hourly_table(rows: list[dict]) -> pa.Table:
    count = len(rows)
    stores = np.repeat(np.fromiter((row["store_id"] for row in rows), np.int64), 16)
    products = np.repeat(np.fromiter((row["product_id"] for row in rows), np.int64), 16)
    date_offsets = np.repeat(
        np.fromiter(
            ((date.fromisoformat(row["dt"]) - EPOCH).days for row in rows),
            np.int32,
        ),
        16,
    )
    sales = np.asarray([row["hours_sale"][6:22] for row in rows], dtype=np.float64)
    status = np.asarray(
        [row["hours_stock_status"][6:22] for row in rows], dtype=np.int8
    )
    return pa.Table.from_arrays(
        [
            pa.array(stores, type=pa.int64()),
            pa.array(products, type=pa.int64()),
            pa.array(date_offsets, type=pa.date32()),
            pa.array(np.tile(np.arange(6, 22, dtype=np.int8), count), type=pa.int8()),
            pa.array(sales.reshape(-1), type=pa.float64()),
            pa.array(status.reshape(-1), type=pa.int8()),
        ],
        schema=HOURLY_SCHEMA,
    )


def _batch_invalid_mask(batch: pa.RecordBatch) -> np.ndarray:
    """Use vectorized release checks to keep ordinary batches off the Python row path."""
    invalid = audit_batch(
        batch, Counter(), Counter(), Counter(), {"max_abs_sales_difference": 0.0}
    )
    parsed = pc.strptime(batch["dt"], format="%Y-%m-%d", unit="s", error_is_null=True)
    normalized = pc.strftime(parsed, format="%Y-%m-%d")
    valid_dates = pc.fill_null(pc.equal(normalized, batch["dt"]), False).to_numpy(
        zero_copy_only=False
    )
    return np.logical_or(invalid, ~valid_dates)


def _duplicate_mask(
    batch: pa.RecordBatch, duplicate_keys: set[tuple[int, int, str]]
) -> np.ndarray:
    if not duplicate_keys:
        return np.zeros(batch.num_rows, dtype=bool)
    keys = zip(
        batch["store_id"].to_pylist(),
        batch["product_id"].to_pylist(),
        batch["dt"].to_pylist(),
        strict=True,
    )
    return np.fromiter(
        (key in duplicate_keys for key in keys), dtype=bool, count=batch.num_rows
    )


def _daily_table(
    batch: pa.RecordBatch, source_revision: str, source_sha256: str
) -> tuple[pa.Table, dict]:
    """Build a compact daily batch from Arrow/NumPy arrays without row dictionaries."""
    size = batch.num_rows
    sales, _, _ = matrix(batch["hours_sale"])
    stock, _, _ = matrix(batch["hours_stock_status"])
    window_sales = sales[:, 6:22]
    window_stock = stock[:, 6:22].astype(np.int8, copy=False)
    stockout_hours = window_stock.sum(axis=1).astype(np.int8)
    unflagged_hours = (16 - stockout_hours).astype(np.int8)
    positive_flagged = ((window_sales > 0) & (window_stock == 1)).any(axis=1)
    positive_flagged_count = (
        ((window_sales > 0) & (window_stock == 1)).sum(axis=1).astype(np.int8)
    )
    zero_unflagged_count = (
        ((window_sales == 0) & (window_stock == 0)).sum(axis=1).astype(np.int8)
    )
    discount = batch["discount"].to_numpy(zero_copy_only=False)
    unusual_discount = (discount < 0) | (discount > 1)

    context_names = (
        "discount",
        "holiday_flag",
        "activity_flag",
        "precpt",
        "avg_temperature",
        "avg_humidity",
        "avg_wind_level",
    )
    missing_masks = {}
    for name in context_names:
        column = batch[name]
        missing = column.is_null().to_numpy(zero_copy_only=False)
        if name in ("precpt", "avg_temperature", "avg_humidity", "avg_wind_level"):
            values = column.to_numpy(zero_copy_only=False)
            missing |= ~np.isfinite(values)
        missing_masks[name] = missing

    missing_any = np.logical_or.reduce(list(missing_masks.values()))
    warning_lists = [[] for _ in range(size)]
    for code, mask in (
        ("FLAGGED_HOUR_WITH_POSITIVE_SALES", positive_flagged),
        ("MISSING_CONTEXT", missing_any),
        ("UNUSUAL_DISCOUNT_FACTOR", unusual_discount),
    ):
        for index in np.flatnonzero(mask):
            warning_lists[index].append(code)
    missing_lists = [
        sorted(name for name in context_names if missing_masks[name][index])
        for index in range(size)
    ]

    parsed_dates = pc.cast(
        pc.strptime(batch["dt"], format="%Y-%m-%d", unit="s"), pa.date32()
    )
    observed_24h = sales.sum(axis=1)
    observed_window = window_sales.sum(axis=1)
    ids = (
        "city_id",
        "store_id",
        "management_group_id",
        "first_category_id",
        "second_category_id",
        "third_category_id",
        "product_id",
    )
    arrays = [batch[name] for name in ids]
    arrays.extend(
        [
            parsed_dates,
            batch["sale_amount"],
            pa.array(observed_24h, type=pa.float64()),
            pa.array(observed_window, type=pa.float64()),
            batch["stock_hour6_22_cnt"].cast(pa.int8()),
            pa.array(stockout_hours, type=pa.int8()),
            pa.array(unflagged_hours, type=pa.int8()),
            pa.array(stockout_hours / 16, type=pa.float64()),
            pa.array(stockout_hours > 0, type=pa.bool_()),
            pa.array(
                np.where(
                    stockout_hours == 0,
                    "none",
                    np.where(stockout_hours == 16, "full", "partial"),
                ),
                type=pa.string(),
            ),
            pa.array(stockout_hours == 0, type=pa.bool_()),
            pa.array(stockout_hours == 16, type=pa.bool_()),
            pa.array(observed_window == 0, type=pa.bool_()),
            pa.array(positive_flagged_count, type=pa.int8()),
            pa.array(zero_unflagged_count, type=pa.int8()),
        ]
    )
    for name in context_names:
        column = batch[name]
        if name in ("precpt", "avg_temperature", "avg_humidity", "avg_wind_level"):
            column = pc.if_else(
                pc.is_finite(column), column, pa.scalar(None, type=pa.float64())
            )
        arrays.append(column)
    arrays.extend(
        [
            pa.array(missing_any, type=pa.bool_()),
            pa.array(
                missing_lists, type=DAILY_SCHEMA.field("missing_context_fields").type
            ),
            pa.array(warning_lists, type=DAILY_SCHEMA.field("warning_codes").type),
            pa.array([source_revision] * size, type=pa.string()),
            pa.array([source_sha256] * size, type=pa.string()),
            pa.array([SCHEMA_VERSION] * size, type=pa.string()),
            pa.array([POLICY_VERSION] * size, type=pa.string()),
        ]
    )
    table = pa.Table.from_arrays(arrays, schema=DAILY_SCHEMA)
    metrics = {
        "warning_rows": int(
            np.count_nonzero(positive_flagged | unusual_discount | missing_any)
        ),
        "warning_counts": {
            code: int(count)
            for code, count in (
                ("FLAGGED_HOUR_WITH_POSITIVE_SALES", positive_flagged.sum()),
                ("MISSING_CONTEXT", missing_any.sum()),
                ("UNUSUAL_DISCOUNT_FACTOR", unusual_discount.sum()),
            )
            if count
        },
        "flagged_positive_rows": int(positive_flagged.sum()),
        "unusual_discount_rows": int(unusual_discount.sum()),
        "missing_context_rows": int(missing_any.sum()),
        "missing_context_counts": {
            name: int(mask.sum()) for name, mask in missing_masks.items() if mask.any()
        },
        "source_sales_24h": float(batch["sale_amount"].to_numpy().sum()),
        "observed_sales_24h": float(observed_24h.sum()),
        "observed_sales_window": float(observed_window.sum()),
        "hourly_stockout_flags": int(window_stock.sum()),
    }
    return table, metrics


def _hourly_table_batch(batch: pa.RecordBatch) -> pa.Table:
    """Expand a clean source batch into 16 typed hourly rows per daily observation."""
    size = batch.num_rows
    sales, _, _ = matrix(batch["hours_sale"])
    stock, _, _ = matrix(batch["hours_stock_status"])
    dates = pc.cast(pc.strptime(batch["dt"], format="%Y-%m-%d", unit="s"), pa.date32())
    indices = pa.array(np.repeat(np.arange(size, dtype=np.int64), 16))
    return pa.Table.from_arrays(
        [
            pc.take(batch["store_id"], indices),
            pc.take(batch["product_id"], indices),
            pc.take(dates, indices),
            pa.array(np.tile(np.arange(6, 22, dtype=np.int8), size), type=pa.int8()),
            pa.array(sales[:, 6:22].reshape(-1), type=pa.float64()),
            pa.array(stock[:, 6:22].reshape(-1), type=pa.int8()),
        ],
        schema=HOURLY_SCHEMA,
    )


def partition_records(rows: list[dict], duplicate_keys: set[tuple]) -> tuple:
    """Partition a batch after global duplicate detection; reject every conflict."""
    accepted = []
    rejected = []
    outcomes = []
    for row in rows:
        classification = classify_record(row)
        key = (row.get("store_id"), row.get("product_id"), row.get("dt"))
        reasons = set(classification.reject_codes)
        if key in duplicate_keys:
            reasons.add("DUPLICATE_KEY")
        if reasons:
            codes = tuple(sorted(reasons))
            rejected.append({**row, "reason_codes": list(codes)})
            outcomes.append((None, codes))
        else:
            accepted.append(row)
            outcomes.append((classification, ()))
    return accepted, rejected, outcomes


def _peak_rss_bytes() -> int:
    info = psutil.Process().memory_info()
    return int(getattr(info, "peak_wset", info.rss))


def _git_state(root: Path) -> dict:
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True
            )
        )
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "dirty": None}
    return {"revision": head, "dirty": dirty}


def _json_fingerprint(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _implementation_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _publish(
    stage: Path, destination: Path, output_hashes: dict[str, str]
) -> dict | None:
    if destination.exists():
        manifest_path = destination / "preprocessing-manifest.json"
        if not manifest_path.is_file():
            raise FileExistsError(f"Incomplete prior artifact at {destination}")
        with manifest_path.open(encoding="utf-8") as stream:
            prior = json.load(stream)
        existing_hashes = {
            name: sha256(destination / f"{name}.parquet")
            for name in output_hashes
            if (destination / f"{name}.parquet").is_file()
        }
        if (
            prior.get("output_sha256") != output_hashes
            or existing_hashes != output_hashes
        ):
            raise FileExistsError(
                "Existing artifact is incomplete or differs for the same configuration; "
                "preserving the prior successful artifact"
            )
        return prior
    os.replace(stage, destination)
    return None


def preprocess(
    root: Path,
    *,
    scope: str = "development",
    cutoff: str = "2024-05-08",
    batch_size: int = 10000,
    output_dir: Path | None = None,
) -> dict:
    """Preprocess one pinned training scope without opening evaluation outcomes."""
    root = root.resolve()
    if scope not in ("sample", "development"):
        raise ValueError("scope must be 'sample' or 'development'")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    try:
        cutoff_date = date.fromisoformat(cutoff)
    except ValueError:
        raise ValueError("cutoff must be an ISO local business date") from None
    if cutoff_date.isoformat() != cutoff or not START <= cutoff <= "2024-05-08":
        raise ValueError("Phase 5 cutoff must be between 2024-03-28 and 2024-05-08")

    provenance = verify_inputs(root, scope)
    input_path = provenance["input"]["path"]
    before_sha = sha256(input_path)
    if (
        before_sha != provenance["input"]["sha256"]
        or sha256(provenance["train_path"]) != provenance["train_sha256"]
    ):
        raise ValueError("Input changed after provenance verification")
    config = settings(root / "configs" / "preprocessing.toml")
    deterministic_config = {
        "revision": provenance["revision"],
        "source_sha256": before_sha,
        "sample_sha256": provenance["sample_sha256"],
        "sample_membership_fingerprint": provenance["sample_membership_fingerprint"],
        "implementation_fingerprint": _implementation_fingerprint(),
        "scope": scope,
        "cutoff": cutoff,
        "batch_size": batch_size,
        "schema_version": SCHEMA_VERSION,
        "policy_version": POLICY_VERSION,
        "config": config,
    }
    config_fingerprint = _json_fingerprint(deterministic_config)
    logical_output_fingerprint = _json_fingerprint(
        {
            key: value
            for key, value in deterministic_config.items()
            if key != "batch_size"
        }
    )
    default_output_root = root / config["output_root"]
    output_root = (output_dir or default_output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    destination = (
        output_root
        / provenance["revision"]
        / f"schema-{SCHEMA_VERSION}"
        / f"{scope}-{cutoff}-{config_fingerprint[:16]}"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    disk_before = shutil.disk_usage(destination.parent).free
    available_ram_before = psutil.virtual_memory().available
    started = time.perf_counter()
    counters = Counter()
    reject_counts = Counter()
    warning_counts = Counter()
    missing_context_counts = Counter()

    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".preprocess-stage-"
    ) as temporary:
        stage = Path(temporary)
        key_index = stage / "keys.sqlite"
        preflight = _preflight(input_path, cutoff, batch_size, key_index)
        if preflight["input_rows"] == 0:
            raise ValueError("No training observations exist at the selected cutoff")
        if scope == "sample":
            expected_rows = 100 * ((cutoff_date - date.fromisoformat(START)).days + 1)
            if preflight["input_rows"] != expected_rows:
                raise ValueError("Sample row count does not match complete membership")
        LOG.info(
            "event=preprocessing_preflight scope=%s cutoff=%s input_rows=%d "
            "duplicate_keys=%d batch_size=%d",
            scope,
            cutoff,
            preflight["input_rows"],
            preflight["duplicate_key_count"],
            batch_size,
        )

        daily_path = stage / "daily.parquet"
        hourly_path = stage / "hourly.parquet"
        quarantine_path = stage / "quarantine.parquet"
        source_hash = provenance["train_sha256"]
        with (
            pq.ParquetWriter(
                daily_path, DAILY_SCHEMA, compression="zstd", compression_level=6
            ) as daily_writer,
            pq.ParquetWriter(
                hourly_path, HOURLY_SCHEMA, compression="zstd", compression_level=6
            ) as hourly_writer,
            pq.ParquetWriter(
                quarantine_path,
                QUARANTINE_SCHEMA,
                compression="zstd",
                compression_level=6,
            ) as quarantine_writer,
        ):
            batch_number = 0
            for batch in _selected_batches(input_path, cutoff, batch_size):
                batch_number += 1
                invalid = _batch_invalid_mask(batch)
                invalid |= _duplicate_mask(batch, preflight["duplicate_keys"])
                counters["input_rows"] += batch.num_rows
                if not invalid.any():
                    daily_table, metrics = _daily_table(
                        batch, provenance["revision"], source_hash
                    )
                    hourly_table = _hourly_table_batch(batch)
                    daily_writer.write_table(daily_table)
                    hourly_writer.write_table(hourly_table)
                    counters["accepted_rows"] += batch.num_rows
                    counters["warning_rows"] += metrics["warning_rows"]
                    warning_counts.update(metrics["warning_counts"])
                    missing_context_counts.update(metrics["missing_context_counts"])
                    counters["source_sales_24h"] += metrics["source_sales_24h"]
                    counters["observed_sales_24h"] += metrics["observed_sales_24h"]
                    counters["observed_sales_window"] += metrics[
                        "observed_sales_window"
                    ]
                    counters["hourly_sales_window"] += float(
                        pc.sum(hourly_table["observed_sales"]).as_py()
                    )
                    counters["hourly_stockout_flags"] += metrics[
                        "hourly_stockout_flags"
                    ]
                else:
                    raw_rows = batch.to_pylist()
                    accepted, quarantine_records, outcomes = partition_records(
                        raw_rows, preflight["duplicate_keys"]
                    )
                    daily_records = []
                    for row, (classification, reasons) in zip(
                        raw_rows, outcomes, strict=True
                    ):
                        if classification is None:
                            counters["rejected_rows"] += 1
                            reject_counts.update(reasons)
                            continue
                        daily_records.append(
                            build_daily_record(row, provenance["revision"], source_hash)
                        )
                        warning_counts.update(classification.warning_codes)
                        counters["warning_rows"] += bool(classification.warning_codes)
                        missing_context_counts.update(
                            classification.missing_context_fields
                        )
                        counters["source_sales_24h"] += row["sale_amount"]
                        counters["observed_sales_24h"] += sum(row["hours_sale"])
                        window_sales = sum(row["hours_sale"][6:22])
                        counters["observed_sales_window"] += window_sales
                        counters["hourly_stockout_flags"] += sum(
                            row["hours_stock_status"][6:22]
                        )
                    counters["accepted_rows"] += len(accepted)
                    if daily_records:
                        daily_table = pa.Table.from_pylist(
                            daily_records, schema=DAILY_SCHEMA
                        )
                        daily_writer.write_table(daily_table)
                    if accepted:
                        hourly_table = _hourly_table(accepted)
                        hourly_writer.write_table(hourly_table)
                        counters["hourly_sales_window"] += float(
                            pc.sum(hourly_table["observed_sales"]).as_py()
                        )
                    if quarantine_records:
                        quarantine_table = pa.Table.from_pylist(
                            quarantine_records, schema=QUARANTINE_SCHEMA
                        )
                        quarantine_writer.write_table(quarantine_table)
                if batch_number % 25 == 0:
                    LOG.info(
                        "event=preprocessing_progress batches=%d rows=%d "
                        "accepted=%d rejected=%d",
                        batch_number,
                        counters["input_rows"],
                        counters["accepted_rows"],
                        counters["rejected_rows"],
                    )

        if counters["input_rows"] != preflight["input_rows"]:
            raise ValueError("Preflight and transformation row counts differ")
        if (
            counters["accepted_rows"] + counters["rejected_rows"]
            != counters["input_rows"]
        ):
            raise ValueError("Accepted and quarantined rows do not reconcile")
        if not math.isclose(
            counters["source_sales_24h"],
            counters["observed_sales_24h"],
            rel_tol=1e-10,
            abs_tol=1e-8,
        ):
            raise ValueError("Processed daily 24-hour sales do not reconcile")
        if not math.isclose(
            counters["observed_sales_window"],
            counters["hourly_sales_window"],
            rel_tol=1e-12,
            abs_tol=1e-9,
        ):
            raise ValueError("Daily and expanded hourly selling-window sales differ")

        daily_meta = pq.ParquetFile(daily_path).metadata
        hourly_meta = pq.ParquetFile(hourly_path).metadata
        quarantine_meta = pq.ParquetFile(quarantine_path).metadata
        if (
            daily_meta.num_rows != counters["accepted_rows"]
            or hourly_meta.num_rows != counters["accepted_rows"] * 16
            or quarantine_meta.num_rows != counters["rejected_rows"]
        ):
            raise ValueError("Output Parquet row counts failed verification")
        for path, schema in (
            (daily_path, DAILY_SCHEMA),
            (hourly_path, HOURLY_SCHEMA),
            (quarantine_path, QUARANTINE_SCHEMA),
        ):
            if not pq.read_schema(path).equals(schema, check_metadata=True):
                raise ValueError(f"Output schema verification failed: {path.name}")

        output_paths = {
            "daily": daily_path,
            "hourly": hourly_path,
            "quarantine": quarantine_path,
        }
        output_hashes = {name: sha256(path) for name, path in output_paths.items()}
        output_sizes = {
            name: path.stat().st_size for name, path in output_paths.items()
        }
        if (
            sha256(input_path) != before_sha
            or sha256(provenance["train_path"]) != provenance["train_sha256"]
        ):
            raise ValueError("Source fingerprint changed during preprocessing")

        elapsed = round(time.perf_counter() - started, 3)
        disk_after = shutil.disk_usage(destination.parent).free
        metrics = {
            "runtime_seconds": elapsed,
            "available_ram_before_bytes": available_ram_before,
            "peak_process_rss_bytes": _peak_rss_bytes(),
            "disk_free_before_bytes": disk_before,
            "disk_free_after_bytes": disk_after,
            "temporary_output_bytes": sum(output_sizes.values()),
            "temporary_disk_usage_bytes": sum(output_sizes.values())
            + preflight["key_index_bytes_peak"],
            "key_index_bytes_peak": preflight["key_index_bytes_peak"],
            "input_bytes": provenance["input"]["bytes"],
            "output_bytes": sum(output_sizes.values()),
            "compression": "zstd level 6",
        }
        manifest = {
            "dataset": "FreshRetailNet-50K",
            "source_revision": provenance["revision"],
            "source_sha256": provenance["train_sha256"],
            "input_sha256": before_sha,
            "sample_sha256": provenance["sample_sha256"],
            "sample_membership_fingerprint": provenance[
                "sample_membership_fingerprint"
            ],
            "preprocessing_version": POLICY_VERSION,
            "schema_version": SCHEMA_VERSION,
            "configuration_fingerprint": config_fingerprint,
            "implementation_fingerprint": deterministic_config[
                "implementation_fingerprint"
            ],
            "scope": scope,
            "selected_date_range": {
                "start": preflight["start"],
                "end": preflight["end"],
            },
            "cutoff": cutoff,
            "batch_size": batch_size,
            "input_rows": counters["input_rows"],
            "accepted_rows": counters["accepted_rows"],
            "rejected_rows": counters["rejected_rows"],
            "warning_rows": int(counters["warning_rows"]),
            "reject_counts": dict(sorted(reject_counts.items())),
            "warning_counts": dict(sorted(warning_counts.items())),
            "missing_context_counts": dict(sorted(missing_context_counts.items())),
            "duplicate_keys": preflight["duplicate_key_count"],
            "duplicate_rows": preflight["duplicate_rows"],
            "date_gaps": preflight["date_gaps"],
            "missing_panel_days": preflight["missing_panel_days"],
            "series_count": preflight["series_count"],
            "hourly_rows": hourly_meta.num_rows,
            "sales_reconciliation": {
                "source_24h": counters["source_sales_24h"],
                "observed_24h": counters["observed_sales_24h"],
                "observed_window_daily": counters["observed_sales_window"],
                "observed_window_hourly": counters["hourly_sales_window"],
                "hourly_stockout_flags": counters["hourly_stockout_flags"],
                "daily_hourly_rows_match": hourly_meta.num_rows
                == counters["accepted_rows"] * 16,
                "window_sales_match": math.isclose(
                    counters["observed_sales_window"],
                    counters["hourly_sales_window"],
                    rel_tol=1e-12,
                    abs_tol=1e-9,
                ),
            },
            "schemas": {
                "daily": describe_schema(DAILY_SCHEMA),
                "hourly": describe_schema(HOURLY_SCHEMA),
                "quarantine": describe_schema(QUARANTINE_SCHEMA),
            },
            "output_rows": {
                name: (
                    daily_meta.num_rows
                    if name == "daily"
                    else hourly_meta.num_rows
                    if name == "hourly"
                    else quarantine_meta.num_rows
                )
                for name in output_paths
            },
            "output_bytes": output_sizes,
            "output_sha256": output_hashes,
            "logical_output_fingerprint": logical_output_fingerprint,
            "runtime": {
                **metrics,
                "python": platform.python_version(),
                "dependencies": {
                    name: version(name)
                    for name in ("pyarrow", "numpy", "psutil", "freshmind-ai")
                },
                "git": _git_state(root),
            },
            "artifact_path": (
                destination.relative_to(root).as_posix()
                if destination.is_relative_to(root)
                else destination.relative_to(output_root).as_posix()
            ),
        }
        manifest_path = stage / "preprocessing-manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        prior = _publish(stage, destination, output_hashes)
        if prior is not None:
            manifest = prior

    manifest["artifact_directory"] = str(destination)
    LOG.info(
        "event=preprocessing_complete scope=%s accepted=%d rejected=%d "
        "warnings=%d seconds=%.3f",
        scope,
        manifest["accepted_rows"],
        manifest["rejected_rows"],
        manifest["warning_rows"],
        manifest["runtime"]["runtime_seconds"],
    )
    return manifest
