"""Run verified acquisition outputs through the training and split gates."""

import json
import logging
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import psutil
import pyarrow.parquet as pq

from .acquisition import sha256, write_json
from .sampling import select_series, write_sample
from .schema import check_schema
from .validation import WARNING_RULES, audit_eval, audit_train, compare_splits

LOG = logging.getLogger(__name__)


def inspect_file(path: Path, spec: dict, revision: str) -> dict:
    """Read schema/footer only. Validate SHA locally without trusting the old receipt."""
    receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    digest = sha256(path)
    if (
        digest != spec["sha256"]
        or path.stat().st_size != spec["size"]
        or receipt["revision"] != revision
    ):
        raise ValueError(f"Integrity or revision mismatch on {path.name}")
    with pq.ParquetFile(path) as file:
        check_schema(file.schema_arrow)
        physical = [
            {
                "path": file.schema.column(i).path,
                "type": file.schema.column(i).physical_type,
                "logical": str(file.schema.column(i).logical_type),
            }
            for i in range(len(file.schema))
        ]
        schema = {f.name: str(f.type) for f in file.schema_arrow}
        if file.metadata.num_rows != spec["rows"]:
            raise ValueError(f"Unexpected row count on {path.name}")
        return {
            "file": spec["path"],
            "sha256": digest,
            "expected_sha256": spec["sha256"],
            "bytes": path.stat().st_size,
            "rows": file.metadata.num_rows,
            "columns": len(schema),
            "row_groups": file.num_row_groups,
            "schema": schema,
            "physical_schema": physical,
            "downloaded_at": receipt["downloaded_at"],
            "last_verification": receipt["result"],
        }


def peak_rss() -> int:
    memory = psutil.Process().memory_info()
    if hasattr(memory, "peak_wset"):
        return memory.peak_wset
    import resource

    units = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * units


def validation_status(train: dict, split: dict) -> str:
    """Use the same row severity policy for reporting and sample eligibility."""
    if not split["suitable"]:
        return "ERROR"
    if train["duplicates"] or any(
        value for rule, value in train["checks"].items() if rule not in WARNING_RULES
    ):
        return "QUARANTINE"
    if (
        train["out_of_order"]
        or train["missing_panel_days"]
        or train["products_multiple_category_paths"]
        or any(train["category_codes_multiple_parents"])
        or any(train["checks"][rule] for rule in WARNING_RULES)
    ):
        return "WARNING"
    return "PASS"


def validate(config: dict, batch_size: int, repeat_sample: bool = False) -> dict:
    """Verify the release, scan and compare keys, then publish training sample provenance."""
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    start = time.perf_counter()
    revision = config["revision"]
    raw = Path(config["raw_root"]) / revision
    interim = Path(config["interim_root"]) / revision
    resources = {
        "available_ram_before_bytes": psutil.virtual_memory().available,
        "free_disk_before_bytes": shutil.disk_usage(raw).free,
        "batch_rows": batch_size,
    }
    files = {
        name: inspect_file(raw / Path(spec["path"]).name, spec, revision)
        for name, spec in config["files"].items()
    }
    if files["train"]["physical_schema"] != files["eval"]["physical_schema"]:
        raise ValueError("Different physical schemas across splits")
    LOG.info("event=scan split=train batch_rows=%d", batch_size)
    train, keys = audit_train(raw / "train.parquet", batch_size)
    with pq.ParquetFile(raw / "eval.parquet") as evaluation:
        meta, eval_keys = audit_eval(evaluation, batch_size)
    split = compare_splits(keys, eval_keys)
    if (
        meta["invalid_date"]
        or meta["invalid_key_id"]
        or meta["duplicates"]
        or meta["missing_panel_days"]
    ):
        split["suitable"] = False
    if train["rows"] != files["train"]["rows"] or meta["rows"] != files["eval"]["rows"]:
        raise ValueError("Scanned rows do not match footer")
    scan_seconds = time.perf_counter() - start
    LOG.info("event=sampling eligible_check=complete_training_series")
    first = select_series(keys, config["sample_count"], config["seed"])
    context = {
        "source_revision": revision,
        "source_sha256": files["train"]["sha256"],
        "seed": config["seed"],
        "start": train["start"],
        "end": train["end"],
    }
    sample = write_sample(raw / "train.parquet", interim, first, batch_size, context)
    if repeat_sample:
        second = select_series(
            dict(reversed(keys.items())), config["sample_count"], config["seed"]
        )
        if first != second:
            raise ValueError("Repeated sampling changed membership")
        repeated = write_sample(
            raw / "train.parquet", interim, second, batch_size, context
        )
        if sample["sha256"] != repeated["sha256"]:
            raise ValueError("Repeated sampling changed output bytes")
    resources.update(
        {
            "validation_and_sampling_seconds": round(time.perf_counter() - start, 3),
            "integrity_and_scan_seconds": round(scan_seconds, 3),
            "peak_process_rss_bytes": peak_rss(),
            "raw_bytes": sum(f["bytes"] for f in files.values()),
            "sample_bytes": sample["bytes"],
            "validation_temp_parquet_bytes": sample["bytes"],
            "key_index_temp_disk_bytes": 0,
            "free_disk_after_bytes": shutil.disk_usage(raw).free,
        }
    )
    manifest = {
        "dataset": config["name"],
        "version": config["version"],
        "repository": config["repository"],
        "revision": revision,
        "license": config["license"],
        "files": files,
        "train": train,
        "eval_metadata": meta,
        "split": split,
        "validation_status": validation_status(train, split),
        "sample": {k: v for k, v in sample.items() if k != "series"},
        "repeat_sample_verified": repeat_sample,
        "runtime": {
            "verified_at": datetime.now(UTC).isoformat(),
            "python": platform.python_version(),
            "dependencies": {
                n: version(n) for n in ("pyarrow", "psutil", "numpy", "freshmind-ai")
            },
            "git_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "git_dirty": bool(
                subprocess.check_output(["git", "status", "--porcelain"])
            ),
            "resources": resources,
        },
    }
    write_json(interim / "dataset-manifest.json", manifest)
    return manifest
