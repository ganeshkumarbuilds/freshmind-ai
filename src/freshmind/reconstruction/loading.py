"""Verified bounded daily-array input from the authorized training prefix."""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.data.validation import matrix
from freshmind.features.history import CATEGORY, CONTEXT, KEY, SALE, STOCK
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget
from freshmind.preprocessing.loading import verify_inputs

START = pd.Timestamp("2024-03-28")
END = pd.Timestamp("2024-05-29")
DATES = pd.date_range(START, END)
CONTEXT_COLUMNS = (CATEGORY, *CONTEXT)
DEVELOPMENT_SERIES = 50000


def verify_artifact(path):
    m = json.loads((path / "manifest.json").read_text())
    if any(
        Path(n).name != n
        or n.lower() == "eval.parquet"
        or (path / n).is_symlink()
        or sha256(path / n) != digest
        for n, digest in m["physical"].items()
    ):
        raise ValueError("Reconstruction artifact checksum mismatch")
    return m


def prepare(root):
    verified = verify_inputs(root, "development", membership_cutoff=str(END.date()))
    replay = root / "data/processed/ml-v1/development-causal-replay-v1"
    prior = verify_artifact(replay)
    lineage = prior["lineage"]
    if lineage["training_sha256"] != verified["train_sha256"]:
        raise ValueError("Training checksum mismatch")
    baseline = root / "data/processed/baselines-v1" / lineage["phase7_baseline_run"]
    verify_artifact(baseline)
    if sha256(baseline / "manifest.json") != lineage["phase7_baseline_manifest_sha256"]:
        raise ValueError("Frozen membership provenance mismatch")
    members = pd.read_parquet(baseline / "membership.parquet", columns=KEY)
    if (
        len(members) != DEVELOPMENT_SERIES
        or members.duplicated().any()
        or (members < 0).any().any()
    ):
        raise ValueError("Invalid frozen membership")
    parent = root / "data/processed/reconstruction-v1"
    parent.mkdir(parents=True, exist_ok=True)
    final = parent / "source-arrays-v1"
    if final.exists():
        m = verify_artifact(final)
        if m["lineage"] != lineage:
            raise ValueError("Stale source array lineage")
        return final
    check_memory_budget(capture_snapshot(), min_available_bytes=2500000000)
    if shutil.disk_usage(parent).free < 6_000_000_000:
        raise RuntimeError("Insufficient reconstruction scratch disk")
    keys = members.store_id.to_numpy() * 100000 + members.product_id.to_numpy()
    if not np.all(np.diff(keys) > 0):
        raise ValueError("Frozen membership order invalid")
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        shape = (len(DATES), len(members))
        sales = np.lib.format.open_memmap(
            stage / "sales.npy", mode="w+", dtype=np.float64, shape=(*shape, 16)
        )
        flags = np.lib.format.open_memmap(
            stage / "flags.npy", mode="w+", dtype=np.uint8, shape=(*shape, 16)
        )
        context = np.lib.format.open_memmap(
            stage / "context.npy",
            mode="w+",
            dtype=np.float64,
            shape=(*shape, len(CONTEXT_COLUMNS)),
        )
        seen = np.zeros(shape, dtype=bool)
        try:
            path = verified["input"]["path"]
            for batch in ds.dataset(path, format="parquet").to_batches(
                columns=[
                    *KEY,
                    "dt",
                    "hours_sale",
                    "hours_stock_status",
                    *CONTEXT_COLUMNS,
                ],
                filter=(ds.field("dt") >= str(START.date()))
                & (ds.field("dt") <= str(END.date())),
                batch_size=8192,
                use_threads=False,
                batch_readahead=0,
            ):
                if not len(batch):
                    continue
                f = batch.select([*KEY, "dt", *CONTEXT_COLUMNS]).to_pandas()
                index = np.searchsorted(
                    keys, f.store_id.to_numpy() * 100000 + f.product_id.to_numpy()
                )
                day = (pd.to_datetime(f.dt) - START).dt.days.to_numpy()
                if (
                    np.any(index >= len(keys))
                    or np.any(day < 0)
                    or np.any(day >= len(DATES))
                    or not np.array_equal(
                        keys[index],
                        f.store_id.to_numpy() * 100000 + f.product_id.to_numpy(),
                    )
                    or seen[day, index].any()
                    or len(np.unique(day * len(keys) + index)) != len(index)
                ):
                    raise ValueError("Invalid or duplicate authorized daily key")
                y, ok, missing = matrix(batch["hours_sale"])
                s, valid, absent = matrix(batch["hours_stock_status"])
                if (
                    not (ok & valid).all()
                    or (missing + absent).any()
                    or not np.isfinite(y).all()
                    or (y < 0).any()
                    or not np.isin(s, [0, 1]).all()
                ):
                    raise ValueError("Invalid hourly record")
                sales[day, index] = y[:, 6:22]
                flags[day, index] = s[:, 6:22]
                context[day, index] = f[list(CONTEXT_COLUMNS)].to_numpy(dtype=float)
                seen[day, index] = True
            if not seen.all():
                raise ValueError("Incomplete authorized daily panel")
            with (
                pq.ParquetFile(replay / "labels.parquet") as label_file,
                pq.ParquetFile(replay / "scoring_metadata.parquet") as s,
            ):
                for i in range(1, len(DATES)):
                    actual = label_file.read_row_group(i - 1).to_pandas()
                    stock = s.read_row_group(i - 1).to_pandas()
                    assert actual.target_date.eq(DATES[i]).all() and actual[KEY].equals(
                        members
                    )
                    np.testing.assert_allclose(
                        sales[i].sum(1), actual[SALE], rtol=1e-12, atol=1e-12
                    )
                    np.testing.assert_array_equal(flags[i].sum(1), stock[STOCK])
            for a in (sales, flags, context):
                a.flush()
        finally:
            for a in (sales, flags, context):
                a._mmap.close()
        members.to_parquet(stage / "members.parquet", index=False)
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    lineage=lineage,
                    source_replay_sha256=sha256(replay / "manifest.json"),
                    start=str(START.date()),
                    cutoff=str(END.date()),
                    rows=int(seen.sum()),
                    physical={f.name: sha256(f) for f in stage.iterdir()},
                ),
                indent=2,
            )
        )
        stage.rename(final)
    return final
