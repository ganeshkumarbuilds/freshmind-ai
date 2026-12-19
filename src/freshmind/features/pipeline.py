"""Publish verified daily, origin-known feature rows in chronological partitions."""

import hashlib
import json
import shutil
import tempfile
import time
import tomllib
from contextlib import ExitStack
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.eda.loading import REVISION
from freshmind.preprocessing.schema import DAILY_SCHEMA

from .history import CATEGORY, CONTEXT, KEY, SALE, STOCK, History
from .registry import registry

START = date(2024, 3, 28)
END = date(2024, 5, 8)
ONE = timedelta(days=1)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_source(root, scope):
    config = root / "configs/features.toml"
    pin = tomllib.loads(config.read_text())[scope]
    base = root / "data/processed/freshretailnet-50k" / REVISION / "schema-1.0"
    folder = base / pin["directory"]
    manifest = folder / "preprocessing-manifest.json"
    path = folder / "daily.parquet"
    for item in (manifest, path):
        if (
            item.resolve() != item
            or not item.is_relative_to(base)
            or not base.is_relative_to(root)
        ):
            raise ValueError("Unapproved artifact path")
    if sha256(manifest) != pin["manifest_sha256"]:
        raise ValueError("Incompatible preprocessing manifest")
    m = json.loads(manifest.read_bytes())
    if (
        m["scope"],
        m["source_revision"],
        m["schema_version"],
        m["cutoff"],
        m["artifact_path"],
    ) != (scope, REVISION, "1.0", END.isoformat(), folder.relative_to(root).as_posix()):
        raise ValueError("Invalid source lineage")
    if sha256(path) != m["output_sha256"]["daily"]:
        raise ValueError("Daily checksum mismatch")
    file = pq.ParquetFile(path)
    if (
        file.schema_arrow != DAILY_SCHEMA
        or file.metadata.num_rows != m["output_rows"]["daily"]
    ):
        file.close()
        raise ValueError("Incompatible daily schema or count")
    dates = pd.Series(file.read(columns=["local_date"]).column(0).to_numpy())
    if (
        dates.isna().any()
        or not dates.between(pd.Timestamp(START), pd.Timestamp(END)).all()
    ):
        file.close()
        raise ValueError("Out-of-prefix date")
    return file, dates, m, sha256(config)


def build(root: Path, scope: str, batch_size=10000):
    root = root.resolve()
    started = time.perf_counter()
    file, dates, m, config_hash = read_source(root, scope)
    cols = [*KEY, CATEGORY, SALE, STOCK, *CONTEXT]
    # Only the projected daily prefix is resident. Gather one date at a time.
    with file:
        table = pa.Table.from_batches(
            list(file.iter_batches(columns=cols, batch_size=batch_size))
        )
    groups = dates.groupby(dates).indices
    definitions = registry()
    source_hash = digest(
        b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
    )
    parent = root / "data/processed/features-v1"
    parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(parent).free
    final = parent / f"{scope}-{config_hash[:10]}-{source_hash[:12]}"
    history = History()
    rows = {}
    hashes = {}
    missing = {}
    daily = []
    with tempfile.TemporaryDirectory(dir=parent) as temp, ExitStack() as stack:
        stage = Path(temp) / "run"
        stage.mkdir()
        writers = {}

        def emit(name, frame):
            output = pa.Table.from_pandas(frame.reset_index(), preserve_index=False)
            if name not in writers:
                writers[name] = stack.enter_context(
                    pq.ParquetWriter(
                        stage / f"{name}.parquet", output.schema, compression="zstd"
                    )
                )
                hashes[name] = hashlib.sha256()
            writers[name].write_table(output)
            hashes[name].update(
                pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
            )
            rows[name] = rows.get(name, 0) + len(frame)

        for stamp in pd.date_range(START, END + ONE):
            target = stamp.date()
            frame = None
            if stamp not in groups and target <= END:
                continue
            if stamp in groups:
                frame = (
                    table.take(groups[stamp]).to_pandas().set_index(KEY).sort_index()
                )
                if (
                    not frame.index.is_unique
                    or frame.index.to_frame(index=False).isna().any().any()
                    or (frame.index.to_frame(index=False) < 0).any().any()
                ):
                    raise ValueError("Invalid or duplicate business key")
            if history.origin is not None:
                pred = history.predict(target)
                if target <= END:
                    pred = (
                        pred.loc[pred.index.intersection(frame.index)]
                        if frame is not None
                        else pred.iloc[:0]
                    )
                pred = pred.loc[:, list(definitions)]
                if np.isinf(pred.to_numpy(dtype=float)).any():
                    raise ValueError("Nonfinite predictor")
                for col in pred:
                    definitions[col]["data_type"] = str(pred[col].dtype)
                if target <= END:
                    missing = {
                        col: missing.get(col, 0) + int(v)
                        for col, v in pred.isna().sum().items()
                    }
                    daily.append(
                        dict(
                            date=str(target),
                            eligible=len(pred),
                            warmup=int((pred.sales_count_28 < 28).sum()),
                        )
                    )
                pred["target_date"] = stamp
                pred["forecast_origin_date"] = stamp - pd.Timedelta(days=1)
                pred["history_cutoff"] = pred["forecast_origin_date"]
                pred["latest_eligible_observation_date"] = history.latest.reindex(
                    pred.index
                )
                if target > END and "historical" not in writers:
                    emit("historical", pred.iloc[:0])
                emit("historical" if target <= END else "inference", pred)
            if frame is not None:
                label = frame[[SALE]].assign(target_date=stamp)
                emit("labels", label)
                emit("eligibility", frame[[STOCK]].assign(target_date=stamp))
                history.observe(target, frame)
        stack.close()
        (stage / "registry.json").write_text(json.dumps(definitions, indent=2))
        physical = {p.name: sha256(p) for p in stage.iterdir()}
        manifest = dict(
            scope=scope,
            dataset_revision=REVISION,
            preprocessing_schema_version="1.0",
            feature_schema_version="1.0",
            configuration_fingerprint=config_hash,
            implementation_fingerprint=source_hash,
            input_sha256=m["output_sha256"]["daily"],
            start=str(START),
            cutoff=str(END),
            inference_date=str(END + ONE),
            predictors=list(definitions),
            families={
                family: [c for c, v in definitions.items() if v["family"] == family]
                for family in sorted({v["family"] for v in definitions.values()})
            },
            rows=rows,
            unavailable_history=rows["labels"] - rows["historical"],
            missing=missing,
            daily_support=daily,
            logical={n: h.hexdigest() for n, h in hashes.items()},
            sha256=physical,
            runtime_seconds=time.perf_counter() - started,
            peak_memory_bytes=getattr(
                psutil.Process().memory_info(),
                "peak_wset",
                psutil.Process().memory_info().rss,
            ),
            free_disk_before=free,
        )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        if final.exists():
            prior = json.loads((final / "manifest.json").read_bytes())
            if (
                prior["logical"] != manifest["logical"]
                or prior["sha256"] != physical
                or any(sha256(final / n) != v for n, v in physical.items())
            ):
                raise ValueError("Published artifact mismatch")
        else:
            stage.rename(final)
    return final
