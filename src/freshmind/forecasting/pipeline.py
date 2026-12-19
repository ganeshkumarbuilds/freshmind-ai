"""Chronological forecast publication and post-issue scoring."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
import tomllib
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.data.validation import matrix
from freshmind.evaluation.benchmark import metrics, score_day
from freshmind.features.history import CATEGORY, CONTEXT, KEY, SALE, STOCK, History
from freshmind.features.pipeline import read_source
from freshmind.preprocessing.loading import REVISION, SAMPLE_FILE, verify_inputs

from .baselines import END, MODELS, START, forecast, frozen_schedule, schedule


def git_state(root):
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--short"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    return revision, dirty


def extension(path, batch_size):
    if (
        path.name not in ("train.parquet", SAMPLE_FILE)
        or path.is_symlink()
        or batch_size < 1
    ):
        raise ValueError("Unapproved outcome source")
    predicate = (ds.field("dt") >= str(START)) & (ds.field("dt") <= str(END))
    parts = []
    for batch in ds.dataset(path, format="parquet").to_batches(
        columns=[*KEY, "dt", "hours_sale", "hours_stock_status"],
        filter=predicate,
        batch_size=batch_size,
        use_threads=False,
        batch_readahead=0,
        fragment_readahead=1,
    ):
        if not len(batch):
            continue
        sales, ok, missing = matrix(batch["hours_sale"])
        flags, valid, absent = matrix(batch["hours_stock_status"])
        if (
            not (ok & valid).all()
            or (missing + absent).any()
            or not np.isfinite(sales).all()
            or (sales < 0).any()
            or not np.isin(flags, [0, 1]).all()
        ):
            raise ValueError("Invalid authorized daily input")
        f = batch.select([*KEY, "dt"]).to_pandas()
        f[SALE] = sales[:, 6:22].sum(axis=1)
        f[STOCK] = flags[:, 6:22].sum(axis=1)
        parts.append(f)
    if not parts:
        raise ValueError("No authorized validation observations were found")
    data = pd.concat(parts, ignore_index=True)
    if (
        data.duplicated([*KEY, "dt"]).any()
        or data[KEY].isna().any().any()
        or (data[KEY] < 0).any().any()
        or not data.dt.between(str(START), str(END)).all()
    ):
        raise ValueError("Invalid validation date or business keys")
    return {
        d: f.drop(columns="dt").set_index(KEY).sort_index()
        for d, f in data.groupby("dt")
    }


def inputs(root, scope, cfg, batch):
    verified = verify_inputs(root, scope, membership_cutoff=END.isoformat())
    file, dates, receipt, _ = read_source(root, scope)
    if receipt["source_sha256"] != verified["train_sha256"]:
        raise ValueError("Phase 5 full-file provenance mismatch")
    with file:
        daily = file.read(columns=[*KEY, CATEGORY, SALE, STOCK]).to_pandas()
    daily["date"] = dates
    history = History()
    for stamp, frame in daily.groupby("date"):
        history.observe(
            stamp.date(),
            frame.drop(columns="date")
            .set_index(KEY)
            .assign(**dict.fromkeys(CONTEXT, np.nan)),
        )
    members = history.catalog.index
    if not members.is_unique:
        raise ValueError("Initial-history candidate membership is incompatible")
    if scope == "sample":
        if list(members) != verified["sample_series"]:
            raise ValueError("Frozen sample membership mismatch")
    elif len(members) != cfg["development_series_count"]:
        raise ValueError("Initial-history candidate membership is incompatible")
    means = daily.groupby(KEY)[SALE].mean().reindex(members)
    thresholds = means.quantile([1 / 3, 2 / 3]).to_list()
    bands = np.select(
        [means <= thresholds[0], means <= thresholds[1]],
        ["low", "middle"],
        default="high",
    )
    latest = daily.sort_values("date").groupby(KEY)[SALE].last().reindex(members)
    archive = root / "data/processed/features-v1" / f"{scope}-{cfg['phase6_suffix']}"
    meta = json.loads((archive / "manifest.json").read_bytes())
    path = archive / "inference.parquet"
    if (
        meta["scope"] != scope
        or meta["dataset_revision"] != REVISION
        or meta["preprocessing_schema_version"] != "1.0"
        or meta["feature_schema_version"] != "1.0"
        or meta["start"] != cfg["history_start"]
        or meta["cutoff"] != cfg["history_end"]
        or meta["inference_date"]
        != (pd.Timestamp(cfg["history_end"]) + pd.Timedelta(days=1)).date().isoformat()
        or meta["rows"]["inference"] != len(members)
        or not set(x[0] for x in MODELS.values()).issubset(meta["families"]["A"])
        or meta["input_sha256"] != receipt["output_sha256"]["daily"]
        or sha256(path) != meta["sha256"][path.name]
    ):
        raise ValueError("Phase 6 lineage mismatch")
    cols = [x[0] for x in MODELS.values()]
    parity_data = pd.read_parquet(path, columns=[*KEY, "target_date", *cols])
    parity_dates = pd.to_datetime(parity_data.pop("target_date"), errors="raise")
    if not parity_dates.eq(
        pd.Timestamp(cfg["history_end"]) + pd.Timedelta(days=1)
    ).all():
        raise ValueError("Phase 6 inference date mismatch")
    parity = parity_data.set_index(KEY)
    if (
        not parity.index.is_unique
        or not parity.index.equals(members)
        or np.isinf(parity.to_numpy(dtype=float)).any()
        or (parity.to_numpy(dtype=float) < 0).any()
    ):
        raise ValueError("Phase 6 inference predictors are invalid")
    lineage = dict(
        revision=REVISION,
        training_sha256=verified["train_sha256"],
        source_sha256=verified["input"]["sha256"],
        input_bytes=verified["input"]["bytes"],
        preprocessing_artifact=receipt["artifact_path"],
        preprocessing_manifest_sha256=sha256(
            root / receipt["artifact_path"] / "preprocessing-manifest.json"
        ),
        preprocessing_configuration=receipt["configuration_fingerprint"],
        preprocessing_implementation=receipt["implementation_fingerprint"],
        daily_sha256=meta["input_sha256"],
        feature_artifact=archive.name,
        feature_manifest_sha256=sha256(archive / "manifest.json"),
        feature_configuration=meta["configuration_fingerprint"],
        feature_implementation=meta["implementation_fingerprint"],
        feature_sha256=meta["sha256"][path.name],
        volume_thresholds=thresholds,
        sample_membership=verified["sample_membership_fingerprint"],
        membership_cutoff=verified["membership_cutoff"],
        validation_start=START.isoformat(),
        validation_end=END.isoformat(),
    )
    return (
        history,
        latest,
        bands,
        parity,
        lineage,
        extension(verified["input"]["path"], batch),
    )


def replay(days, history, latest, bands, parity, lineage, reveal, emit, run):
    allowed = frozen_schedule()
    if not days or len(days) > len(allowed) or days != allowed[: len(days)]:
        raise ValueError("Walk-forward dates differ from the frozen schedule")
    members = history.catalog.index.copy()
    partial = []
    timings = dict.fromkeys(MODELS, 0.0)
    emit("membership", members.to_frame(index=False))
    for fold, target in days:
        features = history.predict(target).reindex(members)
        if target == START:
            pd.testing.assert_frame_equal(features[parity.columns], parity)
        origin = target - timedelta(days=1)
        last = history.latest.reindex(members)
        preds = {}
        for model in MODELS:
            started = time.perf_counter()
            p = forecast(features, model, latest)
            timings[model] += time.perf_counter() - started
            preds[model] = p
            emit(
                "predictions",
                p.assign(
                    run=run,
                    fold=fold,
                    target_date=pd.Timestamp(target),
                    forecast_origin_date=pd.Timestamp(origin),
                    history_cutoff=pd.Timestamp(origin),
                    latest_eligible_observation_date=last,
                    staleness_days=(pd.Timestamp(origin) - last).dt.days,
                    model=model,
                    source_features=lineage["feature_artifact"],
                ).reset_index(),
            )
        keys = members.to_frame(index=False).assign(
            target_date=pd.Timestamp(target), fold=fold
        )
        emit("targets", keys)
        # This callback is the first access to this day's labels in replay.
        observed = reveal(target)
        if not observed.index.is_unique or observed.index.names != KEY:
            raise ValueError("Invalid target-label keys")
        observed = observed.loc[observed.index.intersection(members)]
        labels = observed.reindex(members)
        emit(
            "scoring",
            labels[[SALE, STOCK]]
            .assign(target_date=pd.Timestamp(target))
            .reset_index(),
        )
        partial.append(
            score_day(preds, labels, bands, features.stockout_hours_lag_1, target, fold)
        )
        latest.update(observed[SALE])
        frame = observed.assign(**dict.fromkeys(CONTEXT, np.nan))
        frame[CATEGORY] = history.catalog.reindex(frame.index)
        history.observe(target, frame)
    totals = (
        pd.concat(partial).groupby(["model", "family", "group"]).sum(numeric_only=True)
    )
    return metrics(totals).reset_index(), timings


def build(root, scope, batch_size=8192):
    root = Path(root).resolve()
    started = time.perf_counter()
    config = root / "configs/baselines.toml"
    cfg = tomllib.loads(config.read_text())
    days = schedule(cfg)
    code = hashlib.sha256()
    for package in ("forecasting", "evaluation", "features"):
        for path in sorted((root / "src/freshmind" / package).glob("*.py")):
            code.update(path.read_bytes())
    parent = root / "data/processed/baselines-v1"
    parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(parent).free
    ram = psutil.virtual_memory().available
    if scope == "development" and (free < 3_000_000_000 or ram < 2_500_000_000):
        raise RuntimeError("Insufficient measured full-run headroom")
    revision, dirty = git_state(root)
    history, latest, bands, parity, lineage, data = inputs(root, scope, cfg, batch_size)
    run = (
        f"{scope}-{sha256(config)[:12]}-{code.hexdigest()[:12]}-"
        f"{lineage['source_sha256'][:12]}-{lineage['feature_sha256'][:12]}-"
        f"{lineage['feature_manifest_sha256'][:12]}"
    )
    with tempfile.TemporaryDirectory(dir=parent) as temp, ExitStack() as stack:
        stage = Path(temp) / "result"
        stage.mkdir()
        writers = {}
        hashes = {}
        output_rows = {}

        def emit(name, frame):
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if name not in writers:
                writers[name] = stack.enter_context(
                    pq.ParquetWriter(
                        stage / f"{name}.parquet", table.schema, compression="zstd"
                    )
                )
                hashes[name] = hashlib.sha256()
            writers[name].write_table(table)
            hashes[name].update(
                pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
            )
            output_rows[name] = output_rows.get(name, 0) + len(frame)

        scores, times = replay(
            days,
            history,
            latest,
            bands,
            parity,
            lineage,
            lambda d: data[str(d)],
            emit,
            run,
        )
        stack.close()
        scores.to_csv(stage / "metrics.csv", index=False)
        shutil.copyfile(config, stage / "frozen.toml")
        physical = {p.name: sha256(p) for p in stage.iterdir()}
        artifact_bytes = {p.name: p.stat().st_size for p in stage.iterdir()}
        logical = {k: v.hexdigest() for k, v in hashes.items()}
        manifest = dict(
            run=run,
            scope=scope,
            code_revision=revision,
            worktree_dirty=dirty,
            batch_size=batch_size,
            lineage=lineage,
            frozen_sha256=sha256(config),
            code=code.hexdigest(),
            logical=logical,
            physical=physical,
            artifact_bytes=artifact_bytes,
            output_rows=output_rows,
            configuration=cfg,
            python=platform.python_version(),
            platform=platform.platform(),
            processor=platform.processor(),
            cpu_count=os.cpu_count(),
            libraries=dict(
                pandas=pd.__version__,
                pyarrow=pa.__version__,
                numpy=np.__version__,
                psutil=psutil.__version__,
            ),
            resources=dict(
                seconds=time.perf_counter() - started,
                model_seconds=times,
                peak_rss=getattr(
                    psutil.Process().memory_info(),
                    "peak_wset",
                    psutil.Process().memory_info().rss,
                ),
                free_disk_before=free,
                available_memory_before=ram,
                installed_memory=psutil.virtual_memory().total,
                staged_bytes=sum(p.stat().st_size for p in stage.iterdir()),
                source_bytes=lineage["input_bytes"],
            ),
        )
        final = parent / run
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        if final.exists():
            previous = json.loads((final / "manifest.json").read_bytes())
            if (
                previous["logical"] != logical
                or previous["physical"] != physical
                or any(sha256(final / n) != v for n, v in physical.items())
            ):
                raise ValueError("Inconsistent or corrupted existing benchmark")
        else:
            stage.rename(final)
    return final
