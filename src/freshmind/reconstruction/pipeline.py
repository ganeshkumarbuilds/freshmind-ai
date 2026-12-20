"""Synthetic masking selection and versioned hourly/daily reconstruction."""

import hashlib
import json
import platform
import tempfile
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.evaluation.benchmark import components, metrics
from freshmind.features.history import KEY, SALE, STOCK
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget

from .history import METHODS, HourlyHistory, synthetic_mask
from .loading import CONTEXT_COLUMNS, DATES, prepare, verify_artifact

DEMAND = "reconstructed_demand"


def configuration(root):
    path = root / "configs/demand_reconstruction.toml"
    cfg = tomllib.loads(path.read_text())
    if (
        cfg["start"],
        cfg["cutoff"],
        cfg["inference_date"],
        cfg["inner_start"],
        cfg["inner_end"],
        cfg["alpha"],
        cfg["max_tree_rss"],
        cfg["minimum_available_ram"],
        cfg["methods"],
    ) != (
        "2024-03-28",
        "2024-05-29",
        "2024-05-30",
        "2024-05-02",
        "2024-05-08",
        10.0,
        2500000000,
        2500000000,
        list(METHODS),
    ):
        raise ValueError("Incompatible reconstruction experiment configuration")
    return cfg, sha256(path)


def sample_indices(root, members):
    folder = root / "data/processed/baselines-v1"
    candidates = []
    for path in folder.glob("sample-*/manifest.json"):
        m = json.loads(path.read_text())
        if m.get("lineage", {}).get("membership_cutoff") == "2024-05-29":
            candidates.append(path)
    if not candidates:
        raise ValueError("Frozen sample unavailable")
    path = sorted(candidates)[-1]
    m = verify_artifact(path.parent)
    sample = pd.read_parquet(path.parent / "membership.parquet", columns=KEY)
    idx = pd.MultiIndex.from_frame(members).get_indexer(
        pd.MultiIndex.from_frame(sample)
    )
    if len(idx) != 100 or (idx < 0).any() or len(np.unique(idx)) != 100:
        raise ValueError("Invalid frozen sample membership")
    return np.sort(idx)


def select_method(sales, flags, products, indices, cfg):
    h = HourlyHistory(
        products, cfg["lookback_days"], cfg["minimum_support"], cfg["batch_size"]
    )
    totals = {}
    for i, stamp in enumerate(DATES):
        if stamp > pd.Timestamp(cfg["inner_end"]):
            break
        day = stamp.date()
        y = np.array(sales[i])
        s = np.array(flags[i], dtype=bool)
        if stamp >= pd.Timestamp(cfg["inner_start"]):
            actual = y[indices].copy()
            masked, extra = synthetic_mask(actual, s[indices], cfg["seed"] + i)
            combined = s[indices] | extra
            support_prior = np.zeros(actual.shape, dtype=int)
            past_volume = np.zeros(actual.shape, dtype=float)
            for _, values in h.days:
                support_prior += np.isfinite(values[indices])
                past_volume += np.nan_to_num(values[indices], nan=0.0)
            daily_support = support_prior.sum(axis=1)
            volume = np.divide(
                past_volume.sum(axis=1) * 16,
                daily_support,
                out=np.zeros(len(indices)),
                where=daily_support > 0,
            )
            severity = np.divide(
                masked, actual, out=np.zeros_like(actual), where=actual > 0
            )
            groups = {
                "all": extra,
                "fully_masked": extra & (severity == 0),
                "partial": extra & (severity > 0),
                "quarter_retained": extra & np.isclose(severity, 0.25),
                "half_retained": extra & np.isclose(severity, 0.5),
                "volume_low": extra & (volume[:, None] < 0.5),
                "volume_medium": extra
                & (volume[:, None] >= 0.5)
                & (volume[:, None] < 2),
                "volume_high": extra & (volume[:, None] >= 2),
                "morning": extra & (np.arange(16) < 8),
                "afternoon": extra & (np.arange(16) >= 8),
                "low_support": extra & (support_prior < cfg["minimum_support"]),
                "supported": extra & (support_prior >= cfg["minimum_support"]),
            }
            for method in ("none", *METHODS):
                r = (
                    h.reconstruct(day, masked, combined, method, indices)
                    if method != "none"
                    else None
                )
                estimate = masked if r is None else r.central
                for cohort, mask in groups.items():
                    if not mask.any():
                        continue
                    val = components(actual[mask], estimate[mask]).sum()
                    val["over"] = (estimate[mask] > actual[mask]).sum()
                    val["under"] = (estimate[mask] < actual[mask]).sum()
                    val["interval_hits"] = (
                        (
                            (actual[mask] >= r.lower[mask])
                            & (actual[mask] <= r.upper[mask])
                        ).sum()
                        if r is not None
                        else (actual[mask] == masked[mask]).sum()
                    )
                    val["lost_abs_error"] = np.abs(estimate[mask] - actual[mask]).sum()
                    val["reconstructed"] = ((estimate > masked) & mask).sum()
                    totals[(method, cohort)] = totals.get((method, cohort), 0) + val
            y[indices] = masked
            s[indices] = combined
        h.observe(day, y, s)
    records = []
    for (method, cohort), val in totals.items():
        row = metrics(val.to_frame().T).iloc[0].to_dict()
        row.update(
            method=method,
            cohort=cohort,
            over_pct=100 * val.over / val.matched,
            under_pct=100 * val.under / val.matched,
            interval_coverage_pct=100 * val.interval_hits / val.matched,
            reconstruction_coverage_pct=100 * val.reconstructed / val.matched,
        )
        records.append(row)
    report = pd.DataFrame(records)
    candidates = report[(report.cohort == "all") & report.method.isin(METHODS)].copy()
    candidates["order"] = candidates.method.map({m: i for i, m in enumerate(METHODS)})
    chosen = candidates.sort_values(["wape", "mae", "order"]).iloc[0].method
    return str(chosen), report


def reconstruct(root, scope):
    started = time.perf_counter()
    cfg, config_sha = configuration(root)
    source = prepare(root)
    source_m = verify_artifact(source)
    members = pd.read_parquet(source / "members.parquet")
    sample = sample_indices(root, members)
    y = np.load(source / "sales.npy", mmap_mode="r", allow_pickle=False)
    s = np.load(source / "flags.npy", mmap_mode="r", allow_pickle=False)
    context = np.load(source / "context.npy", mmap_mode="r", allow_pickle=False)
    parent = source.parent
    code = hashlib.sha256(
        b"".join(
            (Path(__file__).parent / name).read_bytes()
            for name in ("__init__.py", "history.py", "loading.py", "pipeline.py")
        )
    ).hexdigest()
    suffix = f"{config_sha[:10]}-{code[:10]}"
    final = parent / f"{scope}-{suffix}"
    if final.exists():
        verify_artifact(final)
        return final
    check_memory_budget(
        capture_snapshot(), min_available_bytes=cfg["minimum_available_ram"]
    )
    if scope == "development":
        sample_path = parent / f"sample-{suffix}"
        sm = verify_artifact(sample_path)
        method = sm["method"]
        synthetic = pd.read_csv(sample_path / "synthetic-metrics.csv")
        indices = np.arange(len(members))
    elif scope == "sample":
        method, synthetic = select_method(
            y, s, members.product_id.to_numpy(), sample, cfg
        )
        indices = sample
    else:
        raise ValueError("Unknown reconstruction scope")
    chosen = members.iloc[indices].reset_index(drop=True)
    h = HourlyHistory(
        members.product_id.to_numpy(),
        cfg["lookback_days"],
        cfg["minimum_support"],
        cfg["batch_size"],
    )
    total = dict(
        observed=0.0,
        estimated=0.0,
        lost=0.0,
        flagged=0,
        reconstructed=0,
        hourly_rows=0,
        daily_rows=0,
    )
    levels = np.zeros(6, dtype=np.int64)
    peak = 0
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        synthetic.to_csv(stage / "synthetic-metrics.csv", index=False)
        writers = {}
        try:
            for i, stamp in enumerate(DATES):
                day = stamp.date()
                sales = y[i, indices]
                flags = s[i, indices].astype(bool)
                r = h.reconstruct(day, sales, flags, method, indices)
                if (
                    not np.isfinite(r.central).all()
                    or not np.all(r.upper >= r.central)
                    or not np.all(r.central >= r.lower)
                    or not np.all(r.lower >= sales)
                    or not np.array_equal(r.central[~flags], sales[~flags])
                ):
                    raise ValueError("Reconstruction invariant failed")
                lost = r.central - sales
                daily = chosen.assign(
                    local_date=stamp,
                    **{
                        SALE: sales.sum(1),
                        DEMAND: r.central.sum(1),
                        "estimated_lost_demand": lost.sum(1),
                        "lower_demand": r.lower.sum(1),
                        "upper_demand": r.upper.sum(1),
                        STOCK: flags.sum(1),
                        "reconstructed_hours": (lost > 0).sum(1),
                        "supported_hours": ((r.fallback != 4) & flags).sum(1),
                        "insufficient_hours": (r.fallback == 4).sum(1),
                        "historical_support": r.support.sum(1),
                        "uncertainty_width": (r.upper - r.lower).sum(1),
                    },
                )
                for n, col in enumerate(CONTEXT_COLUMNS):
                    daily[col] = context[i, indices, n]
                for level in range(1, 6):
                    daily[f"fallback_{level}_hours"] = (r.fallback == level).sum(1)
                for start in range(0, len(indices), cfg["batch_size"]):
                    stop = min(start + cfg["batch_size"], len(indices))
                    sl = slice(start, stop)
                    frame = pd.DataFrame(
                        {
                            name: np.repeat(chosen[name].to_numpy()[sl], 16)
                            for name in KEY
                        }
                    )
                    frame = frame.assign(
                        local_date=stamp,
                        hour=np.tile(np.arange(6, 22, dtype=np.uint8), stop - start),
                        observed_sales=sales[sl].ravel(),
                        stockout=flags[sl].ravel(),
                        estimated_demand=r.central[sl].ravel(),
                        estimated_lost_demand=lost[sl].ravel(),
                        lower=r.lower[sl].ravel(),
                        upper=r.upper[sl].ravel(),
                        method=method,
                        support=r.support[sl].ravel(),
                        fallback=r.fallback[sl].ravel(),
                        dispersion=r.dispersion[sl].ravel(),
                        history_cutoff=stamp - pd.Timedelta(days=1),
                    )
                    table = pa.Table.from_pandas(frame, preserve_index=False)
                    if "hourly" not in writers:
                        writers["hourly"] = pq.ParquetWriter(
                            stage / "hourly.parquet", table.schema, compression="zstd"
                        )
                    writers["hourly"].write_table(table)
                table = pa.Table.from_pandas(daily, preserve_index=False)
                if "daily" not in writers:
                    writers["daily"] = pq.ParquetWriter(
                        stage / "daily.parquet", table.schema, compression="zstd"
                    )
                writers["daily"].write_table(table)
                for key, value in dict(
                    observed=sales.sum(),
                    estimated=r.central.sum(),
                    lost=lost.sum(),
                    flagged=flags.sum(),
                    reconstructed=(lost > 0).sum(),
                    hourly_rows=sales.size,
                    daily_rows=len(sales),
                ).items():
                    total[key] += float(value)
                levels += np.bincount(r.fallback.ravel(), minlength=6)
                h.observe(day, y[i], s[i])
                snapshot = capture_snapshot()
                check_memory_budget(snapshot, min_available_bytes=0)
                peak = max(peak, snapshot.tree_rss_bytes)
                print(f"{scope} reconstructed {day}", flush=True)
        finally:
            for writer in writers.values():
                writer.close()
        manifest = dict(
            scope=scope,
            method=method,
            configuration=cfg,
            configuration_sha256=config_sha,
            implementation_sha256=code,
            source_sha256=sha256(source / "manifest.json"),
            lineage=source_m["lineage"],
            rows=total,
            fallback_counts=levels.tolist(),
            runtime_seconds=time.perf_counter() - started,
            peak_tree_rss=peak,
            python=platform.python_version(),
            numpy=np.__version__,
            physical={f.name: sha256(f) for f in stage.iterdir()},
        )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(final)
    for a in (y, s, context):
        a._mmap.close()
    return final
