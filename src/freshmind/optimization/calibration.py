"""Frozen champions, chronological calibration replay and independent labels."""

import json
import tempfile
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch

from freshmind.data.acquisition import sha256
from freshmind.data.validation import matrix
from freshmind.deep_learning.models import DemandLSTM
from freshmind.deep_learning.training import predict
from freshmind.features.history import CATEGORY, CONTEXT, KEY, SALE, STOCK, History
from freshmind.forecasting.inference import load_bundle, predict_batch
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget
from freshmind.preprocessing.loading import verify_inputs
from freshmind.reconstruction.forecasting import GROUP_A
from freshmind.reconstruction.history import HourlyHistory
from freshmind.reconstruction.loading import CONTEXT_COLUMNS, DATES, verify_artifact
from freshmind.reconstruction.pipeline import DEMAND, sample_indices

from .uncertainty import cohort_codes

BASE = "data/processed/reconstruction-v1"
SOURCE = BASE + "/development-2f3e5fabb1-94e951c371"
RIDGE = "data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94/fold-0-A-ridge"
LSTM = "data/processed/deep-learning-v1/development-DL-B-fold-0"
CALIBRATION_DATES = pd.date_range("2024-05-30", "2024-06-05")
INFERENCE = pd.Timestamp("2024-06-06")


def configuration(root):
    cfg = tomllib.loads((root / "configs/inventory_optimization.toml").read_text())
    if (
        cfg["calibration_start"],
        cfg["calibration_end"],
        cfg["inference_date"],
        cfg["model_training_cutoff"],
        cfg["max_tree_rss"],
        cfg["minimum_available_ram"],
    ) != (
        "2024-05-30",
        "2024-06-05",
        "2024-06-06",
        "2024-05-29",
        2500000000,
        2500000000,
    ):
        raise ValueError("Invalid frozen calibration boundaries")
    return cfg


def read_day(path, day, members):
    if (
        pd.Timestamp(day) not in CALIBRATION_DATES
        or Path(path).name.lower() != "train.parquet"
    ):
        raise ValueError("Unauthorized calibration outcome")
    keys = members.store_id.to_numpy() * 100000 + members.product_id.to_numpy()
    n = len(keys)
    sales = np.zeros((n, 16))
    flags = np.zeros((n, 16), dtype=np.uint8)
    context = np.zeros((n, len(CONTEXT_COLUMNS)))
    seen = np.zeros(n, bool)
    for batch in ds.dataset(path, format="parquet").to_batches(
        columns=[*KEY, "dt", "hours_sale", "hours_stock_status", *CONTEXT_COLUMNS],
        filter=ds.field("dt") == str(pd.Timestamp(day).date()),
        batch_size=8192,
        use_threads=False,
        batch_readahead=0,
    ):
        if not len(batch):
            continue
        f = batch.select([*KEY, "dt", *CONTEXT_COLUMNS]).to_pandas()
        k = f.store_id.to_numpy() * 100000 + f.product_id.to_numpy()
        idx = np.searchsorted(keys, k)
        if (
            (idx >= n).any()
            or not np.array_equal(keys[idx], k)
            or seen[idx].any()
            or len(np.unique(idx)) != len(idx)
            or not f.dt.eq(str(pd.Timestamp(day).date())).all()
        ):
            raise ValueError("Calibration membership mismatch")
        y, ok, missing = matrix(batch["hours_sale"])
        s, valid, absent = matrix(batch["hours_stock_status"])
        if (
            not (ok & valid).all()
            or (missing + absent).any()
            or not np.isfinite(y).all()
            or (y < 0).any()
            or not np.isin(s, [0, 1]).all()
        ):
            raise ValueError("Invalid calibration hourly values")
        sales[idx] = y[:, 6:22]
        flags[idx] = s[:, 6:22]
        context[idx] = f[list(CONTEXT_COLUMNS)].to_numpy(dtype=float)
        seen[idx] = True
    if not seen.all():
        raise ValueError("Incomplete calibration day")
    return sales, flags, context


def replay(root):
    cfg = configuration(root)
    parent = root / "data/processed/inventory-v1"
    parent.mkdir(exist_ok=True)
    final = parent / "calibration"
    config_hash = sha256(root / "configs/inventory_optimization.toml")
    source = root / SOURCE
    rm = verify_artifact(source)
    arr = root / BASE / "source-arrays-v1"
    verify_artifact(arr)
    ridge = root / RIDGE
    lstm = root / LSTM
    ra = verify_artifact(ridge)
    rb = verify_artifact(lstm)
    identity = dict(
        config_sha256=config_hash,
        source_sha256=sha256(source / "manifest.json"),
        ridge_sha256=sha256(ridge / "manifest.json"),
        lstm_sha256=sha256(lstm / "manifest.json"),
        implementation_sha256=sha256(Path(__file__)),
        policy_implementation={
            name: sha256(Path(__file__).parent / name)
            for name in (
                "inventory.py",
                "uncertainty.py",
                "simulation.py",
                "pipeline.py",
            )
        },
        dataset_revision=rm["lineage"]["dataset_revision"],
        membership_fingerprint=rm["lineage"]["membership_fingerprint"],
    )
    if final.exists():
        if verify_artifact(final)["identity"] != identity:
            raise ValueError("Incompatible calibration checkpoint")
        return final
    check_memory_budget(
        capture_snapshot(), min_available_bytes=cfg["minimum_available_ram"]
    )
    # Freeze the configuration and model fingerprints before opening new outcomes.
    frozen = parent / "frozen-calibration.json"
    if frozen.exists():
        if json.loads(frozen.read_text()) != identity:
            raise ValueError("Calibration protocol changed")
    else:
        frozen.write_text(json.dumps(identity, indent=2))
    if ra["training_rows"] != 3100000 or rb["training_rows"] != 3100000:
        raise ValueError("Final model refit mismatch")
    bundle = load_bundle(ridge / "model.joblib", GROUP_A, expected_scope="development")
    if bundle.metadata["training_cutoff"] != "2024-05-29":
        raise ValueError("Ridge cutoff mismatch")
    weights = torch.load(lstm / "weights.pt", weights_only=True, map_location="cpu")
    model = DemandLSTM(weights["hidden"])
    model.load_state_dict(weights["weights"])
    torch.set_num_threads(1)
    history = History()
    daily_values = []
    members = pd.read_parquet(arr / "members.parquet", columns=KEY)
    hourly = HourlyHistory(members.product_id.to_numpy())
    y = np.load(arr / "sales.npy", mmap_mode="r", allow_pickle=False)
    s = np.load(arr / "flags.npy", mmap_mode="r", allow_pickle=False)
    try:
        with pq.ParquetFile(source / "daily.parquet") as file:
            for i, day in enumerate(DATES):
                frame = file.read_row_group(
                    i, columns=[*KEY, SALE, STOCK, CATEGORY, *CONTEXT, DEMAND]
                ).to_pandas()
                if not frame[KEY].equals(members):
                    raise ValueError("Historical membership mismatch")
                daily_values.append(frame[DEMAND].to_numpy(dtype=np.float32))
                if i >= 35:
                    history.observe(day.date(), frame.set_index(KEY))
                    hourly.observe(day.date(), y[i], s[i])
    finally:
        y._mmap.close()
        s._mmap.close()
    started = time.perf_counter()
    predictions = []
    labels = []
    parity = {}
    peak = 0
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        for day in [*CALIBRATION_DATES, INFERENCE]:
            frame = history.predict(day.date())
            if not frame.reset_index()[KEY].equals(members):
                raise ValueError("Prediction membership mismatch")
            a, _ = predict_batch(bundle, frame.loc[:, list(GROUP_A)])
            panel = np.stack(daily_values)
            b = predict(
                model,
                panel,
                len(panel),
                np.arange(len(members)),
                weights["scale"],
                rb["identity"]["config"],
            )
            cohort = cohort_codes(
                frame.sales_mean_28.to_numpy(), frame.stockout_fraction_28.to_numpy()
            )
            forecast = pd.concat(
                [
                    members.assign(
                        target_date=day,
                        model=name,
                        prediction=value,
                        cohort=cohort,
                        history_cutoff=day - pd.Timedelta(days=1),
                        forecast_origin_date=day - pd.Timedelta(days=1),
                        training_cutoff=pd.Timestamp("2024-05-29"),
                        model_version=version,
                    )
                    for name, value, version in [
                        ("A", a, ra["physical"]["model.joblib"]),
                        ("DL-B", b, rb["physical"]["weights.pt"]),
                    ]
                ],
                ignore_index=True,
            )
            if day == CALIBRATION_DATES[0]:
                for name, value, path in [("A", a, ridge), ("DL-B", b, lstm)]:
                    previous = pd.read_parquet(
                        path / "predictions.parquet", columns=[*KEY, "prediction"]
                    )
                    previous = members.merge(previous, on=KEY, validate="one_to_one")
                    np.testing.assert_allclose(
                        value, previous.prediction, rtol=1e-6, atol=1e-7
                    )
                    parity[name] = float(np.max(np.abs(value - previous.prediction)))
                sample = sample_indices(root, members)
                assert (
                    len(sample) == 100
                    and np.isfinite(a[sample]).all()
                    and np.isfinite(b[sample]).all()
                )
                # Only after May 30 forecast parity is established verify the authorized input.
                verified = verify_inputs(
                    root, "development", membership_cutoff="2024-06-05"
                )
                if verified["train_sha256"] != rm["lineage"]["training_sha256"]:
                    raise ValueError("Pinned training checksum mismatch")
            forecast.to_parquet(
                stage / f"predictions-{day.date()}.parquet", index=False
            )
            if day == INFERENCE:
                break
            predictions.append(forecast)
            sales, flags, context = read_day(verified["input"]["path"], day, members)
            reconstructed = hourly.reconstruct(
                day.date(), sales, flags.astype(bool), "median"
            )
            observed = members.assign(
                **{
                    SALE: sales.sum(1),
                    STOCK: flags.sum(1),
                    DEMAND: reconstructed.central.sum(1),
                },
                target_date=day,
                lower_demand=reconstructed.lower.sum(1),
                upper_demand=reconstructed.upper.sum(1),
            )
            for n, col in enumerate(CONTEXT_COLUMNS):
                observed[col] = context[:, n]
            observed.to_parquet(stage / f"labels-{day.date()}.parquet", index=False)
            labels.append(observed)
            history.observe(day.date(), observed.set_index(KEY))
            hourly.observe(day.date(), sales, flags)
            daily_values.append(observed[DEMAND].to_numpy(dtype=np.float32))
            snapshot = capture_snapshot()
            check_memory_budget(snapshot, min_available_bytes=0)
            peak = max(peak, snapshot.tree_rss_bytes)
            print(f"Calibrated chronological replay {day.date()}", flush=True)
        pd.concat(predictions, ignore_index=True).to_parquet(
            stage / "predictions.parquet", index=False
        )
        pd.concat(labels, ignore_index=True).to_parquet(
            stage / "labels.parquet", index=False
        )
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    identity=identity,
                    calibration_dates=[str(d.date()) for d in CALIBRATION_DATES],
                    prediction_rows=700000,
                    label_rows=350000,
                    inference_rows=100000,
                    may30_parity=parity,
                    seconds=time.perf_counter() - started,
                    peak_rss=peak,
                    physical={p.name: sha256(p) for p in stage.iterdir()},
                ),
                indent=2,
            )
        )
        stage.rename(final)
    return final
