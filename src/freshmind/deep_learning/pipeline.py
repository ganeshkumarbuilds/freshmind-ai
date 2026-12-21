"""Verified source loading, frozen membership, sample-first fits and atomic units."""

import hashlib
import json
import tempfile
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from freshmind.data.acquisition import sha256
from freshmind.features.history import KEY, SALE, STOCK
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget
from freshmind.reconstruction.loading import DATES, verify_artifact
from freshmind.reconstruction.pipeline import DEMAND, sample_indices

from .models import DemandLSTM
from .training import fit, predict

FOLDS = ((1, 41), (2, 48), (3, 55), (0, 62))
SOURCE = "data/processed/reconstruction-v1/development-2f3e5fabb1-94e951c371"


def load_panel(root):
    source = root / SOURCE
    receipt = verify_artifact(source)
    if (
        receipt["configuration"]["cutoff"] != "2024-05-29"
        or receipt["scope"] != "development"
    ):
        raise ValueError("Invalid causal source")
    values = np.empty((2, 63, 50000), dtype=np.float32)
    stock = np.empty((63, 50000), dtype=np.uint8)
    with pq.ParquetFile(source / "daily.parquet") as file:
        for i, date in enumerate(DATES):
            row = file.read_row_group(
                i, columns=[*KEY, "local_date", SALE, DEMAND, STOCK]
            ).to_pandas()
            if i == 0:
                members = row[KEY].copy()
            if (
                len(row) != 50000
                or row.duplicated(KEY).any()
                or not row[KEY].equals(members)
                or not row.local_date.eq(date).all()
            ):
                raise ValueError("Panel alignment failure")
            values[:, i] = row[[SALE, DEMAND]].to_numpy().T
            stock[i] = row[STOCK]
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid panel values")
    return values, stock, members, sha256(source / "manifest.json")


def stratified(values, stock, count, seed):
    # Membership is determined only from the initial inner training prefix.
    volume = values[:35].mean(0)
    exposure = stock[:35].mean(0)
    cohort = np.searchsorted([0.5, 2.0], volume) * 3 + np.searchsorted(
        [1.6, 8.0], exposure
    )
    rng = np.random.default_rng(seed)
    rank = rng.random(len(volume))
    groups = [np.flatnonzero(cohort == c) for c in range(9)]
    selected = []
    for group in groups:
        n = round(count * len(group) / len(volume))
        selected.extend(group[np.argsort(rank[group])[:n]])
    selected = np.asarray(selected, dtype=int)
    if len(selected) < count:
        remaining = np.setdiff1d(np.arange(len(volume)), selected)
        selected = np.concatenate(
            [selected, remaining[np.argsort(rank[remaining])[: count - len(selected)]]]
        )
    return np.sort(selected[:count])


def run_unit(
    output,
    experiment,
    values,
    members,
    training,
    cutoff,
    fold,
    cfg,
    source_sha,
    scope,
    inner=None,
):
    name = f"{scope}-{experiment}-fold-{fold}"
    final = output / name
    identity = dict(
        experiment=experiment,
        cutoff=cutoff,
        fold=fold,
        config=cfg,
        source_sha256=source_sha,
        membership_sha256=hashlib.sha256(training.tobytes()).hexdigest(),
        implementation_sha256=hashlib.sha256(
            b"".join(
                (Path(__file__).parent / name).read_bytes()
                for name in ("models.py", "training.py", "sequences.py", "pipeline.py")
            )
        ).hexdigest(),
        torch=torch.__version__,
        scope=scope,
    )
    if final.exists():
        receipt = verify_artifact(final)
        if receipt["identity"] != identity:
            raise ValueError("Incompatible neural checkpoint")
        return receipt
    check_memory_budget(
        capture_snapshot(), min_available_bytes=cfg["minimum_available"]
    )
    model, scale, stats = fit(values, training, cutoff, cfg, inner_end=inner)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        torch.save(
            dict(
                weights=model.state_dict(),
                optimizer=stats.pop("optimizer"),
                rng=stats.pop("rng"),
                torch_rng=stats.pop("torch_rng"),
                scale=scale,
                hidden=cfg["hidden"],
            ),
            stage / "weights.pt",
        )
        loaded = torch.load(stage / "weights.pt", weights_only=True, map_location="cpu")
        restored = DemandLSTM(cfg["hidden"])
        restored.load_state_dict(loaded["weights"])
        requested = training if scope == "sample" else np.arange(len(members))
        predictions = []
        started = time.perf_counter()
        for day in [63] if fold == 0 else range(cutoff + 1, cutoff + 8):
            pred = predict(restored, values, day, requested, scale, cfg)
            np.testing.assert_array_equal(
                pred, predict(model, values, day, requested, scale, cfg)
            )
            target = DATES[0] + pd.Timedelta(days=day)
            predictions.append(
                members.iloc[requested].assign(
                    target_date=target,
                    prediction=pred,
                    experiment=experiment,
                    fold=fold,
                    history_cutoff=target - pd.Timedelta(days=1),
                    training_cutoff=DATES[cutoff],
                )
            )
            check_memory_budget(capture_snapshot(), min_available_bytes=0)
        pd.concat(predictions, ignore_index=True).to_parquet(
            stage / "predictions.parquet", index=False
        )
        members.iloc[training].to_parquet(
            stage / "training_membership.parquet", index=False
        )
        receipt = dict(
            identity=identity,
            training_rows=cutoff * len(training),
            training_series=len(training),
            training_policy="full_population"
            if len(training) == len(members)
            else "deterministic_series_subsample",
            scale=scale,
            stats=stats,
            inference_seconds=time.perf_counter() - started,
            model_bytes=(stage / "weights.pt").stat().st_size,
            peak_rss=max(stats["peak_rss"], capture_snapshot().tree_rss_bytes),
            physical={p.name: sha256(p) for p in stage.iterdir()},
        )
        (stage / "manifest.json").write_text(json.dumps(receipt, indent=2))
        stage.rename(final)
    print(name, receipt["training_rows"], stats["seconds"], flush=True)
    return receipt


def run(root):
    cfg = tomllib.loads((root / "configs/deep_learning.toml").read_text())
    check_memory_budget(
        capture_snapshot(), min_available_bytes=cfg["minimum_available"]
    )
    values, stock, members, source_sha = load_panel(root)
    output = root / "data/processed/deep-learning-v1"
    output.mkdir(exist_ok=True)
    sample = sample_indices(root, members)
    for i, experiment in enumerate(("DL-A", "DL-B")):
        run_unit(
            output,
            experiment,
            values[i],
            members,
            sample,
            cfg["inner_cutoff"],
            1,
            cfg,
            source_sha,
            "sample",
            inner=41,
        )
    policy = output / "policy.json"
    if policy.exists():
        decision = json.loads(policy.read_text())
        if decision["source_sha256"] != source_sha or decision["config"] != cfg:
            raise ValueError("Incompatible training policy")
    else:
        probe = stratified(values[0], stock, 1000, cfg["seed"])
        _, _, stats = fit(values[0], probe, 34, cfg, max_steps=64)
        throughput = stats["examples"] / stats["seconds"]
        full_examples = 2 * sum(c for _, c in FOLDS) * len(members) * cfg["epochs"]
        projected = full_examples / throughput
        count = min(
            len(members),
            max(
                1000,
                int(len(members) * 0.65 * cfg["training_budget_seconds"] / projected),
            ),
        )
        decision = dict(
            source_sha256=source_sha,
            config=cfg,
            throughput=throughput,
            probe_examples=stats["examples"],
            probe_seconds=stats["seconds"],
            projected_full_seconds=projected,
            training_series=count,
        )
        policy.write_text(json.dumps(decision, indent=2))
    training = stratified(values[0], stock, decision["training_series"], cfg["seed"])
    for fold, cutoff in FOLDS:
        for i, experiment in enumerate(("DL-A", "DL-B")):
            run_unit(
                output,
                experiment,
                values[i],
                members,
                training,
                cutoff,
                fold,
                cfg,
                source_sha,
                "development",
            )
    return output
