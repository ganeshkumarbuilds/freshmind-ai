"""Synthetic chronological run through the real publication orchestration."""

import json
import shutil
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from freshmind.data.acquisition import sha256
from freshmind.features.history import CATEGORY, CONTEXT, KEY, SALE, STOCK, History
from freshmind.features.registry import registry
from freshmind.forecasting import ml_pipeline as p
from freshmind.forecasting.ml_models import make_estimator


def test_sample_orchestration_and_resume(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    (tmp_path / "configs").mkdir()
    for name in ("ml_models.toml", "baselines.toml"):
        shutil.copyfile(root / "configs" / name, tmp_path / "configs" / name)
    cfg = tomllib.loads((tmp_path / "configs/baselines.toml").read_text())
    archive = tmp_path / "data/processed/features-v1" / f"sample-{cfg['phase6_suffix']}"
    archive.mkdir(parents=True)
    members = pd.MultiIndex.from_tuples([(1, i) for i in range(100)], names=KEY)
    names = tuple(registry())
    history = History()
    daily = []
    dates = []
    features = []
    labels = []
    stocks = []

    def observed(day):
        return pd.DataFrame(
            {
                CATEGORY: 1,
                SALE: np.arange(100) / 100 + day.day % 3,
                STOCK: np.arange(100) % 17,
                **dict.fromkeys(CONTEXT, 1.0),
            },
            index=members,
        )

    for stamp in pd.date_range(p.INITIAL_HISTORY_START, p.INITIAL_HISTORY_END):
        day = stamp.date()
        frame = observed(day)
        if history.origin is not None:
            features.append(p._feature_day(history, day, members, names)[0])
        labels.append(frame[[SALE]].assign(target_date=stamp).reset_index())
        stocks.append(frame[[STOCK]].assign(target_date=stamp).reset_index())
        history.observe(day, frame)
        daily.append(frame.reset_index())
        dates.extend([stamp] * 100)
    import pyarrow as pa

    for filename, frames in [
        ("historical", features),
        ("labels", labels),
        ("eligibility", stocks),
    ]:
        with pq.ParquetWriter(
            archive / f"{filename}.parquet",
            pa.Table.from_pandas(frames[0], preserve_index=False).schema,
        ) as writer:
            for frame in frames:
                writer.write_table(pa.Table.from_pandas(frame, preserve_index=False))
    daily_file = tmp_path / "daily.parquet"
    pd.concat(daily).to_parquet(daily_file, index=False)
    (archive / "preprocessing-manifest.json").write_text("{}")
    definitions = {
        name: {**row, "data_type": "float64"} for name, row in registry().items()
    }
    (archive / "registry.json").write_text(json.dumps(definitions))
    families = {
        family: [name for name, row in definitions.items() if row["family"] == family]
        for family in {row["family"] for row in definitions.values()}
    }
    (archive / "manifest.json").write_text(
        json.dumps(
            dict(
                scope="sample",
                dataset_revision=p.REVISION,
                preprocessing_schema_version="1.0",
                feature_schema_version="1.0",
                start="2024-03-28",
                cutoff="2024-05-08",
                inference_date="2024-05-09",
                input_sha256="fixture",
                predictors=list(names),
                families=families,
                implementation_fingerprint="fixture",
                sha256={
                    file.name: sha256(file)
                    for file in archive.iterdir()
                    if file.name != "manifest.json"
                },
            )
        )
    )
    baseline = tmp_path / "data/processed/baselines-v1/sample-fixture"
    baseline.mkdir(parents=True)
    shutil.copyfile(tmp_path / "configs/baselines.toml", baseline / "frozen.toml")
    members.to_frame(index=False).to_parquet(
        baseline / "membership.parquet", index=False
    )
    pd.DataFrame(
        [
            dict(
                model=m,
                family="common",
                group="all",
                targets=2100,
                matched=2100,
                coverage_pct=100,
                wape=50,
                mae=1,
                rmse=1,
                mape=100,
                bias=0,
            )
            for m in ("ma7", "ma28", "persistence", "seasonal_naive")
        ]
    ).to_csv(baseline / "metrics.csv", index=False)
    (baseline / "manifest.json").write_text(
        json.dumps(
            dict(
                scope="sample",
                run="fixture",
                frozen_sha256=sha256(baseline / "frozen.toml"),
                lineage=dict(
                    training_sha256="train",
                    feature_manifest_sha256=sha256(archive / "manifest.json"),
                    sample_membership="fixture",
                    validation_start="2024-05-09",
                    validation_end="2024-05-29",
                ),
                output_rows={"membership": 100},
                physical={file.name: sha256(file) for file in baseline.iterdir()},
            )
        )
    )
    receipt = dict(
        output_sha256={"daily": "fixture"},
        source_sha256="train",
        artifact_path=archive.relative_to(tmp_path).as_posix(),
        configuration_fingerprint="fixture",
        implementation_fingerprint="fixture",
    )
    monkeypatch.setattr(
        p,
        "verify_inputs",
        lambda *args, **kwargs: dict(
            train_sha256="train",
            sample_membership_fingerprint="fixture",
            input={"path": tmp_path / "train.parquet"},
        ),
    )
    monkeypatch.setattr(
        p,
        "read_source",
        lambda *_: (pq.ParquetFile(daily_file), pd.Series(dates), receipt, None),
    )
    monkeypatch.setattr(p, "_implementation_fingerprint", lambda *_: "fixture")
    monkeypatch.setattr(p, "git_state", lambda *_: ("fixture", True))

    def interrupt(path, target, *_):
        if target.isoformat() == "2024-05-10":
            raise RuntimeError("fixture interruption")
        return observed(target)

    monkeypatch.setattr(p, "_read_target_day", interrupt)
    monkeypatch.setattr(
        p,
        "isolated_fit",
        lambda model, params, x, y, *args, **kwargs: make_estimator(model, params).fit(
            x, y
        ),
    )
    with pytest.raises(RuntimeError, match="fixture interruption"):
        p.build(tmp_path, "sample")
    parent = tmp_path / "data/processed/ml-v1"
    assert not list(parent.glob("sample-*"))
    assert not list(parent.glob(".stage-*")) and not list(parent.glob(".matrix-*"))
    saved = {
        f: sha256(f) for f in (parent / ".prediction-checkpoints").glob("*/arrays.npz")
    }
    assert saved
    monkeypatch.setattr(
        p, "_read_target_day", lambda path, target, *_: observed(target)
    )
    out = p.build(tmp_path, "sample")
    assert all(sha256(f) == digest for f, digest in saved.items())
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert manifest["output_rows"]["predictions"] == 16800
    preds = pd.read_parquet(out / "predictions.parquet")
    assert not preds.duplicated([*KEY, "target_date", "feature_set", "model"]).any()
    assert (
        pd.read_parquet(out / "inference_predictions.parquet")
        .target_date.eq(pd.Timestamp("2024-05-30"))
        .all()
    )
    assert pd.read_parquet(out / "labels.parquet").target_date.max() == pd.Timestamp(
        "2024-05-29"
    )
    assert pd.read_csv(out / "leaderboard.csv").coverage_pct.eq(100).all()
