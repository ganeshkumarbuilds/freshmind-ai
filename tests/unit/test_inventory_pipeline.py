import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from freshmind.data.acquisition import sha256
from freshmind.features.history import KEY, SALE, STOCK
from freshmind.reconstruction.loading import CONTEXT_COLUMNS, DATES, verify_artifact
from freshmind.reconstruction.pipeline import DEMAND


def manifest(folder, **fields):
    (folder / "manifest.json").write_text(
        json.dumps(
            dict(
                fields,
                physical={
                    p.name: sha256(p)
                    for p in folder.iterdir()
                    if p.name != "manifest.json"
                },
            )
        )
    )


def config(root):
    path = root / "configs"
    path.mkdir()
    path.joinpath("inventory_optimization.toml").write_text(
        (
            Path(__file__).resolve().parents[2] / "configs/inventory_optimization.toml"
        ).read_text()
    )


def write_groups(path, frames):
    tables = [pa.Table.from_pandas(f, preserve_index=False) for f in frames]
    with pq.ParquetWriter(path, tables[0].schema) as writer:
        for table in tables:
            writer.write_table(table)


def test_read_day_cutoff(tmp_path):
    pytest.importorskip("torch")
    from freshmind.optimization.calibration import read_day

    members = pd.DataFrame(dict(store_id=[1, 2], product_id=[3, 4]))
    records = []
    for day in ("2024-06-05", "2024-06-06"):
        for row in members.itertuples(index=False):
            records.append(
                dict(
                    store_id=row.store_id,
                    product_id=row.product_id,
                    dt=day,
                    hours_sale=[1.0] * 24 if day == "2024-06-05" else [-9.0] * 24,
                    hours_stock_status=[0] * 24,
                    **{col: 1.0 for col in CONTEXT_COLUMNS},
                )
            )
    path = tmp_path / "train.parquet"
    pd.DataFrame(records).to_parquet(path, index=False)
    y, s, c = read_day(path, "2024-06-05", members)
    assert (
        y.shape == (2, 16)
        and y.sum() == 32
        and s.sum() == 0
        and c.shape == (2, len(CONTEXT_COLUMNS))
    )
    with pytest.raises(ValueError, match="Unauthorized"):
        read_day(path, "2024-06-06", members)
    with pytest.raises(ValueError, match="Unauthorized"):
        read_day(tmp_path / "eval.parquet", "2024-06-05", members)
    with pytest.raises(ValueError, match="Incomplete"):
        read_day(path, "2024-06-04", members)


def fixture_panel(root):
    from freshmind.optimization.calibration import BASE, LSTM, RIDGE, SOURCE

    config(root)
    members = pd.DataFrame(dict(store_id=np.arange(100), product_id=np.arange(100)))
    source = root / SOURCE
    source.mkdir(parents=True)
    daily = members.assign(
        **{
            SALE: 1.0,
            DEMAND: 1.0,
            STOCK: 0,
            "lower_demand": 1.0,
            "upper_demand": 1.0,
            "insufficient_hours": 0,
            **{col: 1.0 for col in CONTEXT_COLUMNS},
        }
    )
    write_groups(
        source / "daily.parquet", [daily.assign(local_date=day) for day in DATES]
    )
    manifest(
        source,
        lineage=dict(
            dataset_revision="fixture",
            membership_fingerprint="fixture",
            training_sha256="fixture",
            phase7_baseline_run="fixture",
        ),
    )
    arr = root / BASE / "source-arrays-v1"
    arr.mkdir()
    members.to_parquet(arr / "members.parquet", index=False)
    np.save(arr / "sales.npy", np.full((63, 100, 16), 1 / 16))
    np.save(arr / "flags.npy", np.zeros((63, 100, 16), dtype=np.uint8))
    manifest(arr)
    for path, name in [(root / RIDGE, "model.joblib"), (root / LSTM, "weights.pt")]:
        path.mkdir(parents=True)
        (path / name).write_bytes(b"fixture")
        members.assign(
            target_date=pd.Timestamp("2024-05-30"), prediction=1.0
        ).to_parquet(path / "predictions.parquet", index=False)
        manifest(path, training_rows=3100000, identity={"config": {}})
    return members


def test_chronological_replay_order(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from freshmind.optimization import calibration as c

    members = fixture_panel(tmp_path)
    monkeypatch.setattr(
        c,
        "load_bundle",
        lambda *a, **k: SimpleNamespace(metadata={"training_cutoff": "2024-05-29"}),
    )
    monkeypatch.setattr(
        c, "predict_batch", lambda *a, **k: (np.ones(100), np.zeros(100, bool))
    )
    monkeypatch.setattr(c, "predict", lambda *a, **k: np.ones(100))
    monkeypatch.setattr(c, "sample_indices", lambda *a: np.arange(100))
    monkeypatch.setattr(
        c.torch,
        "load",
        lambda *a, **k: dict(
            hidden=16, weights=c.DemandLSTM(16).state_dict(), scale=1.0
        ),
    )
    monkeypatch.setattr(c, "check_memory_budget", lambda *a, **k: None)
    monkeypatch.setattr(
        c,
        "verify_inputs",
        lambda *a, **k: dict(
            train_sha256="fixture", input={"path": tmp_path / "train.parquet"}
        ),
    )
    seen = []

    def read(path, day, m):
        parent = tmp_path / "data/processed/inventory-v1"
        assert list(parent.glob(f"tmp*/result/predictions-{day.date()}.parquet"))
        assert day in c.CALIBRATION_DATES
        seen.append(day)
        return (
            np.full((100, 16), 1 / 16),
            np.zeros((100, 16), dtype=np.uint8),
            np.ones((100, len(CONTEXT_COLUMNS))),
        )

    monkeypatch.setattr(c, "read_day", read)
    artifact = c.replay(tmp_path)
    assert seen == list(c.CALIBRATION_DATES)
    assert c.replay(tmp_path) == artifact
    assert verify_artifact(artifact)["may30_parity"] == {"A": 0.0, "DL-B": 0.0}
    output = pd.read_parquet(artifact / "predictions-2024-06-06.parquet")
    assert (
        len(output) == 200
        and output.history_cutoff.eq(pd.Timestamp("2024-06-05")).all()
    )
    assert output[KEY].drop_duplicates().equals(members)


def test_final_publication(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from freshmind.optimization import pipeline

    config(tmp_path)
    parent = tmp_path / "data/processed/inventory-v1"
    source = parent / "calibration"
    source.mkdir(parents=True)
    members = pd.DataFrame(dict(store_id=np.arange(100), product_id=np.arange(100)))
    days = pd.date_range("2024-05-30", "2024-06-05")
    labels = pd.concat(
        [members.assign(target_date=day, **{SALE: 1.0, STOCK: 0}) for day in days],
        ignore_index=True,
    )
    predictions = pd.concat(
        [
            labels[[*KEY, "target_date"]].assign(model=name, prediction=0.8, cohort=0)
            for name in ("A", "DL-B")
        ],
        ignore_index=True,
    )
    labels.to_parquet(source / "labels.parquet", index=False)
    predictions.to_parquet(source / "predictions.parquet", index=False)
    pd.concat(
        [
            members.assign(
                target_date=pd.Timestamp("2024-06-06"),
                model=name,
                prediction=0.8,
                cohort=0,
            )
            for name in ("A", "DL-B")
        ],
        ignore_index=True,
    ).to_parquet(source / "predictions-2024-06-06.parquet", index=False)
    manifest(
        source,
        prediction_rows=len(predictions),
        label_rows=len(labels),
        inference_rows=200,
    )
    monkeypatch.setattr(pipeline, "check_memory_budget", lambda *a, **k: None)
    result = pipeline.publish(tmp_path)
    assert pipeline.publish(tmp_path) == result
    out = pd.read_parquet(result / "recommendations.parquet")
    assert len(out) == 200 and out.recommended_order.ge(0).all()
    assert np.allclose(out.recommended_order, 0.5)
    assert (
        out.lower_90.le(out.prediction).all() and out.upper_90.ge(out.prediction).all()
    )
    assert verify_artifact(result)["rows"] == 200


def test_matched_simulation_and_warmup(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from freshmind.optimization import simulation as sim

    members = fixture_panel(tmp_path)
    base = tmp_path / "data/processed/baselines-v1/fixture"
    base.mkdir(parents=True)
    members.to_parquet(base / "membership.parquet", index=False)
    pd.concat(
        [
            members.assign(target_date=day, prediction=1.0, model="ma7")
            for day in DATES[42:]
        ],
        ignore_index=True,
    ).to_parquet(base / "predictions.parquet", index=False)
    manifest(base)
    features = tmp_path / "data/processed/ml-v1/development-causal-replay-v1"
    features.mkdir(parents=True)
    write_groups(
        features / "predictors.parquet",
        [
            members.assign(target_date=day, sales_mean_28=1.0, stockout_fraction_28=0.0)
            for day in DATES[1:]
        ],
    )
    manifest(features)
    prior = (
        tmp_path
        / "data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94"
    )
    neural = tmp_path / "data/processed/deep-learning-v1"
    for fold, cutoff in ((1, 41), (2, 48), (3, 55)):
        for _name, dir in [
            ("A", prior / f"fold-{fold}-A-ridge"),
            ("DL-B", neural / f"development-DL-B-fold-{fold}"),
        ]:
            dir.mkdir(parents=True)
            pd.concat(
                [
                    members.assign(target_date=day, prediction=0.8)
                    for day in DATES[cutoff + 1 : cutoff + 8]
                ],
                ignore_index=True,
            ).to_parquet(dir / "predictions.parquet", index=False)
            manifest(dir)
    monkeypatch.setattr(sim, "sample_indices", lambda *a: np.arange(100))
    monkeypatch.setattr(sim, "check_memory_budget", lambda *a, **k: None)
    result = sim.simulate(tmp_path, "sample")
    assert sim.simulate(tmp_path, "sample") == result
    m = verify_artifact(result)
    assert m["scored_days"] == 14
    metrics = pd.read_csv(result / "metrics.csv")
    subset = metrics.query(
        "cohort == 'all' and world == 'observed_sales_window' and ratio == 3 and stock == 0.5 and incoming == 0"
    )
    assert len(subset) == 5 and subset.targets.eq(1400).all()
    assert subset.loc[subset.policy == "A-optimized", "total_cost"].iloc[
        0
    ] == pytest.approx(0)
    assert subset.loc[subset.policy == "A-point", "total_cost"].iloc[0] > 0
    np.testing.assert_allclose(
        subset.fulfilled + subset.shortage, subset.demand, rtol=1e-12
    )


def test_typed_planner_request(tmp_path):
    from dataclasses import asdict
    from datetime import date

    from freshmind.optimization.inventory import Scenario
    from freshmind.optimization.planner import PlannerRequest, recommend
    from freshmind.optimization.uncertainty import calibrate

    frame = pd.DataFrame(
        dict(
            store_id=[1],
            product_id=[2],
            target_date=[pd.Timestamp("2024-06-06")],
            model=["A"],
            prediction=[1.0],
            cohort=[0],
            model_version=["weights"],
            calibration_version=["calibration"],
        )
    )
    frame.to_parquet(tmp_path / "recommendations.parquet", index=False)
    table = calibrate(np.zeros(100), np.zeros(100, dtype=int))
    (tmp_path / "calibrators.json").write_text(json.dumps({"A-observed": table}))
    manifest(tmp_path, forecast_date="2024-06-06")
    request = PlannerRequest(1, 2, date(2024, 6, 6), "A", Scenario(stock=0.5))
    result = recommend(tmp_path, request)
    assert result.recommendation.order == 0.5 and result.support == 100
    assert asdict(result)["request"]["store_id"] == 1
    assert (
        json.loads(json.dumps(result.to_dict()))["request"]["forecast_date"]
        == "2024-06-06"
    )
    with pytest.raises(ValueError, match="Unsupported"):
        recommend(tmp_path, PlannerRequest(1, 2, date(2024, 6, 7), "A", Scenario()))
    with pytest.raises(ValueError, match="unavailable"):
        recommend(tmp_path, PlannerRequest(9, 2, date(2024, 6, 6), "A", Scenario()))
    infeasible = recommend(
        tmp_path,
        PlannerRequest(1, 2, date(2024, 6, 6), "A", Scenario(stock=2, capacity=1)),
    )
    assert infeasible.recommendation.status == "infeasible_capacity"
