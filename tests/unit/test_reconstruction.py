from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from freshmind.reconstruction.evaluation import aligned_predictions
from freshmind.reconstruction.forecasting import FEATURES, GROUP_A, KEY_DATE
from freshmind.reconstruction.history import HourlyHistory, synthetic_mask
from freshmind.reconstruction.loading import verify_artifact
from freshmind.reconstruction.pipeline import configuration, select_method


def test_causal_reconstruction_preserves_observations():
    h = HourlyHistory(np.array([0, 0]), lookback=7, minimum=2)
    start = date(2024, 3, 28)
    sales = np.full((2, 16), 4.0)
    flags = np.zeros_like(sales, dtype=bool)
    for i in range(2):
        h.observe(start + timedelta(days=i), sales, flags)
    current = sales.copy()
    current[0, :3] = [0, 1, 8]
    current[1, 0] = 0
    flagged = flags.copy()
    flagged[0, :3] = True
    for method in ("median", "hierarchical", "contextual"):
        r = h.reconstruct(start + timedelta(days=2), current, flagged, method)
        np.testing.assert_array_equal(r.central[0, :3], [4, 4, 8])
        assert r.central[1, 0] == 0
        assert np.all(r.lower >= current) and np.all(r.upper >= r.central)
    with pytest.raises(ValueError):
        h.reconstruct(start, current, flagged, "median")


def test_mask_isolation_and_fallback():
    s = np.ones((4, 16)) * 10
    flags = np.zeros_like(s, bool)
    masked, extra = synthetic_mask(s, flags, seed=42)
    assert extra.any() and np.all(masked[extra] <= s[extra])
    h = HourlyHistory(np.arange(4), lookback=7, minimum=2)
    day = date(2024, 3, 28)
    r = h.reconstruct(day, masked, extra, "hierarchical")
    np.testing.assert_array_equal(r.central, masked)
    h.observe(day, masked, extra)
    assert np.isnan(h.days[0][1][extra]).all()


def test_hierarchical_scale_and_chronology():
    day = date(2024, 3, 28)
    h = HourlyHistory([0, 0], minimum=3)
    values = np.array([[2.0] * 16, [20.0] * 16])
    flags = np.zeros_like(values, dtype=bool)
    flags[0, 0] = True
    for offset in range(3):
        h.observe(day + timedelta(days=offset), values, flags)
    current = values.copy()
    current[0, 0] = 0
    baseline = h.reconstruct(day + timedelta(days=3), current, flags, "median")
    hierarchy = h.reconstruct(day + timedelta(days=3), current, flags, "hierarchical")
    assert baseline.central[0, 0] == 0 and baseline.fallback[0, 0] == 4
    assert 0 < hierarchy.central[0, 0] < 5 and hierarchy.fallback[0, 0] == 2
    np.testing.assert_array_equal(
        hierarchy.central,
        h.reconstruct(day + timedelta(days=3), current, flags, "hierarchical").central,
    )
    with pytest.raises(ValueError, match="chronologically"):
        h.observe(day, values, flags)


def test_context_weekday_and_expiring_history():
    day = date(2024, 4, 1)
    h = HourlyHistory([0], lookback=28, minimum=3)
    flags = np.zeros((1, 16), bool)
    for i in range(15):
        h.observe(
            day + timedelta(days=i), np.full((1, 16), 8.0 if i % 7 == 0 else 1.0), flags
        )
    result = h.reconstruct(
        day + timedelta(days=21), np.zeros((1, 16)), ~flags, "contextual"
    )
    assert (result.central == 8).all() and (result.fallback == 5).all()
    expired = h.reconstruct(
        day + timedelta(days=50), np.zeros((1, 16)), ~flags, "median"
    )
    assert (expired.fallback == 4).all()


def test_invalid_hourly_inputs():
    with pytest.raises(ValueError):
        HourlyHistory([0], minimum=0)
    h = HourlyHistory([0])
    day = date(2024, 3, 28)
    with pytest.raises(ValueError):
        h.observe(day, np.full((1, 16), -1.0), np.zeros((1, 16)))
    with pytest.raises(ValueError):
        h.reconstruct(day, np.ones((1, 16)), np.zeros((1, 16)), "unknown")


def test_common_target_membership_and_registry():
    assert len(GROUP_A) == 18 and len(FEATURES) == 57
    keys = pd.DataFrame(
        [[1, 2, pd.Timestamp("2024-05-09")], [1, 3, pd.Timestamp("2024-05-09")]],
        columns=KEY_DATE,
    )
    frame = keys.assign(prediction=[1.0, 2.0])
    np.testing.assert_array_equal(
        aligned_predictions(frame.iloc[::-1], keys), [1.0, 2.0]
    )
    with pytest.raises(ValueError):
        aligned_predictions(frame.iloc[[0, 0]], keys)
    with pytest.raises(ValueError):
        aligned_predictions(frame.assign(prediction=[np.nan, 2]), keys)


def test_checksum_corruption(tmp_path):
    import json

    from freshmind.data.acquisition import sha256

    artifact = tmp_path / "data.txt"
    artifact.write_text("verified")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"physical": {"data.txt": sha256(artifact)}})
    )
    assert verify_artifact(tmp_path)["physical"]
    artifact.write_text("corrupted")
    with pytest.raises(ValueError, match="checksum"):
        verify_artifact(tmp_path)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"physical": {"../eval.parquet": "forbidden"}})
    )
    with pytest.raises(ValueError, match="checksum"):
        verify_artifact(tmp_path)


def test_source_ingestion_and_prefix_filter(tmp_path, monkeypatch):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from freshmind.data.acquisition import sha256
    from freshmind.features.history import SALE, STOCK
    from freshmind.reconstruction import loading

    members = pd.DataFrame({"store_id": [1, 2], "product_id": [3, 4]})
    rows = []
    for day in [*loading.DATES, pd.Timestamp("2024-05-30")]:
        for row in members.itertuples(index=False):
            rows.append(
                dict(
                    store_id=row.store_id,
                    product_id=row.product_id,
                    dt=str(day.date()),
                    hours_sale=[1.0] * 24 if day <= loading.END else [-1.0] * 24,
                    hours_stock_status=[0] * 24,
                    **{col: 1.0 for col in loading.CONTEXT_COLUMNS},
                )
            )
    raw = tmp_path / "train.parquet"
    pd.DataFrame(rows).to_parquet(raw, index=False)
    base = tmp_path / "data/processed/baselines-v1/development-fixture"
    base.mkdir(parents=True)
    members.to_parquet(base / "membership.parquet", index=False)
    (base / "manifest.json").write_text(
        json.dumps(
            {"physical": {"membership.parquet": sha256(base / "membership.parquet")}}
        )
    )
    replay = tmp_path / "data/processed/ml-v1/development-causal-replay-v1"
    replay.mkdir(parents=True)
    for name, col, value in [("labels", SALE, 16.0), ("scoring_metadata", STOCK, 0)]:
        first = pa.Table.from_pandas(
            members.assign(target_date=loading.DATES[1], **{col: value}),
            preserve_index=False,
        )
        with pq.ParquetWriter(replay / f"{name}.parquet", first.schema) as writer:
            for day in loading.DATES[1:]:
                writer.write_table(
                    pa.Table.from_pandas(
                        members.assign(target_date=day, **{col: value}),
                        preserve_index=False,
                    )
                )
    lineage = dict(
        training_sha256=sha256(raw),
        phase7_baseline_run=base.name,
        phase7_baseline_manifest_sha256=sha256(base / "manifest.json"),
    )
    (replay / "manifest.json").write_text(
        json.dumps(
            dict(
                lineage=lineage, physical={p.name: sha256(p) for p in replay.iterdir()}
            )
        )
    )
    monkeypatch.setattr(loading, "DEVELOPMENT_SERIES", 2)
    monkeypatch.setattr(
        loading,
        "verify_inputs",
        lambda *a, **k: dict(train_sha256=sha256(raw), input={"path": raw}),
    )
    source = loading.prepare(tmp_path)
    assert loading.prepare(tmp_path) == source
    assert np.load(source / "sales.npy").shape == (63, 2, 16)
    assert np.load(source / "sales.npy").sum() == 63 * 2 * 16
    assert verify_artifact(source)["cutoff"] == "2024-05-29"


def test_synthetic_selection_never_reads_outer_outcomes():
    from pathlib import Path

    cfg, _ = configuration(Path(__file__).resolve().parents[2])
    sales = np.ones((42, 4, 16), dtype=float)
    flags = np.zeros_like(sales, dtype=bool)
    products = np.arange(4)
    indices = np.arange(4)
    method, metrics = select_method(sales, flags, products, indices, cfg)
    assert method == "median"
    all_rows = metrics[metrics.cohort == "all"].set_index("method")
    assert all_rows.loc["median", "wape"] == 0
    assert all_rows.loc["none", "wape"] > 0
    extended = np.concatenate([sales, np.full((21, 4, 16), 100000.0)])
    _, repeat = select_method(
        extended, np.zeros_like(extended, dtype=bool), products, indices, cfg
    )
    pd.testing.assert_frame_equal(metrics, repeat)


def test_frozen_membership_and_configuration_rejection(tmp_path):
    import json
    from pathlib import Path

    from freshmind.data.acquisition import sha256
    from freshmind.reconstruction.pipeline import sample_indices

    members = pd.DataFrame(
        {"store_id": np.arange(120), "product_id": np.zeros(120, dtype=int)}
    )
    with pytest.raises(ValueError, match="Frozen sample"):
        sample_indices(tmp_path, members)
    folder = tmp_path / "data/processed/baselines-v1/sample-test"
    folder.mkdir(parents=True)
    manifest = folder / "manifest.json"
    sample = folder / "membership.parquet"
    members.iloc[:100].iloc[::-1].to_parquet(sample, index=False)
    manifest.write_text(
        json.dumps(
            dict(
                lineage={"membership_cutoff": "2024-05-29"},
                physical={sample.name: sha256(sample)},
            )
        )
    )
    np.testing.assert_array_equal(sample_indices(tmp_path, members), np.arange(100))
    with pytest.raises(ValueError, match="Invalid frozen sample"):
        sample_indices(tmp_path, members.iloc[1:])
    cfg = tmp_path / "configs"
    cfg.mkdir()
    original = (
        Path(__file__).resolve().parents[2] / "configs/demand_reconstruction.toml"
    )
    (cfg / original.name).write_text(
        original.read_text().replace('cutoff = "2024-05-29"', 'cutoff = "2024-05-30"')
    )
    with pytest.raises(ValueError, match="Incompatible"):
        configuration(tmp_path)


def test_small_production_roundtrip(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from freshmind.data.acquisition import sha256
    from freshmind.reconstruction import forecasting, pipeline
    from freshmind.reconstruction.evaluation import reconcile, score
    from freshmind.reconstruction.loading import CONTEXT_COLUMNS, DATES

    source = tmp_path / "source"
    source.mkdir()
    members = pd.DataFrame({"store_id": np.arange(4), "product_id": np.arange(4)})
    members.to_parquet(source / "members.parquet", index=False)
    sales = np.ones((len(DATES), 4, 16))
    flags = np.zeros_like(sales, dtype=np.uint8)
    flags[15:, 0, 0] = 1
    sales[15:, 0, 0] = 0
    context = np.ones((len(DATES), 4, len(CONTEXT_COLUMNS)))
    for name, values in (("sales", sales), ("flags", flags), ("context", context)):
        np.save(source / f"{name}.npy", values)
    (source / "manifest.json").write_text(
        json.dumps(
            {
                "lineage": {"membership_count": 4, "phase7_baseline_run": "fixture"},
                "physical": {p.name: sha256(p) for p in source.iterdir()},
            }
        )
    )
    root = Path(__file__).resolve().parents[2]
    monkeypatch.setattr(pipeline, "prepare", lambda _: source)
    monkeypatch.setattr(pipeline, "sample_indices", lambda *_: np.array([0, 2]))
    sample = pipeline.reconstruct(root, "sample")
    development = pipeline.reconstruct(root, "development")
    assert reconcile(sample) == len(DATES) * 2 * 16
    assert reconcile(development) == len(DATES) * 4 * 16
    assert pipeline.reconstruct(root, "development") == development
    features = forecasting.feature_replay(root, development)
    assert forecasting.feature_replay(root, development) == features
    with pytest.raises(ValueError, match="Full pooled context"):
        forecasting.feature_replay(root, sample)
    folder = tmp_path / "fit"
    folder.mkdir()
    fingerprints = forecasting.prepare_arrays(
        folder, features, GROUP_A, pipeline.DEMAND, 41, np.array([0, 2])
    )
    assert fingerprints == {n: sha256(folder / f"{n}.npy") for n in ("x", "y")}
    assert np.load(folder / "x.npy").shape == (82, 18)
    assert np.load(folder / "y.npy").shape == (82,)
    unit = forecasting.fit_unit(
        root,
        features,
        folder,
        "B",
        1,
        41,
        np.array([0, 2]),
        members.iloc[[0, 2]].reset_index(drop=True),
        "sample",
    )
    result = verify_artifact(unit)
    assert result["training_rows"] == 82
    assert (
        forecasting.fit_unit(
            root,
            features,
            folder,
            "B",
            1,
            41,
            np.array([0, 2]),
            members.iloc[[0, 2]].reset_index(drop=True),
            "sample",
        )
        == unit
    )
    with pytest.raises(ValueError, match="Incompatible"):
        forecasting.fit_unit(
            root,
            features,
            folder,
            "B",
            1,
            48,
            np.array([0, 2]),
            members.iloc[[0, 2]].reset_index(drop=True),
            "sample",
        )
    observed = tmp_path / "data/processed/ml-v1/development-causal-replay-v1"
    observed.mkdir(parents=True)
    (observed / "manifest.json").write_text('{"physical": {}}')
    reference = (
        tmp_path
        / "data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94"
    )
    folder = tmp_path / "scoring"
    folder.mkdir()
    for fold, days in forecasting.FOLDS:
        dates = [pd.Timestamp("2024-05-30")] if not fold else DATES[days + 1 : days + 8]
        for experiment, value in zip("ABC", [15.0, 16.0, 17.0], strict=True):
            dest = (
                reference / f"fold-{fold}-A-ridge"
                if experiment == "A"
                else folder / f"fold-{fold}-{experiment}"
            )
            dest.mkdir(parents=True)
            frame = pd.concat(
                [members.assign(target_date=day, prediction=value) for day in dates],
                ignore_index=True,
            )
            frame.to_parquet(dest / "predictions.parquet", index=False)
            (dest / "model.joblib").write_bytes(b"fixture identity")
            (dest / "manifest.json").write_text(
                json.dumps(
                    dict(
                        training_rows=days * 4,
                        source_manifest_sha256=sha256(observed / "manifest.json"),
                        physical={p.name: sha256(p) for p in dest.iterdir()},
                    )
                )
            )
    evaluated = score(tmp_path, development, folder)
    assert score(tmp_path, development, folder) == evaluated
    report = pd.read_csv(evaluated / "metrics.csv")
    assert report.query("fold == 'pooled' and cohort == 'all'").targets.eq(84).all()
    assert verify_artifact(evaluated)["inference_rows"] == 12
    baseline = tmp_path / "data/processed/baselines-v1/fixture"
    baseline.mkdir(parents=True)
    members.to_parquet(baseline / "membership.parquet", index=False)
    calls = []
    monkeypatch.setattr(forecasting, "fit_unit", lambda *args: calls.append(args))
    monkeypatch.setattr(forecasting, "sample_indices", lambda *_: np.array([0, 2]))
    forecasting.train(tmp_path, "sample", development)
    assert len(calls) == 12 and all(len(call[6]) == 2 for call in calls)
    calls.clear()
    forecasting.train(tmp_path, "development", development)
    assert len(calls) == 8 and {call[3] for call in calls} == {"B", "C"}
