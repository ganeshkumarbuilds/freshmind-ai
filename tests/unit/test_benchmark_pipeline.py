import json
import shutil
import tomllib
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from freshmind.data.acquisition import sha256
from freshmind.evaluation.benchmark import score_day
from freshmind.features.history import CATEGORY, KEY, SALE, STOCK
from freshmind.forecasting import pipeline
from freshmind.forecasting.baselines import MODELS, START, forecast, schedule

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("free_disk", "available_memory"),
    [(4_000_000_000, 2_499_999_999), (2_999_999_999, 4_000_000_000)],
)
def test_development_resource_gate_stops_before_input_reads(
    tmp_path, monkeypatch, free_disk, available_memory
):
    (tmp_path / "configs").mkdir()
    shutil.copyfile(
        ROOT / "configs/baselines.toml", tmp_path / "configs/baselines.toml"
    )
    monkeypatch.setattr(
        pipeline.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(free=free_disk),
    )
    monkeypatch.setattr(
        pipeline.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=available_memory),
    )

    def forbidden(*_args, **_kwargs):
        pytest.fail("resource gate must run before input validation")

    monkeypatch.setattr(pipeline, "git_state", forbidden)
    monkeypatch.setattr(pipeline, "inputs", forbidden)
    with pytest.raises(RuntimeError, match="headroom"):
        pipeline.build(tmp_path, "development", batch_size=8192)


@pytest.mark.parametrize(("status", "dirty"), [("", False), (" M report.md\n", True)])
def test_git_state_records_revision_and_worktree_status(
    tmp_path, monkeypatch, status, dirty
):
    results = iter(["frozen-revision\n", status])
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout=next(results))

    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)

    assert pipeline.git_state(tmp_path) == ("frozen-revision", dirty)
    assert [call[0] for call in calls] == [
        ["git", "rev-parse", "HEAD"],
        ["git", "status", "--short"],
    ]
    assert all(call[1]["cwd"] == tmp_path and call[1]["check"] for call in calls)


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    shutil.copyfile(
        ROOT / "configs/baselines.toml", tmp_path / "configs/baselines.toml"
    )
    cfg = tomllib.loads((tmp_path / "configs/baselines.toml").read_text())
    days = schedule(cfg)
    monkeypatch.setattr(
        pipeline, "git_state", lambda _root: ("synthetic-revision", True)
    )
    prefix = pd.DataFrame(
        [(1, 2, 3, 2.0, 0)] * 28, columns=[*KEY, CATEGORY, SALE, STOCK]
    )
    initial = tmp_path / "initial.parquet"
    prefix.to_parquet(initial)
    dates = pd.Series(pd.date_range(end=START - timedelta(days=1), periods=28))
    raw = tmp_path / "train.parquet"
    rows = []
    for i, (_, d) in enumerate(days):
        rows.append(
            dict(
                store_id=1,
                product_id=2,
                dt=str(d),
                hours_sale=[0] * 6 + [i] + [0] * 17,
                hours_stock_status=[int(i % 2)] * 24,
            )
        )
    rows.insert(0, dict(rows[0], dt="2024-05-08", hours_sale=[0] * 24))
    rows.append(dict(rows[-1], dt="2024-05-30", hours_sale=[0] * 24))
    pq.write_table(pa.Table.from_pylist(rows), raw)
    preprocessing = tmp_path / "data" / "processed" / "synthetic-preprocessing"
    preprocessing.mkdir(parents=True)
    (preprocessing / "preprocessing-manifest.json").write_text("{}")
    receipt = dict(
        source_sha256=sha256(raw),
        artifact_path=preprocessing.relative_to(tmp_path).as_posix(),
        configuration_fingerprint="preprocessing-config",
        implementation_fingerprint="preprocessing-implementation",
        output_sha256={"daily": sha256(initial)},
    )

    def read_synthetic_source(*_):
        receipt["source_sha256"] = sha256(raw)
        return pq.ParquetFile(initial), dates, receipt, None

    monkeypatch.setattr(pipeline, "read_source", read_synthetic_source)
    monkeypatch.setattr(
        pipeline,
        "verify_inputs",
        lambda *_, **__: dict(
            sample_series=[(1, 2)],
            train_sha256=sha256(raw),
            sample_membership_fingerprint="fixture",
            membership_cutoff="2024-05-29",
            input=dict(path=raw, sha256=sha256(raw), bytes=raw.stat().st_size),
        ),
    )
    archive = tmp_path / "data/processed/features-v1" / f"sample-{cfg['phase6_suffix']}"
    archive.mkdir(parents=True)
    f = archive / "inference.parquet"
    pd.DataFrame(
        [
            {
                **dict(store_id=1, product_id=2),
                "target_date": "2024-05-09",
                **dict.fromkeys([v[0] for v in MODELS.values()], 2.0),
            }
        ]
    ).to_parquet(f)
    (archive / "manifest.json").write_text(
        json.dumps(
            dict(
                scope="sample",
                dataset_revision="01a4be637d72261d180f14a96c3c1aec8c0c1e1e",
                preprocessing_schema_version="1.0",
                feature_schema_version="1.0",
                start=cfg["history_start"],
                cutoff=cfg["history_end"],
                inference_date="2024-05-09",
                rows={"inference": 1},
                families={"A": [name for name, _ in MODELS.values()]},
                configuration_fingerprint="feature-config",
                implementation_fingerprint="feature-implementation",
                input_sha256=sha256(initial),
                sha256={f.name: sha256(f)},
            )
        )
    )
    return tmp_path, cfg, days, raw


def test_fixture_publication(experiment, monkeypatch):
    root, cfg, days, raw = experiment
    out = pipeline.build(root, "sample", 3)
    # Verify rebuilding checks both the logical stream and the persisted files.
    assert pipeline.build(root, "sample", 9) == out
    p = pd.read_parquet(out / "predictions.parquet")
    pers = p.query("model=='persistence'")
    assert pers.prediction.tolist() == [2.0, *range(20)]
    assert not p.duplicated(["model", *KEY, "target_date"]).any()
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert manifest["output_rows"] == {
        "membership": 1,
        "predictions": 84,
        "targets": 21,
        "scoring": 21,
    }
    for name, digest in manifest["physical"].items():
        assert sha256(out / name) == digest
    assert set(manifest["logical"]) == {
        "membership",
        "predictions",
        "targets",
        "scoring",
    }
    previous = (out / "manifest.json").read_bytes()
    (out / "metrics.csv").write_text("corrupt")
    with pytest.raises(ValueError, match="corrupted"):
        pipeline.build(root, "sample")
    assert (out / "manifest.json").read_bytes() == previous
    assert list(out.parent.iterdir()) == [out]


def test_causal_reveal_and_membership(experiment):
    root, cfg, days, raw = experiment

    def run(change):
        h, latest, bands, parity, lineage, data = pipeline.inputs(
            root, "sample", cfg, 6
        )
        batches = []
        events = []

        def emit(name, frame):
            if name == "predictions":
                events.append(name)
                batches.append(frame.copy())

        def reveal(d):
            assert events[-4:] == ["predictions"] * 4
            events.clear()
            f = data[str(d)].copy()
            if d == START:
                f[SALE] += change
                f[STOCK] = change
                f.loc[(99, 10), :] = [17, 0]
            return f

        metrics, _ = pipeline.replay(
            days[:2], h, latest, bands, parity, lineage, reveal, emit, "fixture"
        )
        return pd.concat(batches), metrics

    a, s = run(0)
    b, t = run(10)
    pd.testing.assert_frame_equal(a.iloc[:4], b.iloc[:4])
    assert a.iloc[4].prediction != b.iloc[4].prediction
    assert a.store_id.eq(1).all() and b.store_id.eq(1).all()
    assert not s.equals(t)


def test_boundaries_and_fair_comparison(experiment):
    root, cfg, days, raw = experiment
    assert len(days) == 21 and days[7][0] == 2 and days[14][0] == 3
    with pytest.raises(ValueError):
        schedule(dict(cfg, fold_ends=["2024-05-30"]))
    with pytest.raises(ValueError):
        pipeline.extension(root / "eval.parquet", 8)
    idx = pd.MultiIndex.from_tuples([(1, 2), (2, 3)], names=KEY)
    x = pd.DataFrame(
        {
            "sales_lag_1": [1, np.nan],
            "sales_lag_7": [1, 4],
            "sales_mean_7": [1, 4],
            "sales_count_7": [1, 2],
            "sales_mean_28": [1, 4],
            "sales_count_28": [1, 2],
        },
        index=idx,
    )
    latest = pd.Series([1, np.nan], index=idx)
    p = {m: forecast(x, m, latest) for m in MODELS}
    labels = pd.DataFrame({SALE: [1, 3], STOCK: [0, 16]}, index=idx)
    m = score_day(p, labels, ["low", "high"], np.array([0, 1]), START, 1)
    assert m.query("family=='common'").matched.tolist() == [1, 1, 1, 1]
    assert m.query("family=='all'").matched.tolist() == [1, 2, 2, 2]
    assert m.query("family=='common_stockout'").matched.tolist() == [1, 1, 1, 1]
    labels[STOCK] = 17
    with pytest.raises(ValueError, match="hours"):
        score_day(p, labels, ["low", "high"], np.array([0, 1]), START, 1)
    with pytest.raises(ValueError, match="keys"):
        score_day(
            p, pd.concat([labels, labels]), ["low", "high"], np.array([0, 1]), START, 1
        )


def test_frozen_policy_rejects_changes_to_fallback_or_scoring(experiment):
    _, cfg, _, _ = experiment
    with pytest.raises(ValueError, match="frozen"):
        schedule(dict(cfg, fallback="replace missing forecasts with zero"))
    with pytest.raises(ValueError, match="frozen"):
        schedule(dict(cfg, scoring="score each method on its available rows only"))


def test_filtered_training_extension_excludes_and_ignores_reserved_future_values(
    experiment,
):
    _, _, _, raw = experiment
    original = pipeline.extension(raw, 4)
    assert set(original) == {
        str(day)
        for _, day in pipeline.schedule(
            tomllib.loads((ROOT / "configs/baselines.toml").read_text())
        )
    }

    rows = pq.read_table(raw).to_pylist()
    schema = pq.ParquetFile(raw).schema_arrow
    rows[-1]["hours_sale"] = [999999.0] * 24
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), raw)
    changed = pipeline.extension(raw, 3)

    assert set(changed) == set(original)
    for day in original:
        pd.testing.assert_frame_equal(original[day], changed[day], check_dtype=False)


def test_filtered_extension_rejects_null_business_keys(experiment):
    _, _, _, raw = experiment
    rows = pq.read_table(raw).to_pylist()
    next(row for row in rows if row["dt"] == str(START))["store_id"] = None
    pq.write_table(pa.Table.from_pylist(rows), raw)

    with pytest.raises(ValueError, match="key"):
        pipeline.extension(raw, 2)


def test_target_stockout_metadata_changes_scores_but_not_forecasts(experiment):
    root, cfg, days, _ = experiment

    def run(change_stockout):
        history, latest, bands, parity, lineage, data = pipeline.inputs(
            root, "sample", cfg, 5
        )
        predictions = []

        def reveal(target):
            labels = data[str(target)].copy()
            if target == START and change_stockout:
                labels[STOCK] = 16
            return labels

        metrics, _ = pipeline.replay(
            days[:2],
            history,
            latest,
            bands,
            parity,
            lineage,
            reveal,
            lambda name, frame: (
                predictions.append(frame.copy()) if name == "predictions" else None
            ),
            "fixture",
        )
        return pd.concat(predictions, ignore_index=True), metrics

    original_predictions, original_metrics = run(False)
    changed_predictions, changed_metrics = run(True)
    pd.testing.assert_frame_equal(
        original_predictions.drop(columns="run"),
        changed_predictions.drop(columns="run"),
    )
    original_cohorts = original_metrics.query("family=='stockout'").sort_values(
        ["model", "group"]
    )
    changed_cohorts = changed_metrics.query("family=='stockout'").sort_values(
        ["model", "group"]
    )
    assert not original_cohorts.reset_index(drop=True).equals(
        changed_cohorts.reset_index(drop=True)
    )


def test_future_source_values_change_provenance_not_eligible_forecasts(
    experiment,
):
    root, _, _, raw = experiment
    before_path = pipeline.build(root, "sample", 2)
    before = pd.read_parquet(before_path / "predictions.parquet")
    before_manifest = json.loads((before_path / "manifest.json").read_bytes())

    rows = pq.read_table(raw).to_pylist()
    schema = pq.ParquetFile(raw).schema_arrow
    rows[-1]["hours_sale"] = [999999.0] * 24
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), raw)

    after_path = pipeline.build(root, "sample", 3)
    after = pd.read_parquet(after_path / "predictions.parquet")
    after_manifest = json.loads((after_path / "manifest.json").read_bytes())

    assert before_path != after_path
    assert (
        before_manifest["lineage"]["training_sha256"]
        != after_manifest["lineage"]["training_sha256"]
    )
    pd.testing.assert_frame_equal(
        before.drop(columns="run"),
        after.drop(columns="run"),
    )


def test_interrupted_rebuild_preserves_published_artifacts_and_cleans_stage(
    experiment, monkeypatch
):
    root, _, _, _ = experiment
    published = pipeline.build(root, "sample", 2)
    original = {
        path.name: path.read_bytes() for path in published.iterdir() if path.is_file()
    }

    def interrupt(*_args, **_kwargs):
        raise RuntimeError("interrupted benchmark")

    monkeypatch.setattr(pipeline, "replay", interrupt)
    with pytest.raises(RuntimeError, match="interrupted benchmark"):
        pipeline.build(root, "sample", 4)

    assert {
        path.name: path.read_bytes() for path in published.iterdir() if path.is_file()
    } == original
    assert list(published.parent.iterdir()) == [published]
