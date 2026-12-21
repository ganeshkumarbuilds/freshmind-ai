import numpy as np
import pytest

from freshmind.deep_learning.sequences import batch, fit_scale


def test_causal_padding_zero_and_future_isolation():
    values = np.array([[0.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    sequence, calendar = batch(values, np.array([1, 3]), np.array([0, 1]), 2.0, 28)
    assert sequence.shape == (2, 28, 2) and calendar.shape == (2, 4)
    assert sequence[0, -1, 0] == 0 and sequence[0, -1, 1] == 1
    assert (sequence[0, :-1] == 0).all()
    values[1:, 0] = 9999
    np.testing.assert_array_equal(
        batch(values, np.array([1]), np.array([0]), 2.0, 28)[0][0], sequence[0]
    )


def test_scale_is_training_local():
    values = np.ones((4, 2))
    scale = fit_scale(values, 2, np.array([0, 1]))
    values[3] = 999
    assert fit_scale(values, 2, np.array([0, 1])) == scale
    assert fit_scale(np.zeros_like(values), 2, np.array([0, 1])) > 0
    with pytest.raises(ValueError):
        fit_scale(values, 4, np.array([0]))


def test_neural_determinism_forward_backward_and_serialization(tmp_path):
    torch = pytest.importorskip("torch")
    from freshmind.deep_learning.models import DemandLSTM
    from freshmind.deep_learning.training import fit, predict

    cfg = dict(
        threads=1,
        seed=42,
        hidden=4,
        learning_rate=0.001,
        lookback=28,
        batch_size=4,
        epochs=2,
        gradient_clip=1.0,
    )
    values = np.array(
        [[0.0, 1.0], [1.0, 0.0], [2.0, 3.0], [4.0, 2.0], [1.0, 0.0]], dtype=np.float32
    )
    members = np.arange(2)
    model, scale, stats = fit(values, members, 2, cfg, inner_end=4)
    assert stats["examples"] == 8 and len(stats["history"]) == 2
    pred = predict(model, values, 5, members, scale, cfg)
    assert np.isfinite(pred).all() and (pred >= 0).all()
    other, other_scale, _ = fit(values, members, 2, cfg, inner_end=4)
    np.testing.assert_array_equal(
        pred, predict(other, values, 5, members, other_scale, cfg)
    )
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)
    restored = DemandLSTM(4)
    restored.load_state_dict(torch.load(path, weights_only=True))
    np.testing.assert_array_equal(
        pred, predict(restored, values, 5, members, scale, cfg)
    )
    x, cal = batch(values, np.array([2]), np.array([0]), scale)
    assert model(torch.from_numpy(x), torch.from_numpy(cal)).shape == (1,)


def test_batch_validation_and_deterministic_order():
    from freshmind.deep_learning.sequences import batches

    values = np.array([[1.0, np.nan], [0.0, 3.0], [2.0, 4.0]])
    sequence, _ = batch(values, np.array([1]), np.array([1]), 1.0)
    assert sequence[0, -1, 1] == 0
    for day, index, scale in [(0, 0, 1.0), (4, 0, 1.0), (1, 2, 1.0), (1, 0, 0.0)]:
        with pytest.raises(ValueError):
            batch(values, np.array([day]), np.array([index]), scale)
    with pytest.raises(ValueError):
        fit_scale(values, 1, np.array([1]))
    values[0, 0] = -1
    with pytest.raises(ValueError):
        batch(values, np.array([1]), np.array([0]), 1.0)
    expected = [(d, i) for d in range(1, 4) for i in [2, 5]]
    ordered = [
        (d, i)
        for a, b in batches(3, np.array([2, 5]), 4)
        for d, i in zip(a, b, strict=True)
    ]
    assert ordered == expected
    randomized = [
        (d, i)
        for a, b in batches(3, np.array([2, 5]), 4, np.random.default_rng(42))
        for d, i in zip(a, b, strict=True)
    ]
    assert sorted(randomized) == expected and randomized != ordered


def test_unit_checkpoint_and_strata(tmp_path):
    pytest.importorskip("torch")
    import pandas as pd

    from freshmind.deep_learning.pipeline import run_unit, stratified
    from freshmind.reconstruction.loading import verify_artifact

    cfg = dict(
        threads=1,
        seed=42,
        hidden=4,
        learning_rate=0.001,
        lookback=28,
        batch_size=4,
        epochs=1,
        gradient_clip=1.0,
        minimum_available=0,
    )
    values = np.tile(np.arange(4, dtype=np.float32), (63, 1))
    stock = np.zeros_like(values)
    members = pd.DataFrame(dict(store_id=np.arange(4), product_id=np.arange(4)))
    training = stratified(values, stock, 2, 42)
    assert len(training) == 2
    values2 = values.copy()
    values2[35:] = 999
    np.testing.assert_array_equal(training, stratified(values2, stock, 2, 42))
    np.testing.assert_array_equal(stratified(values, stock, 4, 42), np.arange(4))
    receipt = run_unit(
        tmp_path,
        "DL-A",
        values,
        members,
        training,
        34,
        1,
        cfg,
        "source",
        "sample",
        inner=41,
    )
    assert (
        receipt["training_rows"] == 68
        and receipt["training_policy"] == "deterministic_series_subsample"
    )
    assert (
        run_unit(
            tmp_path,
            "DL-A",
            values,
            members,
            training,
            34,
            1,
            cfg,
            "source",
            "sample",
            inner=41,
        )
        == receipt
    )
    with pytest.raises(ValueError, match="Incompatible"):
        run_unit(
            tmp_path, "DL-A", values, members, training, 35, 1, cfg, "source", "sample"
        )
    final = run_unit(
        tmp_path,
        "DL-A",
        values,
        members,
        np.arange(4),
        62,
        0,
        cfg,
        "source",
        "development",
    )
    assert final["training_policy"] == "full_population"
    unit = tmp_path / "development-DL-A-fold-0"
    assert verify_artifact(unit)["training_rows"] == 248
    pred = pd.read_parquet(unit / "predictions.parquet")
    assert len(pred) == 4 and pred.target_date.eq(pd.Timestamp("2024-05-30")).all()
    (unit / "weights.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        run_unit(
            tmp_path,
            "DL-A",
            values,
            members,
            np.arange(4),
            62,
            0,
            cfg,
            "source",
            "development",
        )


def test_training_orchestration(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from pathlib import Path

    import pandas as pd

    from freshmind.deep_learning import pipeline

    config = tmp_path / "configs"
    config.mkdir()
    config.joinpath("deep_learning.toml").write_text(
        (Path(__file__).resolve().parents[2] / "configs/deep_learning.toml").read_text()
    )
    values = np.ones((2, 63, 4), dtype=np.float32)
    stock = np.zeros((63, 4))
    members = pd.DataFrame(dict(store_id=np.arange(4), product_id=np.arange(4)))
    monkeypatch.setattr(
        pipeline, "load_panel", lambda _: (values, stock, members, "fixture")
    )
    monkeypatch.setattr(pipeline, "sample_indices", lambda *_: np.arange(2))
    monkeypatch.setattr(pipeline, "check_memory_budget", lambda *a, **k: None)
    monkeypatch.setattr(
        pipeline, "fit", lambda *a, **k: (None, 1.0, dict(examples=100, seconds=1.0))
    )
    calls = []
    monkeypatch.setattr(pipeline, "run_unit", lambda *a, **k: calls.append(a))
    output = tmp_path / "data/processed"
    output.mkdir(parents=True)
    result = pipeline.run(tmp_path)
    assert len(calls) == 10 and result.exists()
    calls.clear()
    assert pipeline.run(tmp_path) == result and len(calls) == 10
    policy = result / "policy.json"
    policy.write_text(policy.read_text().replace('"fixture"', '"different"'))
    with pytest.raises(ValueError, match="Incompatible training policy"):
        pipeline.run(tmp_path)


def test_panel_membership_and_temporal_guard(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import pandas as pd
    import pyarrow as pa

    from freshmind.deep_learning import pipeline
    from freshmind.features.history import SALE, STOCK
    from freshmind.reconstruction.pipeline import DEMAND

    members = pd.DataFrame(
        dict(store_id=np.arange(50000), product_id=np.zeros(50000, dtype=int))
    )

    class Reader:
        bad = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read_row_group(self, i, columns):
            date = pipeline.DATES[i] if not self.bad else pd.Timestamp("2024-05-30")
            return pa.Table.from_pandas(
                members.assign(local_date=date, **{SALE: 1.0, DEMAND: 2.0, STOCK: 0}),
                preserve_index=False,
            )

    source = tmp_path / pipeline.SOURCE
    source.mkdir(parents=True)
    (source / "manifest.json").write_text(
        '{"scope":"development","configuration":{"cutoff":"2024-05-29"},"physical":{}}'
    )
    reader = Reader()
    monkeypatch.setattr(pipeline.pq, "ParquetFile", lambda *_: reader)
    panel, stock, actual, _ = pipeline.load_panel(tmp_path)
    assert (
        panel.shape == (2, 63, 50000)
        and stock.shape == (63, 50000)
        and actual.equals(members)
    )
    reader.bad = True
    with pytest.raises(ValueError, match="Panel alignment"):
        pipeline.load_panel(tmp_path)
    (source / "manifest.json").write_text(
        '{"scope":"development","configuration":{"cutoff":"2024-05-30"},"physical":{}}'
    )
    with pytest.raises(ValueError, match="Invalid causal source"):
        pipeline.load_panel(tmp_path)
