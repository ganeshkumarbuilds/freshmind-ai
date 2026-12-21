import json

import joblib
import numpy as np
import pytest

from freshmind.data.acquisition import sha256
from freshmind.forecasting.fit_worker import isolated_fit, main, projected_fit_bytes


def test_worker_checkpoint_resume_and_corruption(tmp_path):
    x = np.arange(20, dtype=np.float32).reshape(10, 2)
    y = np.arange(10, dtype=np.float32)
    checkpoints = tmp_path / "checkpoints"
    args = ("ridge", {"alpha": 1.0}, x, y, tmp_path)
    model = isolated_fit(*args, checkpoint=checkpoints, identity={"fold": 1})
    resumed = isolated_fit(*args, checkpoint=checkpoints, identity={"fold": 1})
    np.testing.assert_array_equal(model.predict(x), resumed.predict(x))
    assert model.worker_resources_["sampled_process_tree_peak"] > 0
    folder = next(checkpoints.iterdir())
    (folder / "model.joblib").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt"):
        isolated_fit(*args, checkpoint=checkpoints, identity={"fold": 1})
    assert list(tmp_path.iterdir()) == [checkpoints]


def test_worker_rejects_projection_before_allocating(tmp_path, monkeypatch):
    from freshmind.forecasting.resource_monitor import MemorySnapshot

    # Establish a resident footprint below the hard ceiling but above the soft
    # projection once worker startup is included, independent of test imports.
    monkeypatch.setattr(
        "freshmind.forecasting.fit_worker.capture_snapshot",
        lambda: MemorySnapshot(200_000_000, 200_000_000, 4_000_000_000, None, 0, 0.0),
    )
    x = np.ones((10, 2), dtype=np.float32)
    with pytest.raises(RuntimeError, match="projection"):
        isolated_fit("ridge", {"alpha": 1.0}, x, x[:, 0], tmp_path, limit=600_000_000)
    assert not list(tmp_path.iterdir())


def test_linear_projection_accounts_for_bounded_solver_not_dense_copies():
    linear = projected_fit_bytes("ridge", 2_050_000, 57, 300_000_000)
    tree = projected_fit_bytes("hist_gradient_boosting", 2_050_000, 57, 300_000_000)
    assert linear < 2_250_000_000 < tree
    assert linear > 300_000_000 + 500_000_000 + 2_050_000 * 58 * 4


def test_worker_main_checks_input_lineage_and_serializes(tmp_path):
    x = np.arange(20, dtype=np.float32).reshape(10, 2)
    y = np.arange(10, dtype=np.float32)
    np.save(tmp_path / "x.npy", x)
    np.save(tmp_path / "y.npy", y)
    request = dict(
        model="ridge",
        parameters={"alpha": 1.0},
        inputs={name: sha256(tmp_path / f"{name}.npy") for name in ("x", "y")},
    )
    (tmp_path / "request.json").write_text(json.dumps(request))
    main(tmp_path)
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["request"] == request
    assert receipt["sha256"] == sha256(tmp_path / "model.joblib")
    assert np.isfinite(joblib.load(tmp_path / "model.joblib").predict(x)).all()
    (tmp_path / "x.npy").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        main(tmp_path)
