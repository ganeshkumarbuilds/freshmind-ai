import json
from pathlib import Path

import numpy as np
import pytest

from freshmind.evaluation.benchmark import components
from freshmind.forecasting.checkpoints import checkpoint_arrays
from freshmind.forecasting.ml_pipeline import METRIC_COMPONENTS, _checkpoint_scores


def test_atomic_replay_and_corruption(tmp_path):
    x = np.arange(8)
    calls = []

    def compute():
        calls.append(1)
        return {"prediction": x * 2}

    first = checkpoint_arrays(tmp_path, {"fold": 1}, {"x": x}, compute)
    second = checkpoint_arrays(tmp_path, {"fold": 1}, {"x": x}, compute)
    np.testing.assert_array_equal(first["prediction"], second["prediction"])
    assert calls == [1]
    (next(tmp_path.iterdir()) / "arrays.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Invalid"):
        checkpoint_arrays(tmp_path, {"fold": 1}, {"x": x}, compute)


def test_scoring_checkpoint_pooled_components(tmp_path):
    y = np.array([0.0, 2.0, 5.0])
    p = np.array([1.0, 3.0, 2.0])
    c = np.array([True, False, False])
    mask = np.array([True, True, True])
    result = _checkpoint_scores(tmp_path, {"date": "2024-05-09"}, y, p, c, mask)
    np.testing.assert_allclose(
        result["totals"], components(y, p).sum()[list(METRIC_COMPONENTS)]
    )
    assert result["clipped"].tolist() == [1]
    np.testing.assert_array_equal(
        _checkpoint_scores(tmp_path, {"date": "2024-05-09"}, y, p, c, mask)["totals"],
        result["totals"],
    )


def test_checkpoint_retries_windows_rename_and_rejects_schema(tmp_path, monkeypatch):
    original = Path.rename
    attempts = []

    def rename(path, target):
        attempts.append(1)
        if len(attempts) == 1:
            raise PermissionError("temporary sharing violation")
        return original(path, target)

    monkeypatch.setattr(Path, "rename", rename)
    x = np.arange(4)
    checkpoint_arrays(tmp_path, {"fold": 1}, {"x": x}, lambda: {"x": x})
    assert len(attempts) == 2
    path = next(tmp_path.glob("*/manifest.json"))
    record = json.loads(path.read_text())
    record["schema"]["x"] = [[5], "int64"]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="schema"):
        checkpoint_arrays(tmp_path, {"fold": 1}, {"x": x}, lambda: {"x": x})
