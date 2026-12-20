"""Failure paths of the bounded reconstruction fit lifecycle."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from freshmind.reconstruction import forecasting


def test_fit_projection_disk_and_worker_failures(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "manifest.json").write_text("{}")
    output = tmp_path / "output"
    output.mkdir()
    members = pd.DataFrame({"store_id": [1], "product_id": [1]})
    args = (tmp_path, source, output, "B", 1, 41, np.array([0]), members, "sample")
    monkeypatch.setattr(
        forecasting, "capture_snapshot", lambda: SimpleNamespace(tree_rss_bytes=1000)
    )
    monkeypatch.setattr(forecasting, "check_memory_budget", lambda *a, **k: None)
    monkeypatch.setattr(
        forecasting,
        "estimate_bounded_pipeline_memory",
        lambda *a, **k: {"total_additional_bytes": 2_000_000_000},
    )
    with pytest.raises(RuntimeError, match="projection"):
        forecasting.fit_unit(*args)
    monkeypatch.setattr(
        forecasting,
        "estimate_bounded_pipeline_memory",
        lambda *a, **k: {"total_additional_bytes": 1000},
    )
    monkeypatch.setattr(
        forecasting.shutil, "disk_usage", lambda _: SimpleNamespace(free=0)
    )
    with pytest.raises(RuntimeError, match="scratch disk"):
        forecasting.fit_unit(*args)
    monkeypatch.setattr(
        forecasting.shutil, "disk_usage", lambda _: SimpleNamespace(free=10_000_000_000)
    )

    def prepare(folder, *_):
        (folder / "scratch").write_text("temporary")
        return {}

    monkeypatch.setattr(forecasting, "prepare_arrays", prepare)
    monkeypatch.setattr(
        forecasting,
        "run_supervised_subprocess",
        lambda *a, **k: {
            "returncode": 1,
            "killed_reason": "memory",
            "accounting_complete": True,
        },
    )
    with pytest.raises(RuntimeError, match="worker failed"):
        forecasting.fit_unit(*args)
    assert not list(output.iterdir())
