"""RED unit tests for Phase 8.1 resource monitoring and profiling helpers."""

import time
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

from freshmind.forecasting.resource_monitor import (
    DEFAULT_MAX_PROCESS_MEMORY_BYTES,
    BudgetExceededError,
    MemorySnapshot,
    StageMonitor,
    capture_snapshot,
    check_memory_budget,
    estimate_matrix_bytes,
    validate_profile_config,
)


def _fake_mem(rss, peak_wset=None):
    return SimpleNamespace(rss=rss, peak_wset=peak_wset)


def test_capture_snapshot_sums_process_tree_and_handles_vanished_children(monkeypatch):
    class FakeChild:
        def __init__(self, rss, vanish=False):
            self._rss = rss
            self._vanish = vanish

        def memory_info(self):
            if self._vanish:
                raise psutil.NoSuchProcess(pid=999)
            return _fake_mem(self._rss)

    class FakeProcess:
        def __init__(self, pid=None):
            self.pid = pid or 123

        def memory_info(self):
            return _fake_mem(rss=100_000, peak_wset=500_000)

        def children(self, recursive=True):
            assert recursive is True
            return [FakeChild(40_000), FakeChild(0, vanish=True), FakeChild(10_000)]

    monkeypatch.setattr(psutil, "Process", FakeProcess)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=2_000_000),
    )

    snap = capture_snapshot(include_children=True)

    assert isinstance(snap, MemorySnapshot)
    assert snap.rss_bytes == 100_000
    assert snap.tree_rss_bytes == 150_000
    assert snap.child_count == 2
    assert snap.available_bytes == 2_000_000
    assert snap.peak_wset_bytes == 500_000


def test_capture_snapshot_excludes_children_when_requested(monkeypatch):
    class FakeProcess:
        def __init__(self, pid=None):
            self.pid = pid or 1

        def memory_info(self):
            return _fake_mem(rss=80_000, peak_wset=None)

        def children(self, recursive=True):
            raise AssertionError("children() must not be called when disabled")

    monkeypatch.setattr(psutil, "Process", FakeProcess)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=900_000),
    )

    snap = capture_snapshot(include_children=False)

    assert snap.rss_bytes == 80_000
    assert snap.tree_rss_bytes == 80_000
    assert snap.child_count == 0
    assert snap.peak_wset_bytes is None


def test_check_memory_budget_rejects_tree_rss_and_low_available_memory():
    ok = MemorySnapshot(
        rss_bytes=500_000_000,
        tree_rss_bytes=900_000_000,
        available_bytes=1_000_000_000,
        peak_wset_bytes=3_000_000_000,
        child_count=1,
        timestamp=1.0,
    )
    # Lifetime peak_wset above limit must not falsely reject if current tree RSS fits.
    check_memory_budget(
        ok,
        max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
        min_available_bytes=250_000_000,
        stage="fit",
    )

    over_tree = MemorySnapshot(
        rss_bytes=1_800_000_000,
        tree_rss_bytes=2_600_000_000,
        available_bytes=1_000_000_000,
        peak_wset_bytes=2_600_000_000,
        child_count=1,
        timestamp=2.0,
    )
    with pytest.raises(BudgetExceededError, match="fit"):
        check_memory_budget(
            over_tree,
            max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
            min_available_bytes=250_000_000,
            stage="fit",
        )

    low_avail = MemorySnapshot(
        rss_bytes=500_000_000,
        tree_rss_bytes=500_000_000,
        available_bytes=100_000_000,
        peak_wset_bytes=500_000_000,
        child_count=0,
        timestamp=3.0,
    )
    with pytest.raises(BudgetExceededError, match="available"):
        check_memory_budget(
            low_avail,
            max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
            min_available_bytes=250_000_000,
            stage="impute",
        )


def test_stage_monitor_tracks_sampled_peak_separately_from_lifetime_peak_wset(
    monkeypatch,
):
    sequence = iter(
        [
            MemorySnapshot(100, 120, 900, 9_999, 1, 0.0),
            MemorySnapshot(350, 420, 650, 9_999, 1, 0.01),
            MemorySnapshot(200, 220, 800, 9_999, 1, 0.02),
            MemorySnapshot(150, 160, 850, 9_999, 1, 0.03),
        ]
    )

    def fake_snapshot(pid=None, include_children=True):
        try:
            return next(sequence)
        except StopIteration:
            return MemorySnapshot(150, 160, 850, 9_999, 1, 0.04)

    monkeypatch.setattr(
        "freshmind.forecasting.resource_monitor.capture_snapshot", fake_snapshot
    )

    monitor = StageMonitor(
        stage="fit",
        candidate="ridge",
        feature_set="B",
        training_rows=1000,
        matrix_shape=(1000, 57),
        matrix_dtype="float32",
        sample_interval_seconds=0.005,
        enforce_budget=False,
    )
    with monitor:
        time.sleep(0.03)

    profile = monitor.profile
    assert profile is not None
    assert profile.succeeded is True
    assert profile.error is None
    assert profile.stage == "fit"
    assert profile.candidate == "ridge"
    assert profile.feature_set == "B"
    assert profile.training_rows == 1000
    assert profile.matrix_shape == (1000, 57)
    assert profile.matrix_dtype == "float32"
    assert profile.matrix_nbytes == 1000 * 57 * 4
    assert profile.sampled_peak_rss_bytes == 350
    assert profile.sampled_peak_tree_rss_bytes == 420
    assert profile.process_peak_wset_bytes == 9_999
    assert profile.min_available_bytes == 650
    assert profile.sample_count >= 2
    assert profile.to_dict()["matrix_nbytes"] == 1000 * 57 * 4


def test_stage_monitor_records_failure_and_runs_cleanup(monkeypatch):
    cleaned = []
    monkeypatch.setattr(
        "freshmind.forecasting.resource_monitor.capture_snapshot",
        lambda pid=None, include_children=True: MemorySnapshot(
            100, 100, 1_000, 100, 0, 0.0
        ),
    )

    monitor = StageMonitor(
        stage="scale",
        candidate="linear_regression",
        feature_set="A",
        training_rows=50,
        matrix_shape=(50, 18),
        matrix_dtype="float32",
        sample_interval_seconds=0.01,
        enforce_budget=False,
        cleanup=lambda: cleaned.append("done"),
    )

    with pytest.raises(RuntimeError, match="boom"):
        with monitor:
            raise RuntimeError("boom")

    assert cleaned == ["done"]
    assert monitor.profile is not None
    assert monitor.profile.succeeded is False
    assert "RuntimeError: boom" in monitor.profile.error
    assert monitor._thread is None or not monitor._thread.is_alive()


def test_estimate_matrix_bytes_and_validate_profile_config():
    assert estimate_matrix_bytes(100, 57, np.float32) == 100 * 57 * 4
    with pytest.raises(ValueError, match="positive"):
        estimate_matrix_bytes(0, 18)

    valid = {
        "max_process_memory_bytes": DEFAULT_MAX_PROCESS_MEMORY_BYTES,
        "min_available_memory_bytes": 250_000_000,
        "sample_interval_seconds": 0.05,
        "row_counts": [1_000, 10_000],
        "feature_sets": ["A", "B"],
        "models": ["linear_regression", "ridge"],
    }
    validate_profile_config(valid)

    with pytest.raises(ValueError, match="ceiling"):
        validate_profile_config(
            {**valid, "max_process_memory_bytes": DEFAULT_MAX_PROCESS_MEMORY_BYTES + 1}
        )
    with pytest.raises(ValueError, match="feature_sets"):
        validate_profile_config({**valid, "feature_sets": ["C"]})
    with pytest.raises(ValueError, match="row_counts"):
        validate_profile_config({**valid, "row_counts": []})
    with pytest.raises(ValueError, match="sample_interval"):
        validate_profile_config({**valid, "sample_interval_seconds": 0})


def test_capture_snapshot_marks_access_denied_child_incomplete(monkeypatch):
    class DeniedChild:
        def memory_info(self):
            raise psutil.AccessDenied(pid=42)

    class FakeProcess:
        def __init__(self, pid=None):
            self.pid = pid or 1

        def memory_info(self):
            return _fake_mem(rss=100_000, peak_wset=120_000)

        def children(self, recursive=True):
            return [DeniedChild()]

    monkeypatch.setattr(psutil, "Process", FakeProcess)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=1_000_000)
    )

    snap = capture_snapshot(include_children=True)

    assert snap.accounting_complete is False
    assert snap.inaccessible_children == 1
    assert snap.child_count == 0
    with pytest.raises(BudgetExceededError, match="Incomplete"):
        check_memory_budget(
            snap,
            max_process_bytes=DEFAULT_MAX_PROCESS_MEMORY_BYTES,
            min_available_bytes=0,
            stage="fit",
        )


def test_check_memory_budget_boundaries_and_invalid_inputs():
    exact = MemorySnapshot(
        rss_bytes=100,
        tree_rss_bytes=1_000,
        available_bytes=200,
        peak_wset_bytes=5_000,
        child_count=0,
        timestamp=1.0,
    )
    check_memory_budget(exact, max_process_bytes=1_000, min_available_bytes=200)

    with pytest.raises(BudgetExceededError, match="ceiling"):
        check_memory_budget(exact, max_process_bytes=999, min_available_bytes=200)
    with pytest.raises(BudgetExceededError, match="available"):
        check_memory_budget(exact, max_process_bytes=1_000, min_available_bytes=201)
    with pytest.raises(ValueError, match="positive"):
        check_memory_budget(exact, max_process_bytes=0)
    with pytest.raises(ValueError, match="non-negative"):
        check_memory_budget(exact, min_available_bytes=-1)
    with pytest.raises(ValueError, match="positive"):
        check_memory_budget(exact, max_process_bytes=True)


def test_invalid_dtype_and_profile_config_cases():
    with pytest.raises(ValueError, match="numeric"):
        estimate_matrix_bytes(10, 10, np.object_)
    with pytest.raises(ValueError, match="Unsupported"):
        estimate_matrix_bytes(10, 10, object())
    with pytest.raises(ValueError, match="positive"):
        estimate_matrix_bytes(True, 10)
    with pytest.raises(ValueError, match="dictionary"):
        validate_profile_config("invalid")

    valid = {
        "max_process_memory_bytes": 1_000,
        "min_available_memory_bytes": 0,
        "sample_interval_seconds": 0.05,
        "row_counts": [100],
        "feature_sets": ["A"],
        "models": ["ridge"],
    }
    with pytest.raises(ValueError, match="non-negative"):
        validate_profile_config({**valid, "min_available_memory_bytes": -1})
    with pytest.raises(ValueError, match="models"):
        validate_profile_config({**valid, "models": ["unknown_model"]})


def test_stage_monitor_surfaces_background_sampler_failure(monkeypatch):
    calls = {"n": 0}

    def flaky_snapshot(pid=None, include_children=True):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("sampler failure")
        return MemorySnapshot(100, 100, 1_000, 100, 0, 0.0)

    monkeypatch.setattr(
        "freshmind.forecasting.resource_monitor.capture_snapshot", flaky_snapshot
    )

    monitor = StageMonitor(
        stage="fit",
        candidate="ridge",
        feature_set="A",
        training_rows=10,
        matrix_shape=(10, 18),
        sample_interval_seconds=0.005,
        enforce_budget=False,
    )

    with pytest.raises(OSError, match="sampler failure"):
        with monitor:
            time.sleep(0.03)

    assert monitor.profile is not None
    assert monitor.profile.succeeded is False
    assert "OSError: sampler failure" in (monitor.profile.monitor_error or "")
    assert monitor._thread is None


def test_stage_monitor_cleanup_failure_and_original_exception_preservation(monkeypatch):
    monkeypatch.setattr(
        "freshmind.forecasting.resource_monitor.capture_snapshot",
        lambda pid=None, include_children=True: MemorySnapshot(
            100, 100, 1_000, 100, 0, 0.0
        ),
    )

    def bad_cleanup():
        raise ValueError("cleanup failed")

    monitor_cleanup = StageMonitor(
        stage="cleanup",
        candidate="ridge",
        feature_set="A",
        training_rows=10,
        matrix_shape=(10, 18),
        sample_interval_seconds=0.01,
        enforce_budget=False,
        cleanup=bad_cleanup,
    )
    with pytest.raises(ValueError, match="cleanup failed"):
        with monitor_cleanup:
            pass
    assert monitor_cleanup.profile is not None
    assert monitor_cleanup.profile.succeeded is False
    assert "cleanup failed" in (monitor_cleanup.profile.cleanup_error or "")

    # When body raises, original exception must be preserved even if cleanup fails.
    with pytest.raises(RuntimeError, match="original"):
        with monitor_cleanup:
            raise RuntimeError("original")
    assert monitor_cleanup.profile is not None
    assert monitor_cleanup.profile.succeeded is False
    assert "RuntimeError: original" in (monitor_cleanup.profile.error or "")
    assert "cleanup failed" in (monitor_cleanup.profile.cleanup_error or "")


def test_stage_monitor_supports_repeated_use_and_budget_exit(monkeypatch):
    monkeypatch.setattr(
        "freshmind.forecasting.resource_monitor.capture_snapshot",
        lambda pid=None, include_children=True: MemorySnapshot(
            100, 100, 1_000, 100, 0, 0.0
        ),
    )

    monitor = StageMonitor(
        stage="fit",
        candidate="ridge",
        feature_set="A",
        training_rows=10,
        matrix_shape=(10, 18),
        sample_interval_seconds=0.01,
        max_process_bytes=1_000,
        min_available_bytes=100,
        enforce_budget=True,
    )
    with monitor:
        pass
    first = monitor.profile
    with monitor:
        pass
    second = monitor.profile

    assert first is not None and first.succeeded is True
    assert second is not None and second.succeeded is True
    assert monitor._thread is None

    with pytest.raises(ValueError, match="sample_interval_seconds"):
        StageMonitor(
            stage="fit",
            candidate="ridge",
            feature_set="A",
            training_rows=10,
            matrix_shape=(10, 18),
            sample_interval_seconds=0.0,
        )
    with pytest.raises(ValueError, match="matrix_nbytes"):
        StageMonitor(
            stage="fit",
            candidate="ridge",
            feature_set="A",
            training_rows=10,
            matrix_shape=(10,),
        )
