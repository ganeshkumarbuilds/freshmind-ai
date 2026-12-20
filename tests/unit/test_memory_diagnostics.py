"""RED/GREEN unit tests for bounded real-data memory diagnostics."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import types
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pytest
from sklearn.impute import SimpleImputer

from freshmind.data.acquisition import sha256
from freshmind.features.registry import registry
from freshmind.forecasting import memory_diagnostics as md
from freshmind.forecasting.memory_diagnostics import (
    DEFAULT_MAX_PROCESS_MEMORY_BYTES,
    SYSTEM_MIN_AVAILABLE_BYTES,
    BudgetExceededError,
    MemorySnapshot,
    array_comparison,
    describe_array,
    ensure_authorized_training_date,
    feature_comparison,
    preflight_real_profile,
    projected_peak_bytes,
    run_supervised_subprocess,
    select_bounded_row_positions,
    training_artifact_path,
    validate_diagnostic_request,
    verify_training_features,
    verify_training_row_keys,
    write_profile_report,
)


def _families(definitions):
    return {
        family: [name for name, row in definitions.items() if row["family"] == family]
        for family in sorted({row["family"] for row in definitions.values()})
    }


def _write_training_artifact(root: Path, *, suffix: str = "test-suffix") -> Path:
    archive = root / "data" / "processed" / "features-v1" / f"development-{suffix}"
    archive.mkdir(parents=True)
    definitions = registry()
    registry_payload = {
        name: {**row, "data_type": "float64"} for name, row in definitions.items()
    }
    payloads = {
        "historical.parquet": b"historical-bytes",
        "labels.parquet": b"labels-bytes",
        "eligibility.parquet": b"eligibility-bytes",
        "registry.json": json.dumps(registry_payload).encode(),
    }
    for name, payload in payloads.items():
        (archive / name).write_bytes(payload)
    manifest = {
        "scope": "development",
        "dataset_revision": "01a4be637d72261d180f14a96c3c1aec8c0c1e1e",
        "preprocessing_schema_version": "1.0",
        "feature_schema_version": "1.0",
        "start": "2024-03-28",
        "cutoff": "2024-05-08",
        "inference_date": "2024-05-09",
        "predictors": list(definitions),
        "families": _families(definitions),
        "sha256": {name: sha256(archive / name) for name in payloads},
    }
    (archive / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    configs = root / "configs"
    configs.mkdir()
    (configs / "baselines.toml").write_text(
        f'phase6_suffix = "{suffix}"\n', encoding="utf-8"
    )
    return archive


def test_verify_training_features_accepts_checksummed_development_artifact(tmp_path):
    archive = _write_training_artifact(tmp_path)

    resolved, manifest, paths = verify_training_features(tmp_path)

    assert resolved == archive.resolve()
    assert manifest["scope"] == "development"
    assert set(paths) == {
        "historical.parquet",
        "labels.parquet",
        "eligibility.parquet",
    }
    assert all(path.is_file() for path in paths.values())


def test_verify_training_features_rejects_tampering_and_wrong_period(tmp_path):
    archive = _write_training_artifact(tmp_path)
    (archive / "historical.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        verify_training_features(tmp_path)

    root = tmp_path / "other"
    archive = _write_training_artifact(root)
    manifest = json.loads((archive / "manifest.json").read_text())
    manifest["cutoff"] = "2024-05-09"
    (archive / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="cutoff|training"):
        verify_training_features(root)

    root2 = tmp_path / "scope"
    archive = _write_training_artifact(root2)
    manifest = json.loads((archive / "manifest.json").read_text())
    manifest["scope"] = "sample"
    (archive / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="scope|development"):
        verify_training_features(root2)


def test_training_artifact_path_rejects_prohibited_and_escaping_files(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "historical.parquet").write_bytes(b"ok")
    (archive / "eval.parquet").write_bytes(b"sealed")

    with pytest.raises(ValueError, match="sealed|prohibited"):
        training_artifact_path(archive, "eval.parquet")
    with pytest.raises(ValueError, match="Unsupported|training-only"):
        training_artifact_path(archive, "inference.parquet")
    with pytest.raises(ValueError, match="Unsupported|training-only|escape"):
        training_artifact_path(archive, "../outside.parquet")
    with pytest.raises(ValueError, match="Unsupported|training-only"):
        training_artifact_path(archive, "predictions.parquet")


def test_authorized_training_dates_are_strictly_bounded_to_may_8():
    assert ensure_authorized_training_date("2024-03-28") == date(2024, 3, 28)
    assert ensure_authorized_training_date("2024-05-08") == date(2024, 5, 8)
    for prohibited in ("2024-03-27", "2024-05-09", "2024-05-29", "2024-05-30"):
        with pytest.raises(ValueError, match="Prohibited date"):
            ensure_authorized_training_date(prohibited)
    with pytest.raises(ValueError, match="Prohibited date"):
        ensure_authorized_training_date(date(2024, 6, 26))


def test_bounded_row_positions_are_deterministic_unique_and_spread():
    first = select_bounded_row_positions(50_000, 10_000)
    second = select_bounded_row_positions(50_000, 10_000)
    np.testing.assert_array_equal(first, second)
    assert len(first) == 10_000
    assert first[0] == 0 and first[-1] == 49_999
    assert np.all(np.diff(first) > 0)
    assert 100 in first or 101 in first

    full = select_bounded_row_positions(50_000, 50_000)
    assert len(full) == 50_000
    assert full[0] == 0 and full[-1] == 49_999

    for bad in [(0, 1), (10, 0), (10, 11), (True, 1)]:
        with pytest.raises(ValueError):
            select_bounded_row_positions(*bad)


def test_training_row_keys_allow_same_series_across_days_but_reject_duplicates():
    features = pd.DataFrame(
        {
            "store_id": [1, 1],
            "product_id": [10, 10],
            "target_date": pd.to_datetime(["2024-05-07", "2024-05-08"]),
        }
    )
    labels = features.copy()
    verify_training_row_keys(features, labels, key_columns=("store_id", "product_id"))

    duplicate = pd.concat([features, features.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate business key"):
        verify_training_row_keys(
            duplicate, duplicate, key_columns=("store_id", "product_id")
        )

    changed_date = labels.copy()
    changed_date.loc[0, "target_date"] = pd.Timestamp("2024-05-06")
    with pytest.raises(ValueError, match="business keys differ"):
        verify_training_row_keys(
            features, changed_date, key_columns=("store_id", "product_id")
        )

    with pytest.raises(ValueError, match="Missing"):
        verify_training_row_keys(
            features.drop(columns="target_date"),
            labels,
            key_columns=("store_id", "product_id"),
        )


def test_describe_array_records_actual_properties_and_sharing(tmp_path):
    base = np.arange(24, dtype=np.float32).reshape(4, 6)
    view = base[:, :3]
    copy = base[:, :3].copy()
    f_order = np.asfortranarray(base)

    info = describe_array(view, input_array=base)
    assert info["dtype"] == "float32"
    assert info["shape"] == [4, 3]
    assert info["nbytes"] == view.nbytes == 4 * 3 * 4
    assert info["strides"] == [int(step) for step in view.strides]
    assert info["c_contiguous"] is False
    assert info["f_contiguous"] is False
    assert info["owndata"] is False
    assert info["is_memmap"] is False
    assert info["shares_memory_with_input"] is True

    copied = describe_array(copy, input_array=base)
    assert copied["shares_memory_with_input"] is False
    assert copied["owndata"] is True

    transposed = describe_array(f_order, input_array=base)
    assert transposed["f_contiguous"] is True

    memmap_path = tmp_path / "matrix.bin"
    mapped = np.memmap(memmap_path, mode="w+", dtype=np.float32, shape=(4, 6))
    mapped[:] = base
    mapped.flush()
    mapped_info = describe_array(mapped)
    assert mapped_info["is_memmap"] is True
    assert mapped_info["nbytes"] == mapped.nbytes


def test_imputer_output_dtype_is_measured_not_assumed():
    x = np.array([[1.0, np.nan], [3.0, np.nan], [5.0, 2.0]], dtype=np.float32)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    output = imputer.fit_transform(x)

    info = describe_array(output, input_array=x)

    assert info["dtype"] == str(output.dtype)
    assert info["shape"] == list(output.shape)
    assert info["nbytes"] == int(output.nbytes)
    assert info["shares_memory_with_input"] is False


def test_preflight_memory_gate_and_projection_are_conservative():
    assert DEFAULT_MAX_PROCESS_MEMORY_BYTES == 2_500_000_000
    assert SYSTEM_MIN_AVAILABLE_BYTES == 2_500_000_000
    assert projected_peak_bytes(50_000, 57) == 50_000 * 57 * 4 * 6

    snapshot = MemorySnapshot(
        rss_bytes=100_000_000,
        tree_rss_bytes=100_000_000,
        available_bytes=3_000_000_000,
        peak_wset_bytes=120_000_000,
        child_count=0,
        timestamp=time.monotonic(),
    )
    assert preflight_real_profile(snapshot, rows=50_000, cols=57) == (
        50_000 * 57 * 4 * 6
    )

    low_memory = MemorySnapshot(
        rss_bytes=100_000_000,
        tree_rss_bytes=100_000_000,
        available_bytes=2_400_000_000,
        peak_wset_bytes=120_000_000,
        child_count=0,
        timestamp=time.monotonic(),
    )
    with pytest.raises(BudgetExceededError, match="available"):
        preflight_real_profile(low_memory, rows=10_000, cols=57)

    high_tree = MemorySnapshot(
        rss_bytes=2_450_000_000,
        tree_rss_bytes=2_450_000_000,
        available_bytes=3_000_000_000,
        peak_wset_bytes=2_450_000_000,
        child_count=0,
        timestamp=time.monotonic(),
    )
    with pytest.raises(BudgetExceededError, match="[Pp]rojected"):
        preflight_real_profile(high_tree, rows=50_000, cols=57)

    incomplete = MemorySnapshot(
        rss_bytes=100_000_000,
        tree_rss_bytes=100_000_000,
        available_bytes=3_000_000_000,
        peak_wset_bytes=120_000_000,
        child_count=1,
        timestamp=time.monotonic(),
        inaccessible_children=1,
        accounting_complete=False,
    )
    with pytest.raises(BudgetExceededError, match="accounting"):
        preflight_real_profile(incomplete, rows=10_000, cols=57)


def test_validate_diagnostic_request_bounds_rows_and_choices():
    validate_diagnostic_request(
        10_000, ["A", "B"], ["linear_regression", "random_forest"]
    )
    validate_diagnostic_request(100_000, ["B"], ["ridge"])
    for rows in (0, -5, 100_001, True):
        with pytest.raises(ValueError):
            validate_diagnostic_request(rows, ["A"], ["ridge"])
    with pytest.raises(ValueError):
        validate_diagnostic_request(10_000, ["C"], ["ridge"])
    with pytest.raises(ValueError):
        validate_diagnostic_request(10_000, ["A"], ["xgboost"])


def test_array_and_feature_comparisons_are_nan_aware():
    first = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    second = np.array([1.0, np.nan, 3.0], dtype=np.float64)
    assert array_comparison(first, second)["all_equal"] is True

    changed = np.array([1.0, 2.0, np.nan], dtype=np.float32)
    mismatch = array_comparison(first, changed)
    assert mismatch["all_equal"] is False
    assert mismatch["nan_mismatches"] == 2
    assert mismatch["value_mismatches"] == 0

    index = pd.MultiIndex.from_arrays([[1, 1], [10, 20]], names=["store_id", "x"])
    reference = pd.DataFrame({"lag": [1.0, np.nan], "flag": [True, False]}, index=index)
    generated = reference.copy()
    assert feature_comparison(generated, reference, ["lag", "flag"])["all_equal"]
    generated.loc[(1, 20), "lag"] = 9.0
    result = feature_comparison(generated, reference, ["lag", "flag"])
    assert result["all_equal"] is False
    assert result["total_mismatches"] == 1
    assert result["columns"]["lag"]["mismatches"] == 1

    with pytest.raises(ValueError, match="index"):
        feature_comparison(generated.iloc[:1], reference, ["lag"])


def test_profile_report_is_atomic_and_never_overwrites_existing(tmp_path):
    path = tmp_path / "nested" / "profile.json"
    write_profile_report(path, {"note": "first", "value": 1})
    assert json.loads(path.read_text(encoding="utf-8")) == {"note": "first", "value": 1}

    with pytest.raises(FileExistsError):
        write_profile_report(path, {"note": "second"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"note": "first", "value": 1}

    bad = tmp_path / "bad.json"
    with pytest.raises(TypeError):
        write_profile_report(bad, {"value": object()})
    assert not bad.exists()


def test_supervised_subprocess_reports_success_timeout_and_budget():
    ok = run_supervised_subprocess(
        [sys.executable, "-c", "print('ready')"],
        timeout_seconds=10,
        max_process_bytes=256_000_000,
        poll_interval=0.02,
    )
    assert ok["returncode"] == 0
    assert ok["timed_out"] is False
    assert ok["killed_reason"] is None
    assert "ready" in ok["stdout"]

    timed = run_supervised_subprocess(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        timeout_seconds=0.3,
        max_process_bytes=256_000_000,
        poll_interval=0.02,
    )
    assert timed["timed_out"] is True
    assert timed["killed_reason"] == "timeout"
    assert timed["duration_seconds"] < 5
    assert not psutil.pid_exists(timed["pid"]) or timed["returncode"] is not None

    over = run_supervised_subprocess(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        timeout_seconds=10,
        max_process_bytes=1,
        poll_interval=0.02,
    )
    assert over["killed_reason"] == "memory_budget_exceeded"
    assert over["timed_out"] is False
    assert over["duration_seconds"] < 5


def test_authorized_dates_accept_timestamps_and_reject_invalid_values():
    assert ensure_authorized_training_date(pd.Timestamp("2024-05-08")) == date(
        2024, 5, 8
    )
    assert ensure_authorized_training_date(datetime(2024, 5, 8, 12, 30)) == date(
        2024, 5, 8
    )
    with pytest.raises(ValueError, match="Invalid ISO"):
        ensure_authorized_training_date("not-a-date")
    with pytest.raises(ValueError, match="Unsupported date"):
        ensure_authorized_training_date(123)


def test_training_artifact_path_rejects_symlink_and_escape(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "historical.parquet").write_bytes(b"x")
    with monkeypatch.context() as patch:
        patch.setattr(Path, "is_symlink", lambda self: True)
        with pytest.raises(ValueError, match="symlink"):
            training_artifact_path(archive, "historical.parquet")

    real_resolve = Path.resolve
    archive_resolved = real_resolve(archive)

    def escape_resolve(self, *args, **kwargs):
        if self == archive_resolved:
            return archive_resolved
        if self.parent == archive_resolved and self.name == "historical.parquet":
            return tmp_path / "outside"
        return real_resolve(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", escape_resolve)
        with pytest.raises(ValueError, match="escapes archive"):
            training_artifact_path(archive, "historical.parquet")


def test_verify_training_features_structural_failures(tmp_path):
    missing_config = tmp_path / "empty"
    missing_config.mkdir()
    with pytest.raises(ValueError, match="Missing frozen baseline"):
        verify_training_features(missing_config)

    bad_suffix = tmp_path / "badsuffix"
    configs = bad_suffix / "configs"
    configs.mkdir(parents=True)
    (configs / "baselines.toml").write_text('phase6_suffix = "../bad"\n')
    with pytest.raises(ValueError, match="Invalid Phase 6 artifact suffix"):
        verify_training_features(bad_suffix)

    missing_archive = tmp_path / "missing"
    configs = missing_archive / "configs"
    configs.mkdir(parents=True)
    (configs / "baselines.toml").write_text('phase6_suffix = "absent"\n')
    with pytest.raises(ValueError, match="Missing pinned development"):
        verify_training_features(missing_archive)

    no_manifest = tmp_path / "nomanifest"
    archive = no_manifest / "data" / "processed" / "features-v1" / "development-x"
    archive.mkdir(parents=True)
    configs = no_manifest / "configs"
    configs.mkdir()
    (configs / "baselines.toml").write_text('phase6_suffix = "x"\n')
    with pytest.raises(ValueError, match="Missing development Phase 6 manifest"):
        verify_training_features(no_manifest)


def _mutate_manifest(root: Path, mutate) -> None:
    archive = root / "data" / "processed" / "features-v1" / "development-test-suffix"
    manifest_path = archive / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    mutate(manifest)
    manifest_path.write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    ("field", "value", "pattern"),
    [
        ("dataset_revision", "other", "dataset revision"),
        ("preprocessing_schema_version", "2.0", "schema version"),
        ("predictors", ["only_one"], "predictor list"),
        ("families", {"A": []}, "feature families"),
        ("sha256", "not-a-dict", "checksums"),
    ],
)
def test_verify_training_features_manifest_integrity_fields(
    tmp_path, field, value, pattern
):
    root = tmp_path / field
    _write_training_artifact(root)

    def mutate(manifest):
        manifest[field] = value

    _mutate_manifest(root, mutate)
    with pytest.raises(ValueError, match=pattern):
        verify_training_features(root)


def test_verify_training_features_registry_and_file_failures(tmp_path):
    missing_registry = tmp_path / "noregistry"
    archive = _write_training_artifact(missing_registry)
    (archive / "registry.json").unlink()
    with pytest.raises(ValueError, match="Missing Phase 6 feature registry"):
        verify_training_features(missing_registry)

    mismatch = tmp_path / "mismatch"
    archive = _write_training_artifact(mismatch)
    archived = json.loads((archive / "registry.json").read_text())
    first = next(iter(archived))
    archived[first]["family"] = "Z"
    (archive / "registry.json").write_text(json.dumps(archived))
    with pytest.raises(ValueError, match="registry differs"):
        verify_training_features(mismatch)

    missing_file = tmp_path / "missingfile"
    archive = _write_training_artifact(missing_file)
    (archive / "historical.parquet").unlink()
    with pytest.raises(ValueError, match="Missing training-only artifact file"):
        verify_training_features(missing_file)


def test_row_position_and_array_helper_errors(monkeypatch):
    def duplicate_linspace(*args, **kwargs):
        return np.zeros(4, dtype=np.int64)

    with monkeypatch.context() as patch:
        patch.setattr(md.np, "linspace", duplicate_linspace)
        with pytest.raises(ValueError, match="unique deterministic"):
            select_bounded_row_positions(10, 4)

    with pytest.raises(TypeError, match="numpy.ndarray"):
        describe_array([1.0])
    with pytest.raises(TypeError, match="input_array"):
        describe_array(np.ones(2), input_array=[1.0])
    with pytest.raises(ValueError, match="shapes differ"):
        array_comparison(np.ones(2), np.ones(3))
    all_nan = array_comparison(np.array([np.nan]), np.array([np.nan]))
    assert all_nan["all_equal"] is True
    assert all_nan["max_abs_diff"] == 0.0


def test_profile_report_race_checks_and_cleanup_on_write_failure(tmp_path, monkeypatch):
    real_exists = Path.exists

    def sequence_exists(sequence, target):
        iterator = iter(sequence)

        def fake_exists(self):
            if self == target:
                return next(iterator)
            return real_exists(self)

        return fake_exists

    race_dir = tmp_path / "race"
    race_dir.mkdir()
    target = race_dir / "report.json"
    with monkeypatch.context() as patch:
        patch.setattr(Path, "exists", sequence_exists([False, True], target))
        with pytest.raises(FileExistsError):
            write_profile_report(target, {"value": 1})
    assert not real_exists(target)
    assert list(race_dir.iterdir()) == []

    race2 = tmp_path / "race2"
    race2.mkdir()
    target2 = race2 / "report.json"
    with monkeypatch.context() as patch:
        patch.setattr(Path, "exists", sequence_exists([False, False, True], target2))
        with pytest.raises(FileExistsError):
            write_profile_report(target2, {"value": 1})
    assert not real_exists(target2)
    assert list(race2.iterdir()) == []

    failure_dir = tmp_path / "replace_failure"
    failure_dir.mkdir()
    target3 = failure_dir / "report.json"

    def failing_replace(*args, **kwargs):
        raise OSError("replace failed")

    with monkeypatch.context() as patch:
        patch.setattr(md.os, "replace", failing_replace)
        with pytest.raises(OSError, match="replace failed"):
            write_profile_report(target3, {"value": 1})
    assert list(failure_dir.iterdir()) == []


def test_tree_rss_accounts_for_access_denied_and_missing_children(monkeypatch):
    class DeniedMemory:
        def memory_info(self):
            raise psutil.AccessDenied(pid=1)

    class MissingMemory:
        def memory_info(self):
            raise psutil.NoSuchProcess(1)

    class DeniedChildren:
        def memory_info(self):
            return types.SimpleNamespace(rss=50)

        def children(self, recursive=True):
            raise psutil.AccessDenied(pid=1)

    class MissingChild:
        def memory_info(self):
            raise psutil.NoSuchProcess(2)

    class DeniedChild:
        def memory_info(self):
            raise psutil.AccessDenied(pid=2)

    class ParentWithChildren:
        def __init__(self, children):
            self._children = children

        def memory_info(self):
            return types.SimpleNamespace(rss=50)

        def children(self, recursive=True):
            return self._children

    assert md._tree_rss(DeniedMemory()) == (0, False)
    assert md._tree_rss(MissingMemory()) == (None, False)
    assert md._tree_rss(DeniedChildren()) == (50, False)
    assert md._tree_rss(ParentWithChildren([MissingChild()])) == (50, True)
    assert md._tree_rss(ParentWithChildren([DeniedChild()])) == (50, False)


def test_terminate_tree_handles_missing_process_and_errors(monkeypatch):
    class Child:
        def kill(self):
            raise psutil.NoSuchProcess(1)

    class Parent:
        def children(self, recursive=True):
            return [Child()]

    class DummyProc:
        pid = 123

        def kill(self):
            raise OSError("already gone")

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("cmd", timeout)

    with monkeypatch.context() as patch:
        patch.setattr(md.psutil, "Process", lambda pid: Parent())
        md._terminate_tree(DummyProc())

    class WaitableProc:
        pid = 124

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 0

    def denied(pid):
        raise psutil.AccessDenied(pid=pid)

    with monkeypatch.context() as patch:
        patch.setattr(md.psutil, "Process", denied)
        md._terminate_tree(WaitableProc())


def test_supervised_subprocess_invalid_settings_and_monitor_edges(monkeypatch):
    with pytest.raises(ValueError, match="Invalid supervised"):
        run_supervised_subprocess([], timeout_seconds=1)
    with pytest.raises(ValueError, match="Invalid supervised"):
        run_supervised_subprocess([sys.executable, "-c", "pass"], timeout_seconds=0)

    def missing_process(pid):
        raise psutil.NoSuchProcess(pid)

    with monkeypatch.context() as patch:
        patch.setattr(md.psutil, "Process", missing_process)
        result = run_supervised_subprocess(
            [sys.executable, "-c", "print('ok')"],
            timeout_seconds=10,
            poll_interval=0.02,
        )
    assert result["returncode"] == 0
    assert result["stdout"].strip() == "ok"

    class IncompleteMonitor:
        def memory_info(self):
            return types.SimpleNamespace(rss=100)

        def children(self, recursive=True):
            raise psutil.AccessDenied(pid=1)

    with monkeypatch.context() as patch:
        patch.setattr(md.psutil, "Process", lambda pid: IncompleteMonitor())
        incomplete = run_supervised_subprocess(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            timeout_seconds=10,
            poll_interval=0.02,
        )
    assert incomplete["killed_reason"] == "incomplete_accounting"
    assert incomplete["accounting_complete"] is False
    assert incomplete["timed_out"] is False


def test_supervised_worker_drains_large_progress_output():
    result = run_supervised_subprocess(
        [
            sys.executable,
            "-c",
            "import sys; print('x' * 100000); print('y' * 100000, file=sys.stderr)",
        ],
        timeout_seconds=5,
    )
    assert result["returncode"] == 0
    assert not result["timed_out"]
    assert len(result["stdout"].strip()) == 100000
    assert len(result["stderr"].strip()) == 100000
