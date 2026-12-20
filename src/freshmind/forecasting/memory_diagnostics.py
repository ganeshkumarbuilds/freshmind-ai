"""Bounded training-only diagnostics for real Phase 8 memory behavior.

All helpers in this module are deliberately conservative:

* only the pinned development Phase 6 artifact is accepted;
* only the training-only period (2024-03-28 through 2024-05-08) may be read;
* the sealed final evaluation file (``eval.parquet``) is rejected by name;
* projected peaks use the existing 6x float32 conservative multiplier and the
  frozen 2.5 GB process-tree ceiling and system-available preflight gate.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from freshmind.data.acquisition import sha256
from freshmind.features.registry import registry
from freshmind.forecasting.resource_monitor import (
    DEFAULT_MAX_PROCESS_MEMORY_BYTES,
    SUPPORTED_FEATURE_SETS,
    SUPPORTED_MODELS,
    BudgetExceededError,
    MemorySnapshot,
    check_memory_budget,
    estimate_matrix_bytes,
)
from freshmind.preprocessing.loading import REVISION

TRAINING_START = date(2024, 3, 28)
TRAINING_END = date(2024, 5, 8)
SYSTEM_MIN_AVAILABLE_BYTES = 2_500_000_000
MAX_DIAGNOSTIC_ROWS = 100_000
CONSERVATIVE_MULTIPLIER = 6
TRAINING_ARTIFACT_FILES = (
    "historical.parquet",
    "labels.parquet",
    "eligibility.parquet",
)
_ALLOWED_ARTIFACT_FILES = frozenset(
    (*TRAINING_ARTIFACT_FILES, "registry.json", "manifest.json")
)
PROHIBITED_ARTIFACT_FILES = frozenset({"eval.parquet"})


def ensure_authorized_training_date(value: Any) -> date:
    """Accept only dates inside the training-only Phase 6 period."""
    if isinstance(value, pd.Timestamp):
        resolved = value.date()
    elif isinstance(value, datetime):
        resolved = value.date()
    elif isinstance(value, date):
        resolved = value
    elif isinstance(value, str):
        try:
            resolved = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO date: {value!r}") from exc
    else:
        raise ValueError(f"Unsupported date value: {value!r}")
    if not TRAINING_START <= resolved <= TRAINING_END:
        raise ValueError(
            f"Prohibited date {resolved.isoformat()}: only training-only period "
            f"{TRAINING_START.isoformat()} through {TRAINING_END.isoformat()} is authorized"
        )
    return resolved


def training_artifact_path(archive: Path, name: str) -> Path:
    """Resolve an authorized training-only artifact file inside ``archive``."""
    if not isinstance(name, str) or any(part in name for part in ("/", "\\", "..")):
        raise ValueError(f"Unsupported training-only artifact file: {name!r}")
    if name.lower() in PROHIBITED_ARTIFACT_FILES:
        raise ValueError(
            f"{name} is the sealed final evaluation dataset and is prohibited"
        )
    if name not in _ALLOWED_ARTIFACT_FILES:
        raise ValueError(f"Unsupported training-only artifact file: {name}")
    base = Path(archive).resolve()
    candidate = base / name
    if candidate.is_symlink():
        raise ValueError(f"Prohibited symlink in training artifact: {name}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"Training artifact path escapes archive: {name}")
    return resolved


def verify_training_features(
    root: Path,
) -> tuple[Path, dict[str, Any], dict[str, Path]]:
    """Verify the pinned training-only development Phase 6 artifact."""
    root = Path(root).resolve()
    baseline_path = root / "configs" / "baselines.toml"
    try:
        import tomllib

        baseline = tomllib.loads(baseline_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError("Missing frozen baseline configuration") from exc
    suffix = baseline.get("phase6_suffix")
    if (
        not isinstance(suffix, str)
        or not suffix
        or any(part in suffix for part in ("/", "\\", ".."))
    ):
        raise ValueError(
            "Invalid Phase 6 artifact suffix in frozen baseline configuration"
        )

    features_root = (root / "data" / "processed" / "features-v1").resolve()
    archive = (features_root / f"development-{suffix}").resolve()
    if not archive.is_dir() or not archive.is_relative_to(features_root):
        raise ValueError("Missing pinned development Phase 6 feature artifact")

    manifest_path = training_artifact_path(archive, "manifest.json")
    if not manifest_path.is_file():
        raise ValueError("Missing development Phase 6 manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    definitions = registry()
    expected_predictors = list(definitions)
    expected_families = {
        family: [name for name, row in definitions.items() if row["family"] == family]
        for family in sorted({row["family"] for row in definitions.values()})
    }
    if manifest.get("scope") != "development":
        raise ValueError("Incompatible Phase 6 scope: expected development")
    if manifest.get("dataset_revision") != REVISION:
        raise ValueError("Incompatible Phase 6 dataset revision")
    if (
        manifest.get("preprocessing_schema_version") != "1.0"
        or manifest.get("feature_schema_version") != "1.0"
    ):
        raise ValueError("Incompatible Phase 6 schema version")
    if (
        manifest.get("start") != TRAINING_START.isoformat()
        or manifest.get("cutoff") != TRAINING_END.isoformat()
        or manifest.get("inference_date")
        != (TRAINING_END + timedelta(days=1)).isoformat()
    ):
        raise ValueError(
            "Phase 6 artifact period is not the authorized training-only cutoff"
        )
    if manifest.get("predictors") != expected_predictors:
        raise ValueError("Phase 6 predictor list differs from the feature contract")
    if manifest.get("families") != expected_families:
        raise ValueError("Phase 6 feature families differ from the feature contract")

    registry_path = training_artifact_path(archive, "registry.json")
    if not registry_path.is_file():
        raise ValueError("Missing Phase 6 feature registry")
    archived_definitions = json.loads(registry_path.read_text(encoding="utf-8"))
    if (
        not isinstance(archived_definitions, dict)
        or set(archived_definitions) != set(definitions)
        or any(
            {
                key: value
                for key, value in archived_definitions[name].items()
                if key != "data_type"
            }
            != definitions[name]
            or archived_definitions[name].get("data_type")
            not in {"bool", "int64", "float64"}
            for name in definitions
        )
    ):
        raise ValueError("Phase 6 registry differs from the feature contract")

    digests = manifest.get("sha256")
    if not isinstance(digests, dict):
        raise ValueError("Phase 6 manifest is missing checksums")
    paths: dict[str, Path] = {}
    for name in TRAINING_ARTIFACT_FILES:
        path = training_artifact_path(archive, name)
        if not path.is_file():
            raise ValueError(f"Missing training-only artifact file: {name}")
        expected = digests.get(name)
        if not isinstance(expected, str) or sha256(path) != expected:
            raise ValueError(f"Training artifact checksum mismatch: {name}")
        paths[name] = path
    return archive, manifest, paths


def validate_diagnostic_request(
    rows: int, feature_sets_list: list[str], models: list[str]
) -> None:
    """Validate bounded diagnostic dimensions before any matrix is allocated."""
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise ValueError("rows must be an integer")
    if rows < 1 or rows > MAX_DIAGNOSTIC_ROWS:
        raise ValueError(
            f"rows must be between 1 and {MAX_DIAGNOSTIC_ROWS} for bounded diagnostics"
        )
    if (
        not isinstance(feature_sets_list, (list, tuple))
        or not feature_sets_list
        or any(name not in SUPPORTED_FEATURE_SETS for name in feature_sets_list)
    ):
        raise ValueError("feature sets must be a non-empty subset of ('A', 'B')")
    if (
        not isinstance(models, (list, tuple))
        or not models
        or any(name not in SUPPORTED_MODELS for name in models)
    ):
        raise ValueError("models must contain only supported Phase 8 model names")


def select_bounded_row_positions(total_rows: int, sample_rows: int) -> np.ndarray:
    """Deterministically select evenly spread unique row positions."""
    for value in (total_rows, sample_rows):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("Row counts must be positive integers")
    if total_rows < 1 or sample_rows < 1 or sample_rows > total_rows:
        raise ValueError("sample_rows must be between 1 and total_rows")
    if sample_rows == total_rows:
        return np.arange(total_rows, dtype=np.int64)
    positions = np.linspace(0, total_rows - 1, sample_rows, dtype=np.int64)
    if len(np.unique(positions)) != sample_rows:
        raise ValueError("Unable to select unique deterministic row positions")
    return positions


def verify_training_row_keys(
    feature_keys: pd.DataFrame,
    label_keys: pd.DataFrame,
    *,
    key_columns: tuple[str, ...],
    date_column: str = "target_date",
) -> None:
    """Require aligned feature/label rows and unique business key per date."""
    required = [*key_columns, date_column]
    for label, frame in (("feature", feature_keys), ("label", label_keys)):
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing {label} key columns: {missing}")
    if len(feature_keys) != len(label_keys):
        raise ValueError("Feature and label row counts differ")
    feature_ordered = feature_keys[required].reset_index(drop=True)
    label_ordered = label_keys[required].reset_index(drop=True)
    for column in required:
        if not feature_ordered[column].equals(label_ordered[column]):
            raise ValueError("Feature and label business keys differ")
    dated_keys = pd.MultiIndex.from_frame(feature_ordered)
    if not dated_keys.is_unique:
        raise ValueError("Duplicate business key in bounded training rows")


def describe_array(
    array: np.ndarray, *, input_array: np.ndarray | None = None
) -> dict[str, Any]:
    """Describe an actual ndarray without claiming RSS equals ``nbytes``."""
    if not isinstance(array, np.ndarray):
        raise TypeError("describe_array requires a numpy.ndarray")
    if input_array is not None and not isinstance(input_array, np.ndarray):
        raise TypeError("input_array must be a numpy.ndarray or None")
    shares: bool | None = None
    if input_array is not None:
        shares = bool(array is input_array or np.shares_memory(array, input_array))
    return {
        "dtype": str(array.dtype),
        "shape": [int(dim) for dim in array.shape],
        "nbytes": int(array.nbytes),
        "strides": [int(step) for step in array.strides],
        "c_contiguous": bool(array.flags.c_contiguous),
        "f_contiguous": bool(array.flags.f_contiguous),
        "owndata": bool(array.flags.owndata),
        "writable": bool(array.flags.writeable),
        "is_memmap": bool(isinstance(array, np.memmap)),
        "shares_memory_with_input": shares,
        "same_object_as_input": bool(input_array is not None and array is input_array),
        "input_is_memmap": bool(
            input_array is not None and isinstance(input_array, np.memmap)
        ),
        "base_is_none": bool(array.base is None),
    }


def projected_peak_bytes(rows: int, cols: int) -> int:
    """Conservative projected allocation using the frozen 6x float32 factor."""
    return estimate_matrix_bytes(rows, cols, np.float32) * CONSERVATIVE_MULTIPLIER


def preflight_real_profile(
    snapshot: MemorySnapshot,
    *,
    rows: int,
    cols: int,
    max_process_bytes: int = DEFAULT_MAX_PROCESS_MEMORY_BYTES,
    min_available_bytes: int = SYSTEM_MIN_AVAILABLE_BYTES,
) -> int:
    """Fail closed when conservative projected allocation would exceed ceilings."""
    projected = projected_peak_bytes(rows, cols)
    check_memory_budget(
        snapshot,
        max_process_bytes=max_process_bytes,
        min_available_bytes=min_available_bytes,
        stage="real-profile-preflight",
    )
    if snapshot.tree_rss_bytes + projected > max_process_bytes:
        raise BudgetExceededError(
            f"Projected peak {snapshot.tree_rss_bytes + projected} bytes "
            f"(current {snapshot.tree_rss_bytes} + projected {projected}) "
            f"would exceed ceiling {max_process_bytes} bytes"
        )
    return projected


def array_comparison(generated: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    """Compare two arrays with NaN-aware equality."""
    left = np.asarray(generated)
    right = np.asarray(reference)
    if left.shape != right.shape:
        raise ValueError("Array shapes differ")
    left_values = left.astype(np.float64, copy=False)
    right_values = right.astype(np.float64, copy=False)
    left_nan = np.isnan(left_values)
    right_nan = np.isnan(right_values)
    nan_mismatches = int((left_nan != right_nan).sum())
    both = ~(left_nan | right_nan)
    if both.any():
        differences = np.abs(left_values[both] - right_values[both])
        value_mismatches = int((differences > 1e-12).sum())
        max_abs_diff = float(differences.max())
    else:
        value_mismatches = 0
        max_abs_diff = 0.0
    return {
        "shape": [int(dim) for dim in left.shape],
        "all_equal": nan_mismatches == 0 and value_mismatches == 0,
        "nan_mismatches": nan_mismatches,
        "value_mismatches": value_mismatches,
        "max_abs_diff": max_abs_diff,
    }


def feature_comparison(
    generated: pd.DataFrame, reference: pd.DataFrame, feature_names: list[str]
) -> dict[str, Any]:
    """Compare generated features against existing Phase 6 features."""
    if not generated.index.equals(reference.index):
        raise ValueError("Feature comparison indexes differ")
    columns: dict[str, dict[str, Any]] = {}
    total = 0
    for name in feature_names:
        result = array_comparison(
            generated[name].to_numpy(), reference[name].to_numpy()
        )
        mismatches = result["nan_mismatches"] + result["value_mismatches"]
        if mismatches:
            columns[name] = {
                "mismatches": mismatches,
                "nan_mismatches": result["nan_mismatches"],
                "value_mismatches": result["value_mismatches"],
                "max_abs_diff": result["max_abs_diff"],
            }
            total += mismatches
    return {
        "rows": int(len(generated)),
        "features": len(feature_names),
        "all_equal": total == 0,
        "total_mismatches": total,
        "columns": columns,
    }


def write_profile_report(path: Path, payload: dict[str, Any]) -> Path:
    """Atomically write a JSON report, refusing to overwrite an existing one."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing profiling report: {path}"
        )
    text = json.dumps(payload, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing profiling report: {path}"
        )
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing profiling report: {path}"
            )
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return path


def _tree_rss(process: psutil.Process) -> tuple[int | None, bool]:
    try:
        total = int(process.memory_info().rss)
    except psutil.NoSuchProcess:
        return None, False
    except psutil.AccessDenied:
        return 0, False
    try:
        children = process.children(recursive=True)
    except psutil.NoSuchProcess:
        return None, False
    except psutil.AccessDenied:
        return total, False
    complete = True
    for child in children:
        try:
            total += int(child.memory_info().rss)
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            complete = False
    return total, complete


def _terminate_tree(proc: subprocess.Popen) -> None:
    try:
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        parent = None
        children = []
    for child in children:
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def run_supervised_subprocess(
    command: list[str],
    *,
    timeout_seconds: float,
    max_process_bytes: int = DEFAULT_MAX_PROCESS_MEMORY_BYTES,
    poll_interval: float = 0.05,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    parent_tree: bool = False,
) -> dict[str, Any]:
    """Run a bounded worker subprocess with external tree-RSS supervision."""
    if not command or timeout_seconds <= 0 or poll_interval <= 0:
        raise ValueError("Invalid supervised subprocess settings")
    started = time.monotonic()
    # Redirect to disk so native workers cannot block on a full output pipe.
    with (
        tempfile.TemporaryFile(
            mode="w+t", encoding="utf8", errors="replace"
        ) as stdout_file,
        tempfile.TemporaryFile(
            mode="w+t", encoding="utf8", errors="replace"
        ) as stderr_file,
    ):
        proc = subprocess.Popen(
            command,
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
            cwd=None if cwd is None else str(cwd),
            env=env,
        )
        try:
            monitor = psutil.Process() if parent_tree else psutil.Process(proc.pid)
        except psutil.NoSuchProcess:
            monitor = None
        peak_tree_rss = 0
        killed_reason: str | None = None
        incomplete = False
        timed_out = False
        while True:
            code = proc.poll()
            if monitor is not None:
                tree_rss, complete = _tree_rss(monitor)
                if tree_rss is not None:
                    if complete:
                        peak_tree_rss = max(peak_tree_rss, tree_rss)
                    else:
                        incomplete = True
            if code is not None:
                break
            if incomplete:
                killed_reason = "incomplete_accounting"
                break
            if peak_tree_rss > max_process_bytes:
                killed_reason = "memory_budget_exceeded"
                break
            if time.monotonic() - started > timeout_seconds:
                timed_out = True
                killed_reason = "timeout"
                break
            time.sleep(poll_interval)
        if killed_reason is not None:
            _terminate_tree(proc)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _terminate_tree(proc)
            proc.wait()
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read()
        stderr = stderr_file.read()
    return {
        "command": list(command),
        "pid": int(proc.pid),
        "returncode": proc.returncode,
        "duration_seconds": max(0.0, time.monotonic() - started),
        "peak_tree_rss_bytes_sampled": int(peak_tree_rss),
        "timed_out": bool(timed_out),
        "killed_reason": killed_reason,
        "accounting_complete": not incomplete,
        "max_process_bytes": int(max_process_bytes),
        "timeout_seconds": float(timeout_seconds),
        "stdout": stdout or "",
        "stderr": stderr or "",
    }
