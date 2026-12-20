"""Bounded resource monitoring and memory budget validation for Phase 8.1.

This module separates four distinct mechanisms:

1. **Measurement**: ``capture_snapshot()`` and ``StageMonitor`` record current
   process RSS, recursive child-process RSS, system available RAM, and
   Windows lifetime ``peak_wset`` where available.
2. **Budget validation**: ``check_memory_budget()`` fails closed when
   process-tree RSS exceeds the configured ceiling, system available memory
   falls below threshold, or child-process accounting is incomplete.
3. **Cooperative cancellation**: callers can check ``monitor.budget_error``
   between loop iterations.
4. **External worker termination**: NOT provided here. Periodic Python
   sampling cannot catch every instantaneous native allocation and cannot
   interrupt native C/C++ fitting routines inside scikit-learn. Isolated
   worker processes with supervisor termination belong in a separate layer.

Note on shared memory: summing RSS across parent and child processes may
double-count shared pages (for example, loaded shared libraries or memory-
mapped files). Treating the sum as a conservative upper bound is intentional
for safety gating.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import psutil

DEFAULT_MAX_PROCESS_MEMORY_BYTES = 2_500_000_000
DEFAULT_MIN_AVAILABLE_MEMORY_BYTES = 250_000_000
DEFAULT_SAMPLE_INTERVAL_SECONDS = 0.05
SUPPORTED_FEATURE_SETS = frozenset({"A", "B"})
SUPPORTED_MODELS = frozenset(
    {
        "linear_regression",
        "ridge",
        "random_forest",
        "hist_gradient_boosting",
    }
)


class BudgetExceededError(RuntimeError):
    """Raised when a memory budget check fails or accounting is incomplete."""


@dataclass(frozen=True)
class MemorySnapshot:
    """Point-in-time process, process-tree, and system memory reading."""

    rss_bytes: int
    tree_rss_bytes: int
    available_bytes: int
    peak_wset_bytes: int | None
    child_count: int
    timestamp: float
    inaccessible_children: int = 0
    accounting_complete: bool = True


@dataclass(frozen=True)
class StageProfile:
    """Summary of one monitored profiling or training stage.

    ``sampled_peak_rss_bytes`` and ``sampled_peak_tree_rss_bytes`` reflect
    periodic snapshots taken during the stage only. ``process_peak_wset_bytes``
    is the OS lifetime high-water mark for the current process and may reflect
    earlier stages.
    """

    stage: str
    candidate: str
    feature_set: str
    training_rows: int
    matrix_shape: tuple[int, ...]
    matrix_dtype: str
    matrix_nbytes: int
    runtime_seconds: float
    rss_before_bytes: int
    rss_after_bytes: int
    tree_rss_before_bytes: int
    tree_rss_after_bytes: int
    sampled_peak_rss_bytes: int
    sampled_peak_tree_rss_bytes: int
    min_available_bytes: int
    process_peak_wset_bytes: int | None
    sample_count: int
    succeeded: bool
    error: str | None = None
    accounting_complete: bool = True
    monitor_error: str | None = None
    cleanup_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        data = asdict(self)
        data["matrix_shape"] = list(self.matrix_shape)
        return data


def capture_snapshot(
    pid: int | None = None,
    *,
    include_children: bool = True,
) -> MemorySnapshot:
    """Capture current process, optional child-tree, and system memory stats.

    Terminated children (``psutil.NoSuchProcess``) are skipped because they no
    longer occupy memory. Inaccessible children (``psutil.AccessDenied``) are
    **not** treated as zero: ``inaccessible_children`` is incremented and
    ``accounting_complete`` is set to ``False`` so budget checks fail closed.
    """
    process = psutil.Process(pid)
    info = process.memory_info()
    rss = int(info.rss)
    peak_raw = getattr(info, "peak_wset", None)
    peak_wset = None if peak_raw is None else int(peak_raw)

    tree_rss = rss
    child_count = 0
    inaccessible = 0
    if include_children:
        for child in process.children(recursive=True):
            try:
                child_rss = int(child.memory_info().rss)
            except psutil.NoSuchProcess:
                continue
            except psutil.AccessDenied:
                inaccessible += 1
                continue
            tree_rss += child_rss
            child_count += 1

    available = int(psutil.virtual_memory().available)
    return MemorySnapshot(
        rss_bytes=rss,
        tree_rss_bytes=tree_rss,
        available_bytes=available,
        peak_wset_bytes=peak_wset,
        child_count=child_count,
        timestamp=time.monotonic(),
        inaccessible_children=inaccessible,
        accounting_complete=(inaccessible == 0),
    )


def check_memory_budget(
    snapshot: MemorySnapshot,
    *,
    max_process_bytes: int = DEFAULT_MAX_PROCESS_MEMORY_BYTES,
    min_available_bytes: int = DEFAULT_MIN_AVAILABLE_MEMORY_BYTES,
    stage: str = "",
) -> None:
    """Validate a snapshot against current memory ceilings.

    Checks ``snapshot.tree_rss_bytes`` (not the lifetime ``peak_wset_bytes``)
    and ``snapshot.available_bytes``. Fails closed when child accounting is
    incomplete.
    """
    if _is_bool(max_process_bytes) or not isinstance(max_process_bytes, int):
        raise ValueError("max_process_bytes must be a positive integer")
    if max_process_bytes < 1:
        raise ValueError("max_process_bytes must be positive")
    if _is_bool(min_available_bytes) or not isinstance(min_available_bytes, int):
        raise ValueError("min_available_bytes must be a non-negative integer")
    if min_available_bytes < 0:
        raise ValueError("min_available_bytes must be non-negative")

    label = f" during stage '{stage}'" if stage else ""
    if not snapshot.accounting_complete:
        raise BudgetExceededError(
            f"Incomplete process-tree memory accounting{label}: "
            f"{snapshot.inaccessible_children} inaccessible child process(es)"
        )
    if snapshot.tree_rss_bytes > max_process_bytes:
        raise BudgetExceededError(
            f"Process-tree RSS {snapshot.tree_rss_bytes} bytes exceeded ceiling "
            f"{max_process_bytes} bytes{label}"
        )
    if snapshot.available_bytes < min_available_bytes:
        raise BudgetExceededError(
            f"System available memory {snapshot.available_bytes} bytes fell below "
            f"minimum {min_available_bytes} bytes{label}"
        )


def estimate_matrix_bytes(
    rows: int,
    cols: int,
    dtype: Any = np.float32,
) -> int:
    """Estimate dense matrix storage size in bytes for a numeric dtype."""
    if _is_bool(rows) or _is_bool(cols) or not isinstance(rows, int):
        raise ValueError("Matrix rows and cols must be positive integers")
    if not isinstance(cols, int) or rows < 1 or cols < 1:
        raise ValueError("Matrix rows and cols must be positive integers")
    try:
        resolved = np.dtype(dtype)
    except TypeError as exc:
        raise ValueError(f"Unsupported matrix dtype: {dtype!r}") from exc
    if not np.issubdtype(resolved, np.number):
        raise ValueError(f"Matrix dtype must be numeric: {resolved}")
    return int(rows) * int(cols) * int(resolved.itemsize)


def validate_profile_config(config: dict[str, Any]) -> None:
    """Validate bounded profiling settings without raising the 2.5 GB ceiling."""
    if not isinstance(config, dict):
        raise ValueError("Profiling config must be a dictionary")

    max_mem = config.get("max_process_memory_bytes")
    if (
        _is_bool(max_mem)
        or not isinstance(max_mem, int)
        or max_mem < 1
        or max_mem > DEFAULT_MAX_PROCESS_MEMORY_BYTES
    ):
        raise ValueError(
            "max_process_memory_bytes must be between 1 and the frozen ceiling "
            f"{DEFAULT_MAX_PROCESS_MEMORY_BYTES}"
        )

    min_avail = config.get("min_available_memory_bytes")
    if _is_bool(min_avail) or not isinstance(min_avail, int) or min_avail < 0:
        raise ValueError("min_available_memory_bytes must be a non-negative integer")

    interval = config.get("sample_interval_seconds")
    if (
        _is_bool(interval)
        or not isinstance(interval, (int, float))
        or not np.isfinite(interval)
        or interval <= 0
    ):
        raise ValueError("sample_interval_seconds must be a positive finite number")

    row_counts = config.get("row_counts")
    if (
        not isinstance(row_counts, (list, tuple))
        or not row_counts
        or any(
            _is_bool(value) or not isinstance(value, int) or value < 1
            for value in row_counts
        )
    ):
        raise ValueError("row_counts must be a non-empty sequence of positive integers")

    feature_sets = config.get("feature_sets")
    if (
        not isinstance(feature_sets, (list, tuple))
        or not feature_sets
        or any(name not in SUPPORTED_FEATURE_SETS for name in feature_sets)
    ):
        raise ValueError("feature_sets must contain only registered IDs ('A', 'B')")

    models = config.get("models")
    if (
        not isinstance(models, (list, tuple))
        or not models
        or any(name not in SUPPORTED_MODELS for name in models)
    ):
        raise ValueError("models must contain only supported Phase 8 model names")


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


class StageMonitor:
    """Context manager that samples process-tree memory during one stage.

    Periodic sampling runs on a daemon thread and uses a lock for thread-safe
    state updates. It cannot guarantee detecting every transient native
    allocation and cannot interrupt native C/C++ estimator calls.
    """

    def __init__(
        self,
        *,
        stage: str,
        candidate: str,
        feature_set: str,
        training_rows: int,
        matrix_shape: tuple[int, ...],
        matrix_dtype: str = "float32",
        matrix_nbytes: int | None = None,
        sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS,
        max_process_bytes: int = DEFAULT_MAX_PROCESS_MEMORY_BYTES,
        min_available_bytes: int = DEFAULT_MIN_AVAILABLE_MEMORY_BYTES,
        include_children: bool = True,
        enforce_budget: bool = True,
        cleanup: Callable[[], None] | None = None,
    ) -> None:
        if sample_interval_seconds <= 0 or not np.isfinite(sample_interval_seconds):
            raise ValueError("sample_interval_seconds must be positive and finite")
        if matrix_nbytes is None:
            if len(matrix_shape) != 2:
                raise ValueError("matrix_nbytes is required for non-2D matrix shapes")
            matrix_nbytes = estimate_matrix_bytes(
                int(matrix_shape[0]), int(matrix_shape[1]), matrix_dtype
            )
        self.stage = stage
        self.candidate = candidate
        self.feature_set = feature_set
        self.training_rows = int(training_rows)
        self.matrix_shape = tuple(int(dim) for dim in matrix_shape)
        self.matrix_dtype = str(np.dtype(matrix_dtype))
        self.matrix_nbytes = int(matrix_nbytes)
        self.sample_interval_seconds = float(sample_interval_seconds)
        self.max_process_bytes = int(max_process_bytes)
        self.min_available_bytes = int(min_available_bytes)
        self.include_children = bool(include_children)
        self.enforce_budget = bool(enforce_budget)
        self._cleanup = cleanup

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at: float = 0.0
        self._initial: MemorySnapshot | None = None
        self._peak_rss = 0
        self._peak_tree_rss = 0
        self._min_available = 0
        self._sample_count = 0
        self._accounting_complete = True
        self._monitor_error: BaseException | None = None
        self.budget_error: BudgetExceededError | None = None
        self.profile: StageProfile | None = None

    def _record_sample(self, snap: MemorySnapshot) -> None:
        with self._lock:
            self._sample_count += 1
            if snap.rss_bytes > self._peak_rss:
                self._peak_rss = snap.rss_bytes
            if snap.tree_rss_bytes > self._peak_tree_rss:
                self._peak_tree_rss = snap.tree_rss_bytes
            if snap.available_bytes < self._min_available:
                self._min_available = snap.available_bytes
            if not snap.accounting_complete:
                self._accounting_complete = False
        if self.enforce_budget:
            try:
                check_memory_budget(
                    snap,
                    max_process_bytes=self.max_process_bytes,
                    min_available_bytes=self.min_available_bytes,
                    stage=self.stage,
                )
            except BudgetExceededError as exc:
                with self._lock:
                    if self.budget_error is None:
                        self.budget_error = exc

    def _sampler_loop(self) -> None:
        while not self._stop_event.wait(self.sample_interval_seconds):
            try:
                snap = capture_snapshot(include_children=self.include_children)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    if self._monitor_error is None:
                        self._monitor_error = exc
                return
            self._record_sample(snap)

    def __enter__(self) -> StageMonitor:
        self._stop_event = threading.Event()
        self._thread = None
        self._monitor_error = None
        self.budget_error = None
        self.profile = None

        initial = capture_snapshot(include_children=self.include_children)
        if self.enforce_budget:
            check_memory_budget(
                initial,
                max_process_bytes=self.max_process_bytes,
                min_available_bytes=self.min_available_bytes,
                stage=self.stage,
            )

        self._initial = initial
        self._started_at = time.monotonic()
        self._peak_rss = initial.rss_bytes
        self._peak_tree_rss = initial.tree_rss_bytes
        self._min_available = initial.available_bytes
        self._sample_count = 1
        self._accounting_complete = initial.accounting_complete

        thread = threading.Thread(
            target=self._sampler_loop,
            name=f"freshmind-monitor-{self.stage}",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(1.0, self.sample_interval_seconds * 10))
            if not thread.is_alive():
                self._thread = None

        cleanup_exc: BaseException | None = None
        if self._cleanup is not None:
            try:
                self._cleanup()
            except Exception as err:  # noqa: BLE001
                cleanup_exc = err

        final_exc: BaseException | None = None
        final_snap: MemorySnapshot | None = None
        try:
            final_snap = capture_snapshot(include_children=self.include_children)
        except Exception as err:  # noqa: BLE001
            final_exc = err

        elapsed = max(0.0, time.monotonic() - self._started_at)
        if final_snap is not None:
            self._record_sample(final_snap)
        else:
            with self._lock:
                if self._monitor_error is None:
                    self._monitor_error = final_exc

        with self._lock:
            monitor_err = self._monitor_error
            budget_err = self.budget_error
            peak_rss = self._peak_rss
            peak_tree_rss = self._peak_tree_rss
            min_available = self._min_available
            sample_count = self._sample_count
            accounting_complete = self._accounting_complete

        initial = self._initial
        assert initial is not None
        end_snap = final_snap if final_snap is not None else initial

        primary_err = exc or monitor_err or budget_err or cleanup_exc
        error_text = (
            None
            if primary_err is None
            else f"{type(primary_err).__name__}: {primary_err}"
        )
        self.profile = StageProfile(
            stage=self.stage,
            candidate=self.candidate,
            feature_set=self.feature_set,
            training_rows=self.training_rows,
            matrix_shape=self.matrix_shape,
            matrix_dtype=self.matrix_dtype,
            matrix_nbytes=self.matrix_nbytes,
            runtime_seconds=elapsed,
            rss_before_bytes=initial.rss_bytes,
            rss_after_bytes=end_snap.rss_bytes,
            tree_rss_before_bytes=initial.tree_rss_bytes,
            tree_rss_after_bytes=end_snap.tree_rss_bytes,
            sampled_peak_rss_bytes=peak_rss,
            sampled_peak_tree_rss_bytes=peak_tree_rss,
            min_available_bytes=min_available,
            process_peak_wset_bytes=end_snap.peak_wset_bytes,
            sample_count=sample_count,
            succeeded=(primary_err is None),
            error=error_text,
            accounting_complete=accounting_complete,
            monitor_error=(
                None
                if monitor_err is None
                else f"{type(monitor_err).__name__}: {monitor_err}"
            ),
            cleanup_error=(
                None
                if cleanup_exc is None
                else f"{type(cleanup_exc).__name__}: {cleanup_exc}"
            ),
        )

        # Preserve original exception if body raised; otherwise surface failures.
        if exc is not None:
            return False
        if monitor_err is not None:
            raise monitor_err
        if budget_err is not None:
            raise budget_err
        if cleanup_exc is not None:
            raise cleanup_exc
        return False
