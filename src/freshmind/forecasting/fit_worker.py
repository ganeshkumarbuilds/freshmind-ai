"""Sequential supervised fitting using immutable disk-backed inputs."""

import hashlib
import json
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from freshmind.data.acquisition import sha256
from freshmind.forecasting.memory_diagnostics import run_supervised_subprocess
from freshmind.forecasting.memory_efficient_preprocessing import (
    estimate_bounded_pipeline_memory,
)
from freshmind.forecasting.ml_models import make_estimator
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget


def projected_fit_bytes(model, rows, cols, resident, *, itemsize=4):
    """Reserve worker startup, resident mappings and model-specific workspace."""
    matrix_bytes = rows * cols * itemsize
    label_bytes = rows * itemsize
    if model in ("linear_regression", "ridge"):
        estimate = estimate_bounded_pipeline_memory(
            rows,
            cols,
            dtype=np.float32 if itemsize == 4 else np.float64,
            input_is_memmap=True,
        )
        # The parent copy can become resident while writing the worker's input.
        workspace = estimate["total_additional_bytes"] + matrix_bytes + 3 * label_bytes
    else:
        # Native tree-building allocations have not been bounded analytically.
        workspace = 6 * (matrix_bytes + label_bytes)
    return resident + 500_000_000 + workspace


def isolated_fit(
    model,
    params,
    x,
    y,
    directory,
    *,
    limit=2_500_000_000,
    checkpoint=None,
    identity=None,
    resume_only=False,
):
    """Fit in a fresh process; transfer only verified file references."""
    snapshot = capture_snapshot()
    check_memory_budget(
        snapshot, max_process_bytes=limit, min_available_bytes=2_500_000_000
    )
    # Reserve parent residency, measured worker overhead and additional native headroom.
    projected = projected_fit_bytes(
        model, len(x), x.shape[1], snapshot.tree_rss_bytes, itemsize=x.dtype.itemsize
    )
    if projected > limit * 0.9 and not resume_only:
        raise RuntimeError(
            f"Conservative fit projection exceeds soft limit: {projected}"
        )
    if shutil.disk_usage(directory).free < 3_000_000_000 + x.nbytes + y.nbytes:
        raise RuntimeError("Insufficient worker scratch disk headroom")
    with tempfile.TemporaryDirectory(dir=directory, prefix=".worker-") as temp:
        folder = Path(temp)
        inputs = {}
        for name, array in (("x", x), ("y", y)):
            path = folder / f"{name}.npy"
            target = np.lib.format.open_memmap(
                path, mode="w+", dtype=array.dtype, shape=array.shape
            )
            try:
                for start in range(0, len(array), 8192):
                    target[start : start + 8192] = array[start : start + 8192]
                target.flush()
            finally:
                target._mmap.close()
            inputs[name] = sha256(path)
        request = dict(
            model=model,
            parameters=params,
            inputs=inputs,
            identity=identity,
            python=platform.python_version(),
            numpy=np.__version__,
            sklearn=__import__("sklearn").__version__,
        )
        destination = None
        if checkpoint is not None:
            checkpoint.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha256(
                json.dumps(request, sort_keys=True).encode()
            ).hexdigest()
            destination = checkpoint / key
            if destination.exists():
                receipt = json.loads((destination / "receipt.json").read_text())
                if receipt["request"] != request or receipt["sha256"] != sha256(
                    destination / "model.joblib"
                ):
                    raise ValueError("Corrupt or incompatible fit checkpoint")
                estimator = joblib.load(destination / "model.joblib")
                return estimator
        if resume_only:
            raise ValueError("Compatible checkpoint input fingerprint did not match")
        (folder / "request.json").write_text(json.dumps(request), encoding="utf8")
        result = run_supervised_subprocess(
            [
                sys.executable,
                "-B",
                "-m",
                "freshmind.forecasting.fit_worker",
                str(folder),
            ],
            timeout_seconds=3600,
            max_process_bytes=int(limit * 0.9),
            parent_tree=True,
        )
        if (
            result["returncode"] != 0
            or result["killed_reason"]
            or not result["accounting_complete"]
        ):
            raise RuntimeError(f"Fit worker failed: {result}")
        receipt = json.loads((folder / "receipt.json").read_text())
        if receipt["request"] != request or receipt["sha256"] != sha256(
            folder / "model.joblib"
        ):
            raise ValueError("Fit worker artifact verification failed")
        estimator = joblib.load(folder / "model.joblib")
        estimator.worker_resources_ = dict(
            projected_bytes=projected,
            sampled_process_tree_peak=result["peak_tree_rss_bytes_sampled"],
            parent_rss=snapshot.tree_rss_bytes,
            duration_seconds=result["duration_seconds"],
        )
        if destination is not None:
            with tempfile.TemporaryDirectory(dir=checkpoint) as staging:
                staged = Path(staging) / "completed"
                staged.mkdir()
                joblib.dump(estimator, staged / "model.joblib", compress=3)
                (staged / "receipt.json").write_text(
                    json.dumps(
                        dict(request=request, sha256=sha256(staged / "model.joblib"))
                    )
                )
                staged.rename(destination)
        return estimator


def main(folder):
    request = json.loads((folder / "request.json").read_text())
    arrays = {}
    for name, digest in request["inputs"].items():
        path = folder / f"{name}.npy"
        if sha256(path) != digest:
            raise ValueError("Worker input checksum mismatch")
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    with threadpool_limits(limits=1):
        estimator = make_estimator(request["model"], request["parameters"])
        estimator.fit(arrays["x"], arrays["y"])
        joblib.dump(estimator, folder / "model.joblib", compress=3)
    (folder / "receipt.json").write_text(
        json.dumps(dict(request=request, sha256=sha256(folder / "model.joblib")))
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
