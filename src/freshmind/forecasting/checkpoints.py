"""Content-addressed prediction and daily scoring checkpoints."""

import hashlib
import json
import tempfile
import time

import numpy as np

from freshmind.data.acquisition import sha256


def array_digest(array):
    value = np.asarray(array)
    digest = hashlib.sha256(str((value.shape, value.dtype)).encode())
    for start in range(0, len(value), 8192):
        digest.update(np.ascontiguousarray(value[start : start + 8192]).tobytes())
    return digest.hexdigest()


def checkpoint_arrays(root, identity, inputs, compute):
    """Reuse a verified numeric unit or atomically publish a completed one."""
    root.mkdir(parents=True, exist_ok=True)
    request = dict(
        identity=identity, inputs={k: array_digest(v) for k, v in inputs.items()}
    )
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    final = root / key
    if final.exists():
        manifest = json.loads((final / "manifest.json").read_text())
        path = final / "arrays.npz"
        if manifest["request"] != request or manifest["sha256"] != sha256(path):
            raise ValueError("Invalid prediction or scoring checkpoint")
        with np.load(path, allow_pickle=False) as data:
            result = {name: data[name] for name in data.files}
        if manifest["schema"] != {
            name: [list(v.shape), str(v.dtype)] for name, v in result.items()
        }:
            raise ValueError("Incompatible checkpoint schema")
        return result
    result = compute()
    with tempfile.TemporaryDirectory(dir=root) as temp:
        from pathlib import Path

        stage = Path(temp) / "completed"
        stage.mkdir()
        path = stage / "arrays.npz"
        np.savez(path, **result)
        manifest = dict(
            request=request,
            sha256=sha256(path),
            schema={name: [list(v.shape), str(v.dtype)] for name, v in result.items()},
        )
        (stage / "manifest.json").write_text(json.dumps(manifest))
        for attempt in range(10):
            try:
                stage.rename(final)
                break
            except PermissionError:
                if attempt == 9 or final.exists():
                    raise
                time.sleep(0.1 * (attempt + 1))
    return result
