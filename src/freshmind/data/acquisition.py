"""Acquire immutable public Parquet files and publish only verified bytes."""

import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

LOG = logging.getLogger(__name__)


def settings(config: Path) -> dict:
    with config.open("rb") as stream:
        return tomllib.load(stream)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def temporary_target(target: Path) -> Iterator[Path]:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=target.parent, suffix=".part", delete=False
    ) as f:
        path = Path(f.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def write_json(target: Path, data: dict) -> None:
    with temporary_target(target) as tmp:
        tmp.write_text(
            json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, target)


def transfer(url: str, path: Path) -> None:
    """Resume this invocation's partial transfer if the server honors Range."""
    if not url.startswith("https://"):
        raise ValueError("HTTPS required")
    offset = path.stat().st_size
    request = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    try:
        with urlopen(request, timeout=60) as response:
            if not response.url.startswith("https://"):
                raise ValueError("HTTPS required on redirect")
            partial = response.status == 206
            if partial and not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise ValueError("Unexpected content range")
            with path.open("ab" if partial else "wb") as out:
                shutil.copyfileobj(response, out, 1024 * 1024)
    except HTTPError as exc:
        if exc.code == 416:
            path.write_bytes(b"")
        raise OSError(f"HTTP {exc.code} while downloading pinned source") from None


def verify_footer(path: Path) -> None:
    import pyarrow.parquet as pq

    pq.read_schema(path)


def acquire(
    url: str,
    target: Path,
    digest: str,
    *,
    fetch: Callable = transfer,
    attempts: int = 3,
) -> str:
    """Verify existing files or atomically link a verified download without clobbering."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    if target.exists():
        if sha256(target) != digest:
            raise ValueError(
                f"Checksum mismatch on existing {target.name}. Preserve and inspect it."
            )
        verify_footer(target)
        return "reused"
    with temporary_target(target) as tmp:
        for attempt in range(1, attempts + 1):
            try:
                fetch(url, tmp)
                if sha256(tmp) != digest:
                    tmp.write_bytes(b"")
                    raise ValueError(f"SHA-256 mismatch for {target.name}")
                verify_footer(tmp)
                try:
                    os.link(tmp, target)
                except FileExistsError:
                    if sha256(target) != digest:
                        raise ValueError(
                            f"Concurrent existing file differs: {target.name}"
                        ) from None
                    return "reused"
                return "downloaded"
            except (OSError, HTTPException, ValueError) as exc:
                LOG.warning(
                    "event=download_failure file=%s attempt=%d reason=%s",
                    target.name,
                    attempt,
                    type(exc).__name__,
                )
                if attempt == attempts:
                    raise
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError("Download did not complete")


def download(config: dict) -> None:
    """Persist revision, hashes and first verified acquisition times locally."""
    root = Path(config["raw_root"]) / config["revision"]
    for name, spec in config["files"].items():
        target = root / Path(spec["path"]).name
        receipt = root / f"{name}.json"
        url = f"https://huggingface.co/datasets/{config['repository']}/resolve/{config['revision']}/{spec['path']}"
        start = time.perf_counter()
        result = acquire(url, target, spec["sha256"])
        stamp = datetime.now(UTC).isoformat()
        prior = (
            json.loads(receipt.read_text(encoding="utf-8")) if receipt.exists() else {}
        )
        if target.stat().st_size != spec["size"]:
            raise ValueError(f"Size mismatch for {target.name}")
        write_json(
            receipt,
            {
                "revision": config["revision"],
                "path": spec["path"],
                "downloaded_at": stamp
                if result == "downloaded"
                else prior.get("downloaded_at"),
                "verified_at": stamp,
                "result": result,
                "seconds": round(time.perf_counter() - start, 3),
                "bytes": target.stat().st_size,
                "expected_sha256": spec["sha256"],
                "actual_sha256": sha256(target),
            },
        )
        LOG.info(
            "event=acquisition file=%s status=%s bytes=%d", name, result, spec["size"]
        )
