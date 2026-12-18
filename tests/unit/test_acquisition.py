from hashlib import sha256
from pathlib import Path

import pytest


def test_acquire_verifies_reuses_and_preserves(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from freshmind.data.acquisition import acquire

    source = tmp_path / "fixture"
    pq.write_table(pa.table({"key": [1]}), source)
    payload = source.read_bytes()
    digest = sha256(payload).hexdigest()
    target = tmp_path / "raw.parquet"
    calls = []

    def fetch(url: str, path: Path) -> None:
        calls.append(url)
        path.write_bytes(payload)

    assert (
        acquire("https://example.org/train", target, digest, fetch=fetch)
        == "downloaded"
    )
    assert acquire("https://example.org/train", target, digest, fetch=fetch) == "reused"
    assert len(calls) == 1
    assert target.read_bytes() == payload
    with pytest.raises(ValueError, match="existing"):
        acquire("https://example.org/train", target, "0" * 64, fetch=fetch)
    assert target.read_bytes() == payload


@pytest.mark.parametrize("failure", ["interrupt", "checksum", "footer"])
def test_incomplete_never_published(tmp_path, failure):
    from freshmind.data.acquisition import acquire

    def broken(url, path):
        path.write_bytes(b"partial")
        if failure == "interrupt":
            raise OSError("disconnected")

    expected = sha256(b"partial" if failure == "footer" else b"complete").hexdigest()
    with pytest.raises((ValueError, OSError)):
        acquire(
            "https://example.org/train",
            tmp_path / "train.parquet",
            expected,
            fetch=broken,
            attempts=1,
        )
    assert list(tmp_path.iterdir()) == []


def test_partial_transfer_resumes_only_at_expected_offset(monkeypatch, tmp_path):
    from io import BytesIO

    from freshmind.data import acquisition

    class Response(BytesIO):
        url = "https://example.org/train"
        status = 206
        headers = {"Content-Range": "bytes 3-5/6"}

    path = tmp_path / "stage.part"
    path.write_bytes(b"abc")

    def open_response(request, timeout):
        assert (
            request.get_header("Range") == f"bytes={path.stat().st_size}-"
            and timeout > 0
        )
        return Response(b"def")

    monkeypatch.setattr(acquisition, "urlopen", open_response)
    acquisition.transfer(Response.url, path)
    assert path.read_bytes() == b"abcdef"
    with pytest.raises(ValueError, match="content range"):
        acquisition.transfer(Response.url, path)
    with pytest.raises(ValueError, match="HTTPS"):
        acquisition.transfer("http://example.org/train", path)
