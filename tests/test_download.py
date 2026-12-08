"""The range downloader reassembles the file correctly. No network: requests is faked."""

from pathlib import Path

import pytest

from brats_seg import download

PAYLOAD = bytes(range(256)) * 41 + b"tail"  # 10500 bytes, not a multiple of the part count


class _Response:
    def __init__(self, body: bytes = b"", headers: dict | None = None) -> None:
        self.body, self.headers = body, headers or {}

    def raise_for_status(self) -> None:
        pass

    def iter_content(self, size: int):
        for i in range(0, len(self.body), 1000):
            yield self.body[i : i + 1000]

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        pass


@pytest.fixture
def fake_http(monkeypatch: pytest.MonkeyPatch):
    def head(url, **kwargs):
        return _Response(headers={"Content-Length": str(len(PAYLOAD)), "Accept-Ranges": "bytes"})

    def get(url, headers=None, **kwargs):
        if headers and "Range" in headers:
            start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
            return _Response(PAYLOAD[start : end + 1])
        return _Response(PAYLOAD)

    monkeypatch.setattr(download.requests, "head", head)
    monkeypatch.setattr(download.requests, "get", get)


@pytest.mark.parametrize("parts", [1, 3, 8])
def test_fetch_ranges(fake_http, tmp_path: Path, parts: int) -> None:
    dest = tmp_path / "archive.tar"
    download.fetch_ranges("https://example.invalid/archive.tar", dest, parts=parts)
    assert dest.read_bytes() == PAYLOAD
    assert not dest.with_suffix(".tar.part").exists()


def test_existing_task_dir_skips_download(tmp_path: Path) -> None:
    task_dir = tmp_path / download.MSD_TASK
    task_dir.mkdir()
    (task_dir / "dataset.json").write_text("{}")
    assert download.download_msd(tmp_path) == task_dir
