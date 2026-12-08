"""Download the Medical Segmentation Decathlon Task01_BrainTumour set into ``data/raw/``.

Usage::

    uv run --extra cu134 python -m brats_seg.download [--root data/raw] [--parts 8]

The archive (about 7 GB) comes from MONAI's mirror of the Decathlon data. It is fetched in
parallel byte ranges (a single stream is slow), checked against MONAI's MD5 hash and then
extracted. The data is licensed CC BY-SA 4.0 (see ``dataset.json`` in the extracted folder).
"""

from __future__ import annotations

import argparse
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from tqdm import tqdm

MSD_TASK = "Task01_BrainTumour"
CHUNK = 1 << 20


def fetch_ranges(url: str, dest: Path, parts: int = 8, timeout: float = 60.0) -> None:
    """Download ``url`` to ``dest`` with ``parts`` parallel HTTP range requests."""
    head = requests.head(url, timeout=timeout, allow_redirects=True)
    head.raise_for_status()
    size = int(head.headers["Content-Length"])
    if head.headers.get("Accept-Ranges") != "bytes":
        parts = 1

    partial = dest.with_suffix(dest.suffix + ".part")
    with partial.open("wb") as f:
        f.truncate(size)

    bounds = [(i * size // parts, (i + 1) * size // parts - 1) for i in range(parts)]
    lock = threading.Lock()
    with tqdm(total=size, unit="B", unit_scale=True, desc=dest.name) as bar:

        def fetch(start: int, end: int) -> None:
            headers = {"Range": f"bytes={start}-{end}"} if parts > 1 else {}
            with (
                requests.get(url, headers=headers, stream=True, timeout=timeout) as r,
                partial.open("r+b") as f,
            ):
                r.raise_for_status()
                f.seek(start)
                for chunk in r.iter_content(CHUNK):
                    f.write(chunk)
                    with lock:
                        bar.update(len(chunk))

        with ThreadPoolExecutor(parts) as pool:
            for future in [pool.submit(fetch, s, e) for s, e in bounds]:
                future.result()
    partial.replace(dest)


def download_msd(root: Path, task: str = MSD_TASK, parts: int = 8) -> Path:
    """Download (if needed), verify and extract an MSD task; return the task folder."""
    from monai.apps import DecathlonDataset
    from monai.apps.utils import check_hash, extractall

    root.mkdir(parents=True, exist_ok=True)
    task_dir = root / task
    if (task_dir / "dataset.json").is_file():
        print(f"{task_dir} already exists, skipping download.")
        return task_dir

    archive = root / f"{task}.tar"
    md5 = DecathlonDataset.md5[task]
    if not (archive.is_file() and check_hash(archive, md5, "md5")):
        fetch_ranges(DecathlonDataset.resource[task], archive, parts=parts)
        if not check_hash(archive, md5, "md5"):
            raise RuntimeError(f"MD5 mismatch for {archive}; delete it and try again.")
    print(f"Extracting {archive} ...")
    extractall(archive, root, hash_val=md5, hash_type="md5")
    return task_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw"), help="download folder")
    parser.add_argument("--parts", type=int, default=8, help="parallel range requests")
    args = parser.parse_args(argv)
    task_dir = download_msd(args.root, parts=args.parts)
    print(f"Data ready in {task_dir}")


if __name__ == "__main__":
    main()
