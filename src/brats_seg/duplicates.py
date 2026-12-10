"""Find cases that are the same patient under different IDs (duplicated scans).

MSD Task01_BrainTumour merges BraTS 2016 and 2017, which share patients: 114 pairs of its
484 cases are the same scan (intensities rescaled, masks sometimes re-annotated), so a split
by case ID leaks patients from test and validation into training. This finds them::

    uv run --no-sync python -m brats_seg.duplicates --source msd --root data/raw \\
        --out splits/msd_task01_duplicates.json
    uv run --no-sync python -m brats_seg.split --duplicates splits/msd_task01_duplicates.json \\
        --out splits/msd_task01_patients.json

Method: each case is shrunk 8x per spatial axis, every channel is z-scored over the brain
(voxels > 0 in the first channel), and the Pearson correlation of these fingerprints is taken
for every pair. A linear intensity change, as between the two copies of a scan, leaves the
correlation at 1. Pairs above ``threshold`` are joined into groups. On MSD Task01 duplicated
pairs score r = 1.000 and the closest distinct pair 0.968, so 0.99 separates them cleanly.
The output holds case IDs and correlations only, no image data.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from brats_seg.sources import get_source

DEFAULT_THRESHOLD = 0.99
ZOOM = 0.125


def load_image(image: str | Sequence[str]) -> np.ndarray:
    """(H, W, D, C) float32 from one 4D NIfTI or a list of 3D NIfTIs (one per channel)."""
    if isinstance(image, str | Path):
        img = np.asarray(nib.load(image).dataobj, dtype=np.float32)
        return img if img.ndim == 4 else img[..., None]
    return np.stack([np.asarray(nib.load(p).dataobj, dtype=np.float32) for p in image], axis=-1)


def fingerprint(image: np.ndarray, zoom: float = ZOOM) -> np.ndarray:
    """Standardized vector of the shrunken, per-channel z-scored brain of a (H, W, D, C) image."""
    small = ndimage.zoom(image, (zoom, zoom, zoom, 1), order=1)
    brain = small[..., 0] > 0
    channels = []
    for c in range(small.shape[-1]):
        z = np.zeros(small.shape[:3], dtype=np.float32)
        if brain.any():
            x = small[..., c][brain]
            z[brain] = (x - x.mean()) / (x.std() + 1e-6)
        channels.append(z.ravel())
    v = np.concatenate(channels)
    return (v - v.mean()) / (v.std() + 1e-12)


def find_duplicates(
    ids: Sequence[str], fingerprints: np.ndarray, threshold: float = DEFAULT_THRESHOLD
) -> dict:
    """Groups of cases whose fingerprints correlate above ``threshold`` (transitively joined)."""
    x = np.asarray(fingerprints, dtype=np.float64)
    r = x @ x.T / x.shape[1]
    iu = np.triu_indices(len(ids), 1)
    vals = r[iu]
    parent = list(range(len(ids)))

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = []
    for k in np.flatnonzero(vals > threshold):
        i, j = int(iu[0][k]), int(iu[1][k])
        parent[root(i)] = root(j)
        pairs.append({"a": ids[i], "b": ids[j], "r": round(float(vals[k]), 4)})
    groups: dict[int, list[str]] = {}
    for i, case_id in enumerate(ids):
        groups.setdefault(root(i), []).append(case_id)
    below = vals[vals <= threshold]
    return {
        "threshold": threshold,
        "groups": sorted(sorted(g) for g in groups.values() if len(g) > 1),
        "pairs": sorted(pairs, key=lambda p: (p["a"], p["b"])),
        "max_r_below_threshold": round(float(below.max()), 4) if below.size else None,
    }


def group_patient_id(groups: Sequence[Sequence[str]]) -> Callable[[str], str]:
    """Map every case of a duplicate group to one ID (its first), others to themselves."""
    canonical = {case: sorted(g)[0] for g in groups for case in g}
    return lambda case_id: canonical.get(case_id, case_id)


def load_groups(path: Path) -> list[list[str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["groups"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Find duplicated patients among the cases.")
    parser.add_argument("--source", default="msd")
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("splits/msd_task01_duplicates.json"))
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args(argv)

    source = get_source(args.source)
    datalist = source.build_datalist(args.root)
    ids = [str(item["id"]) for item in datalist]
    prints = []
    for n, item in enumerate(datalist, 1):
        prints.append(fingerprint(load_image(item["image"])))
        if n % 50 == 0 or n == len(datalist):
            print(f"fingerprinted {n}/{len(datalist)}", flush=True)
    result = {"source": source.name, "method": "8x shrink, per-channel brain z-score, Pearson r",
              **find_duplicates(ids, np.stack(prints), args.threshold)}  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    n_cases = sum(len(g) for g in result["groups"])
    print(
        f"Wrote {args.out}: {len(result['groups'])} groups ({n_cases} cases) above r = "
        f"{args.threshold}; closest other pair r = {result['max_r_below_threshold']}"
    )


if __name__ == "__main__":
    main()
