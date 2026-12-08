"""Save PNG previews of a few cases with the tumor regions overlaid.

Each preview shows the preprocessed volume (what the model sees): the axial slice with the
largest tumor area in FLAIR and T1c, plus axial, coronal and sagittal overlays on FLAIR.

Usage::

    uv run --extra cu134 python -m brats_seg.preview --source msd --root data/raw \\
        --split splits/msd_task01.json --n 4 --out outputs/previews
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from brats_seg.labels import REGIONS
from brats_seg.sources import CHANNELS, get_source
from brats_seg.split import load_split
from brats_seg.transforms import get_eval_transforms

# Overlay classes, innermost wins: 1 = edema / rest of WT, 2 = TC without ET, 3 = ET.
OVERLAY_COLORS = ["#2ca02c", "#ffd92f", "#d62728"]
OVERLAY_NAMES = ["WT (edema)", "TC (core, non-enhancing)", "ET (enhancing)"]


def regions_to_overlay(regions: np.ndarray) -> np.ndarray:
    """(3, *spatial) binary WT/TC/ET -> (*spatial) ints 0..3 for drawing nested regions."""
    overlay = np.zeros(regions.shape[1:], dtype=np.uint8)
    for value, channel in enumerate(regions > 0.5, start=1):
        overlay[channel] = value
    return overlay


def _show(ax, image: np.ndarray, overlay: np.ndarray | None, title: str) -> None:
    # Volumes are RAS (x, y, z); transpose and flip so anterior/superior point up.
    # Background is exactly 0 after normalization (only brain voxels are rescaled): draw it black.
    shown = np.ma.masked_equal(np.flipud(image.T), 0)
    gray = matplotlib.colormaps["gray"].with_extremes(bad="black")
    lo, hi = np.percentile(shown.compressed(), (0.5, 99.5)) if shown.count() else (0, 1)
    ax.imshow(shown, cmap=gray, vmin=lo, vmax=hi)
    if overlay is not None:
        masked = np.ma.masked_equal(np.flipud(overlay.T), 0)
        cmap = ListedColormap(OVERLAY_COLORS)
        ax.imshow(masked, cmap=cmap, vmin=1, vmax=3, alpha=0.5, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def save_preview(image: np.ndarray, regions: np.ndarray, path: Path, case_id: str = "") -> Path:
    """Write one preview PNG. ``image`` is (4, x, y, z) in ``CHANNELS`` order."""
    image = np.asarray(image, dtype=np.float32)
    regions = np.asarray(regions)
    overlay = regions_to_overlay(regions)
    wt = regions[0] > 0.5

    def best(axis: int) -> int:
        other = tuple(a for a in range(3) if a != axis)
        area = wt.sum(axis=other)
        return int(area.argmax()) if area.any() else image.shape[axis + 1] // 2

    x, y, z = best(0), best(1), best(2)
    flair, t1c = image[CHANNELS.index("FLAIR")], image[CHANNELS.index("T1c")]

    # Figure() without pyplot: no GUI backend, safe in scripts, tests and CI.
    fig = Figure(figsize=(17, 4))
    axes = fig.subplots(1, 5)
    _show(axes[0], flair[:, :, z], None, f"FLAIR, axial z={z}")
    _show(axes[1], t1c[:, :, z], None, f"T1c, axial z={z}")
    _show(axes[2], flair[:, :, z], overlay[:, :, z], "Overlay, axial")
    _show(axes[3], flair[:, y, :], overlay[:, y, :], f"Overlay, coronal y={y}")
    _show(axes[4], flair[x, :, :], overlay[x, :, :], f"Overlay, sagittal x={x}")

    counts = ", ".join(f"{n} {int((r > 0.5).sum())}" for n, r in zip(REGIONS, regions, strict=True))
    fig.suptitle(f"{case_id}   voxels: {counts}   (not for clinical use)", fontsize=10)
    handles = [Patch(color=c, label=n) for c, n in zip(OVERLAY_COLORS, OVERLAY_NAMES, strict=True)]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Save PNG previews with the mask overlaid.")
    parser.add_argument("--source", default="msd")
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--split", type=Path, default=Path("splits/msd_task01.json"))
    parser.add_argument("--subset", default="train", choices=("train", "val", "test"))
    parser.add_argument("--n", type=int, default=4, help="number of cases")
    parser.add_argument("--out", type=Path, default=Path("outputs/previews"))
    args = parser.parse_args(argv)

    source = get_source(args.source)
    by_id = {str(item["id"]): item for item in source.build_datalist(args.root)}
    if args.split.is_file():
        ids = list(load_split(args.split)[args.subset])[: args.n]  # type: ignore[call-overload]
    else:
        ids = sorted(by_id)[: args.n]

    transform = get_eval_transforms(source.convention)
    for case_id in ids:
        data = transform(by_id[case_id])
        out = save_preview(
            data["image"].numpy(), data["label"].numpy(), args.out / f"{case_id}.png", case_id
        )
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
