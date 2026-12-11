"""Precompute the data for the static project website in ``site/`` (no inference in the browser).

Usage::

    uv run --no-sync python -m brats_seg.site \\
        --checkpoint checkpoints/segresnet_baseline_v2/best.pt

For each held-out **test** case (other subsets are refused) the model is run once, exactly as in
the evaluation, and every axial slice of the preprocessed volume (1 mm, cropped to the brain) is
written into sprite sheets under ``site/cases/<id>/``:

- ``flair.webp``, ``t1.webp``, ``t1c.webp``, ``t2.webp``: grayscale slices, windowed as in the demo
- ``pred.png``: predicted regions (0 none, 1 WT, 2 TC, 3 ET; palette PNG, 0 transparent)
- ``gt.png``: the reference regions as outlines, same classes

``site/cases/cases.json`` holds the sprite layout, Dice, HD95 and volumes per case, and
``site/img/`` a preview slice for the landing page. Slices are oriented as in the demo: anterior
up, the patient's left on the image's left. The images are derived from MSD Task01 (CC BY-SA 4.0).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from brats_seg import report
from brats_seg.datasets import build_datasets
from brats_seg.evaluate import case_metrics, load_checkpoint, predict
from brats_seg.labels import REGIONS
from brats_seg.overlay import (
    OVERLAY_COLORS,
    best_slice,
    regions_to_overlay,
    render_slice,
    to_display,
)
from brats_seg.sources import CHANNELS

DEFAULT_OUT = Path("site")
# Held-out test cases of the patient-level split, picked by mean Dice of the final model.
DEFAULT_CASES = {
    "BRATS_463": "Best test case by mean Dice: a large, well-enhancing tumor",
    "BRATS_131": "Median test case by mean Dice",
    "BRATS_459": "Worst test case by mean Dice: a small tumor",
    "BRATS_027": "No enhancing tumor in the reference; the model predicts a little",
}
PREVIEW_CASE = "BRATS_131"
# Saved per-case test scores of the final model; the site figure is redrawn from them in the
# site's dark theme, without running the model on the test set again.
PER_CASE = Path("outputs/eval/segresnet_baseline_v2/test/per_case.csv")
FIGURE_NAME = "test_dice_vs_volume.png"
MAX_SPRITE_PX = 4096  # stay well inside every browser's canvas and image limits
ATTRIBUTION = """\
The images in this folder are derived from the Medical Segmentation Decathlon Task01_BrainTumour
data (http://medicaldecathlon.com/), which comes from BraTS 2016/2017 and is licensed CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/). Changes: resampled to 1 mm, cropped to the
brain, intensity-windowed, cut into axial slices and tiled; pred.png holds a model's segmentation
and gt.png the outline of the reference segmentation. Shared under CC BY-SA 4.0.
Not for clinical use. Not medical advice.
"""


def axial_tiles(volume: np.ndarray) -> np.ndarray:
    """(x, y, z) RAS volume -> (z, y, x) axial slices oriented like ``render_slice``."""
    return np.ascontiguousarray(np.transpose(np.asarray(volume), (2, 1, 0))[:, ::-1, :])


def grid_columns(n: int, height: int, width: int) -> int:
    """Columns for a roughly square sprite sheet of ``n`` tiles of ``height`` x ``width``."""
    cols = max(1, math.ceil(math.sqrt(n * height / width)))
    if cols * width > MAX_SPRITE_PX or math.ceil(n / cols) * height > MAX_SPRITE_PX:
        raise ValueError(f"{n} tiles of {height}x{width} do not fit in {MAX_SPRITE_PX} px")
    return cols


def sprite(tiles: np.ndarray, cols: int) -> np.ndarray:
    """(n, h, w) tiles -> one (rows * h, cols * w) sheet, row by row, padded with zeros."""
    n, h, w = tiles.shape
    rows = math.ceil(n / cols)
    sheet = np.zeros((rows * h, cols * w), dtype=tiles.dtype)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = tile
    return sheet


def outlines(classes: np.ndarray) -> np.ndarray:
    """(n, h, w) nested classes 0..3 -> the border pixels of each region, per 2D slice."""
    out = np.zeros_like(classes)
    cross = np.zeros((3, 3, 3), dtype=bool)
    cross[1] = ndimage.generate_binary_structure(2, 1)  # erode within a slice only
    for value in range(1, len(OVERLAY_COLORS) + 1):
        region = classes >= value
        edge = region & ~ndimage.binary_erosion(region, structure=cross, border_value=0)
        out[edge] = value
    return out


def save_gray(sheet: np.ndarray, path: Path, quality: int) -> None:
    Image.fromarray(sheet.astype(np.uint8), mode="L").save(path, "WEBP", quality=quality, method=6)


def save_classes(sheet: np.ndarray, path: Path) -> None:
    """Classes 0..3 as a palette PNG: 0 transparent, 1..3 in the demo's region colors."""
    image = Image.fromarray(sheet.astype(np.uint8), mode="P")
    palette = [0, 0, 0]
    for color in OVERLAY_COLORS:
        palette += [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    image.putpalette(palette)
    image.save(path, "PNG", optimize=True, transparency=0)


def export_case(
    case_id: str,
    image: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    out: Path,
    *,
    quality: int = 72,
) -> dict:
    """Write one case's sprite sheets to ``out/<case_id>/`` and return its layout."""
    folder = Path(out) / case_id
    folder.mkdir(parents=True, exist_ok=True)
    display = to_display(image)  # (4, x, y, z) uint8, background 0
    gt_classes, pred_classes = regions_to_overlay(gt), regions_to_overlay(pred)
    n, h, w = axial_tiles(gt_classes).shape
    cols = grid_columns(n, h, w)
    files = {}
    for channel, volume in zip(CHANNELS, display, strict=True):
        name = f"{channel.lower()}.webp"
        save_gray(sprite(axial_tiles(volume), cols), folder / name, quality)
        files[channel] = f"{case_id}/{name}"
    save_classes(sprite(axial_tiles(pred_classes), cols), folder / "pred.png")
    save_classes(sprite(outlines(axial_tiles(gt_classes)), cols), folder / "gt.png")
    files["pred"], files["gt"] = f"{case_id}/pred.png", f"{case_id}/gt.png"
    return {
        "id": case_id,
        "slices": n,
        "tile": {"width": w, "height": h},
        "columns": cols,
        "start": best_slice(gt_classes, "axial"),
        "files": files,
    }


def preview(image: np.ndarray, pred: np.ndarray, path: Path, quality: int = 80) -> None:
    """One axial slice with the predicted regions, for the landing page."""
    display, classes = to_display(image), regions_to_overlay(pred)
    index = best_slice(classes, "axial")
    rgb = render_slice(display[0], classes, "axial", index, scale=2)
    Image.fromarray(rgb).save(path, "WEBP", quality=quality, method=6)


def figures(per_case: Path, img_dir: Path) -> Path:
    """Redraw the Dice-vs-volume figure from saved per-case scores in the site's dark theme."""
    with open(per_case, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return report.plot_dice_vs_volume(rows, Path(img_dir) / FIGURE_NAME, "test", report.DARK)


def build(
    checkpoint: Path,
    cases: dict[str, str] | None = None,
    out: Path = DEFAULT_OUT,
    *,
    root: Path | None = None,
    split: Path | None = None,
    device: torch.device | None = None,
) -> Path:
    """Run the model on held-out test cases and write ``out/cases`` and ``out/img``."""
    cases = DEFAULT_CASES if cases is None else cases
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, info = load_checkpoint(Path(checkpoint), device)
    spacing = tuple(float(s) for s in cfg.data.spacing)
    test = build_datasets(
        cfg.data.source,
        Path(root or cfg.data.root),
        Path(split or cfg.data.split),
        patch_size=cfg.data.patch_size,
        spacing=spacing,
    )["test"]
    index = {str(item["id"]): i for i, item in enumerate(test.data)}
    outside = sorted(set(cases) - set(index))
    if outside:
        raise KeyError(f"Not in the test split, refusing to publish: {outside}")

    data_dir, img_dir = Path(out) / "cases", Path(out) / "img"
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for case_id, title in cases.items():
        item = test[index[case_id]]
        image = item["image"].numpy()
        gt = item["label"].numpy() > 0.5
        pred = predict(model, item["image"], cfg, device)
        entry = export_case(case_id, image, gt, pred, data_dir)
        entry["title"] = title
        entry["metrics"] = case_metrics(pred, gt, spacing)
        entries.append(entry)
        if case_id == PREVIEW_CASE:
            preview(image, pred, img_dir / "preview.webp")
        print(f"{case_id}: {entry['slices']} slices, mean Dice {entry['metrics']['dice_mean']:.3f}")
    if PER_CASE.is_file():
        figures(PER_CASE, img_dir)
    meta = {
        "model": {"run": cfg.run_name, "epoch": info["epoch"], "split": str(cfg.data.split)},
        "channels": list(CHANNELS),
        "regions": list(REGIONS),
        "colors": OVERLAY_COLORS,
        "orientation": "axial; anterior up; the patient's left on the image's left",
        "license": "Images derived from MSD Task01_BrainTumour, CC BY-SA 4.0",
        "cases": entries,
    }
    (data_dir / "cases.json").write_text(
        json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (data_dir / "ATTRIBUTION.txt").write_text(ATTRIBUTION, encoding="utf-8", newline="\n")
    return Path(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/segresnet_baseline_v2/best.pt")
    )
    parser.add_argument("--cases", nargs="*", default=list(DEFAULT_CASES))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--root", type=Path, default=None, help="data root (default: config)")
    parser.add_argument("--split", type=Path, default=None, help="split file (default: config)")
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help=f"only redraw the site figure from saved per-case scores ({PER_CASE})",
    )
    args = parser.parse_args(argv)
    if args.figures_only:
        print(f"Wrote {figures(PER_CASE, args.out / 'img')}.")
        return
    cases = {c: DEFAULT_CASES.get(c, f"Test case {c}") for c in args.cases}
    out = build(args.checkpoint, cases, args.out, root=args.root, split=args.split)
    files = [f for f in out.rglob("*") if f.is_file()]
    size = sum(f.stat().st_size for f in files) / 1e6
    print(f"Wrote {out} ({len(files)} files, {size:.1f} MB).")


if __name__ == "__main__":
    main()
