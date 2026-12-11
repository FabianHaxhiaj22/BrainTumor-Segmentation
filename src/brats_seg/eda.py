"""Exploratory analysis: per-case geometry, tumor-region volumes and intensity ranges.

Usage::

    uv run --no-sync python -m brats_seg.eda --source msd --root data/raw \\
        --split splits/msd_task01_patients.json

Writes ``outputs/eda/case_stats.csv`` and ``outputs/eda/summary.md`` (git-ignored) and two
figures to ``docs/figures/``. The figures show aggregate statistics only, no patient images.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from matplotlib.figure import Figure

from brats_seg.labels import REGIONS, LabelConvention, labels_to_regions
from brats_seg.sources import CHANNELS, get_source
from brats_seg.split import SUBSETS, load_split

# Reference categorical palette, first three slots (validated as a set): WT, TC, ET.
REGION_COLORS = {"WT": "#257de0", "TC": "#f47230", "ET": "#00b894"}
SERIES_COLOR = "#257de0"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
PERCENTILES = (1, 50, 99)


def _load_channels(image: str | list[str]) -> tuple[np.ndarray, nib.Nifti1Image]:
    """Return ``(array (x, y, z, C), first image)`` for a 4D file or a list of 3D files."""
    if isinstance(image, str):
        img = nib.load(image)
        data = np.asarray(img.dataobj, dtype=np.float32)
        return (data if data.ndim == 4 else data[..., None]), img
    imgs = [nib.load(p) for p in image]
    return np.stack([np.asarray(i.dataobj, dtype=np.float32) for i in imgs], axis=-1), imgs[0]


def case_stats(item: dict, convention: LabelConvention) -> dict[str, object]:
    """Geometry, label counts, region volumes (mL) and brain intensity percentiles of a case."""
    image, img = _load_channels(item["image"])  # type: ignore[arg-type]
    label = np.asarray(nib.load(str(item["label"])).dataobj, dtype=np.uint8)
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    voxel_ml = float(np.prod(spacing)) / 1000.0

    row: dict[str, object] = {
        "id": item["id"],
        "shape": "x".join(str(s) for s in image.shape[:3]),
        "spacing": "x".join(f"{s:g}" for s in spacing),
        "orientation": "".join(nib.aff2axcodes(img.affine)),
        "shape_match": image.shape[:3] == label.shape,
    }
    values, counts = np.unique(label, return_counts=True)
    for v, c in zip(values.tolist(), counts.tolist(), strict=True):
        row[f"label_{v}_voxels"] = c

    regions = labels_to_regions(label, convention)
    for name, region in zip(REGIONS, regions, strict=True):
        row[f"{name}_ml"] = round(float(region.sum()) * voxel_ml, 3)

    brain = (image != 0).any(axis=-1)
    row["brain_ml"] = round(float(brain.sum()) * voxel_ml, 1)
    for c, name in enumerate(CHANNELS):
        values = image[..., c][brain]
        for p, v in zip(PERCENTILES, np.percentile(values, PERCENTILES), strict=True):
            row[f"{name}_p{p}"] = round(float(v), 1)
        row[f"{name}_max"] = round(float(values.max()), 1)
        # Share of the brain this sequence covers (some FLAIR scans are a partial slab).
        row[f"{name}_coverage"] = round(float((values != 0).mean()), 4)
    return row


def collect_stats(items: list[dict], convention: LabelConvention, workers: int = 8) -> list[dict]:
    if workers <= 1:
        return [case_stats(item, convention) for item in items]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(case_stats, items, [convention] * len(items), chunksize=4))


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval=0)
        writer.writeheader()
        writer.writerows(rows)


def _describe(values: np.ndarray) -> str:
    q1, med, q3 = np.percentile(values, (25, 50, 75))
    return (
        f"{values.mean():.1f} ± {values.std():.1f} | {med:.1f} [{q1:.1f}, {q3:.1f}] | "
        f"{values.min():.1f} | {values.max():.1f}"
    )


def summarize(rows: list[dict], split: dict | None = None) -> str:
    """Markdown tables for the data card."""
    lines = []
    n = len(rows)
    lines.append(f"Cases analysed: {n}\n")
    for key in ("shape", "spacing", "orientation"):
        counts: dict[str, int] = {}
        for row in rows:
            counts[str(row[key])] = counts.get(str(row[key]), 0) + 1
        lines.append(f"- {key}: " + ", ".join(f"{k} ({v})" for k, v in sorted(counts.items())))
    lines.append(f"- image/label shapes match: {sum(bool(r['shape_match']) for r in rows)}/{n}")
    for name in CHANNELS:
        partial = sum(float(r[f"{name}_coverage"]) < 0.9 for r in rows)
        lines.append(f"- cases where {name} covers < 90% of the brain: {partial}")
    for name in REGIONS:
        empty = sum(float(r[f"{name}_ml"]) == 0 for r in rows)
        lines.append(f"- cases with no {name}: {empty}")
    lines.append("")

    if split is not None:
        lines.append("| Subset | Cases |\n|---|---|")
        lines.extend(f"| {s} | {len(split[s])} |" for s in SUBSETS)
        lines.append(f"| total | {sum(len(split[s]) for s in SUBSETS)} |\n")

    lines.append("Tumor-region volumes (mL), all cases:\n")
    lines.append("| Region | mean ± std | median [IQR] | min | max |\n|---|---|---|---|---|")
    for name in REGIONS:
        lines.append(f"| {name} | " + _describe(np.array([r[f"{name}_ml"] for r in rows])) + " |")
    if split is not None:
        lines.append("\nMedian WT / TC / ET volume (mL) per subset:\n")
        lines.append("| Subset | WT | TC | ET |\n|---|---|---|---|")
        by_id = {r["id"]: r for r in rows}
        for s in SUBSETS:
            sub = [by_id[i] for i in split[s] if i in by_id]
            meds = [np.median([r[f"{name}_ml"] for r in sub]) for name in REGIONS]
            lines.append(f"| {s} | " + " | ".join(f"{m:.1f}" for m in meds) + " |")

    lines.append(
        "\nRaw intensities over brain voxels (per-case percentiles, summarised over cases):\n"
    )
    lines.append("| Channel | p1 median [range] | p50 median [range] | p99 median [range] |")
    lines.append("|---|---|---|---|")
    for name in CHANNELS:
        cells = []
        for p in PERCENTILES:
            v = np.array([r[f"{name}_p{p}"] for r in rows])
            cells.append(f"{np.median(v):.0f} [{v.min():.0f}, {v.max():.0f}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _style(ax, grid: str = GRID, text_2: str = TEXT_2) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=text_2, labelsize=8)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_region_volumes(rows: list[dict], path: Path) -> Path:
    """Histogram of WT/TC/ET volume per case, one panel per region, shared mL axis."""
    vols = {name: np.array([r[f"{name}_ml"] for r in rows], dtype=float) for name in REGIONS}
    top = max(v.max() for v in vols.values())
    bins = np.linspace(0, top * 1.02 if top > 0 else 1, 31)

    fig = Figure(figsize=(10, 3.2))
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    for ax, name in zip(axes, REGIONS, strict=True):
        ax.hist(vols[name], bins=bins, color=REGION_COLORS[name], edgecolor="white", linewidth=1)
        med = float(np.median(vols[name]))
        ax.axvline(med, color=TEXT, linewidth=1, linestyle=(0, (3, 2)))
        ax.text(med, 0.97, f" median {med:.0f} mL", transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=8, color=TEXT)  # fmt: skip
        empty = int((vols[name] == 0).sum())
        title = {"WT": "Whole tumor", "TC": "Tumor core", "ET": "Enhancing tumor"}[name]
        ax.set_title(f"{title} ({name})" + (f", {empty} cases with none" if empty else ""),
                     fontsize=9, color=TEXT, loc="left")  # fmt: skip
        ax.set_xlabel("Volume per case (mL)", fontsize=8, color=TEXT_2)
        _style(ax)
    axes[0].set_ylabel("Cases", fontsize=8, color=TEXT_2)
    fig.suptitle(f"Tumor-region volumes, MSD Task01 (n = {len(rows)})", fontsize=10,
                 color=TEXT, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout()
    return _save(fig, path)


def plot_intensity_ranges(rows: list[dict], path: Path) -> Path:
    """Per-case p1-p99 range of raw brain intensities, cases sorted by median, per channel."""
    fig = Figure(figsize=(10, 5.6))
    axes = fig.subplots(2, 2).ravel()
    for ax, name in zip(axes, CHANNELS, strict=True):
        p1, p50, p99 = (np.array([r[f"{name}_p{p}"] for r in rows]) for p in PERCENTILES)
        order = np.argsort(p50)
        x = np.arange(len(rows))
        ax.vlines(x, p1[order], p99[order], color=SERIES_COLOR, linewidth=0.8, alpha=0.5)
        ax.plot(x, p50[order], color=SERIES_COLOR, linewidth=2)
        spread = np.percentile(p99, 95) / max(np.percentile(p99, 5), 1e-6)
        ax.set_title(f"{name}: per-case 99th percentile varies {spread:.0f}x (5th-95th pct)",
                     fontsize=9, color=TEXT, loc="left")  # fmt: skip
        ax.set_xlabel("Cases, sorted by median intensity", fontsize=8, color=TEXT_2)
        ax.set_ylabel("Raw intensity", fontsize=8, color=TEXT_2)
        ax.set_xticks([])
        _style(ax)
    fig.suptitle(
        "Raw brain-voxel intensity per case: line = median, bar = 1st-99th percentile. "
        "Scales differ between cases, hence per-case z-scoring.",
        fontsize=10, color=TEXT, x=0.01, ha="left",
    )  # fmt: skip
    fig.tight_layout()
    return _save(fig, path)


def _save(fig: Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor="white")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Exploratory statistics for a data source.")
    parser.add_argument("--source", default="msd")
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--split", type=Path, default=Path("splits/msd_task01_patients.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/eda"))
    parser.add_argument("--figures", type=Path, default=Path("docs/figures"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-cases", type=int, default=None, help="analyse only the first N")
    args = parser.parse_args(argv)

    source = get_source(args.source)
    items = source.build_datalist(args.root)[: args.max_cases]
    rows = collect_stats(items, source.convention, workers=args.workers)
    split = load_split(args.split) if args.split.is_file() else None

    write_csv(rows, args.out / "case_stats.csv")
    summary = summarize(rows, split)
    (args.out / "summary.md").write_text(summary, encoding="utf-8", newline="\n")
    plot_region_volumes(rows, args.figures / "region_volumes.png")
    plot_intensity_ranges(rows, args.figures / "intensity_ranges.png")
    print(summary)
    print(f"Wrote {args.out}/case_stats.csv, {args.out}/summary.md and figures in {args.figures}")


if __name__ == "__main__":
    main()
