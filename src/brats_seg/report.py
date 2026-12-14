"""Figures for the results write-up: training curves, Dice vs volume, prediction overlays.

All figures use ``matplotlib.figure.Figure`` without pyplot, so they render headless.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from brats_seg.eda import GRID, REGION_COLORS, SERIES_COLOR, TEXT, TEXT_2, _style
from brats_seg.labels import REGIONS
from brats_seg.overlay import OVERLAY_COLORS, OVERLAY_NAMES, regions_to_overlay
from brats_seg.preview import _show
from brats_seg.sources import CHANNELS

REGION_TITLES = {"WT": "Whole tumor", "TC": "Tumor core", "ET": "Enhancing tumor"}
# Disagreement map: 1 = prediction under-segments (missed), 2 = over-segments (extra).
ERROR_COLORS = ["#00b4d8", "#e0249a"]
ERROR_NAMES = ["missed (prediction lower region)", "extra (prediction higher region)"]
CREDIT = "Images: MSD Task01_BrainTumour (CC BY-SA 4.0), derived from BraTS. Not for clinical use."


def read_log(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _spread_labels(values: list[float], min_gap: float) -> list[float]:
    """Nudge label positions apart (keeping their order) so none are closer than ``min_gap``."""
    order = np.argsort(values)
    placed = np.array(values, dtype=float)[order]
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + min_gap)
    out = np.empty_like(placed)
    out[order] = placed
    return out.tolist()


def plot_training_curves(log_path: Path, path: Path, best_epoch: int | None = None) -> Path:
    """Two panels on separate axes: training loss per epoch, validation Dice per region."""
    rows = read_log(log_path)
    epochs = np.array([int(r["epoch"]) for r in rows])
    loss = np.array([float(r["train_loss"]) for r in rows])
    val = [r for r in rows if r.get("val_dice_wt")]

    fig = Figure(figsize=(10, 3.6))
    ax_loss, ax_dice = fig.subplots(1, 2)

    ax_loss.plot(epochs, loss, color=SERIES_COLOR, linewidth=1.6)
    ax_loss.set_title("Training loss (soft Dice + BCE)", fontsize=9, color=TEXT, loc="left")
    ax_loss.set_ylabel("Loss", fontsize=8, color=TEXT_2)

    if val:
        v_epochs = np.array([int(r["epoch"]) for r in val])
        ends = []
        for region in REGIONS:
            dice = np.array([float(r[f"val_dice_{region.lower()}"]) for r in val])
            ax_dice.plot(v_epochs, dice, color=REGION_COLORS[region], linewidth=1.6,
                         marker="o", markersize=3.5, markeredgecolor="white",
                         markeredgewidth=0.6, label=region)  # fmt: skip
            ends.append(float(dice[-1]))
        low = min(float(r[f"val_dice_{g.lower()}"]) for r in val for g in REGIONS)
        span = 1.0 - max(low - 0.05, 0.0)
        ax_dice.set_ylim(max(low - 0.05, 0.0), 1.0)
        for region, y in zip(REGIONS, _spread_labels(ends, span * 0.06), strict=True):
            ax_dice.annotate(region, (v_epochs[-1], y), xytext=(6, 0),
                             textcoords="offset points", va="center", fontsize=8,
                             color=TEXT)  # fmt: skip
        ax_dice.legend(loc="lower right", fontsize=8, frameon=False, ncol=3)
    ax_dice.set_title("Validation Dice per region (whole volumes, every 5 epochs)",
                      fontsize=9, color=TEXT, loc="left")  # fmt: skip
    ax_dice.set_ylabel("Dice", fontsize=8, color=TEXT_2)

    for ax in (ax_loss, ax_dice):
        ax.set_xlabel("Epoch", fontsize=8, color=TEXT_2)
        _style(ax)
        if best_epoch is not None:
            ax.axvline(best_epoch, color=TEXT_2, linewidth=1, linestyle=(0, (3, 2)))
            ax.text(best_epoch, 0.98, f" best.pt (epoch {best_epoch})", fontsize=7.5,
                    color=TEXT_2, transform=ax.get_xaxis_transform(), va="top")  # fmt: skip
    fig.tight_layout()
    return _save(fig, path)


def log_ticks(lo: float, hi: float, max_ticks: int = 6) -> list[float]:
    """Readable ticks for a log axis from ``lo`` to ``hi``: 1-2-5 steps, or decades if too many.

    Matplotlib labels minor ticks (2x10^1, 3x10^1, ...) when the data span less than a decade,
    and those labels overlap; fixed ticks with plain numbers avoid that.
    """
    if not 0 < lo <= hi:
        raise ValueError(f"need 0 < lo <= hi, got {lo}, {hi}")
    exponents = range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
    for steps in ((1, 2, 5), (1,)):
        ticks = [m * 10.0**e for e in exponents for m in steps if lo <= m * 10.0**e <= hi]
        if 2 <= len(ticks) <= max_ticks:
            return ticks
    return ticks[:: max(1, int(np.ceil(len(ticks) / max_ticks)))] or [lo, hi]


@dataclass(frozen=True)
class Theme:
    """Colours of a results figure: the light default for the docs, a dark one for the site."""

    background: str = "white"
    text: str = TEXT
    text_2: str = TEXT_2
    grid: str = GRID
    regions: dict[str, str] = field(default_factory=lambda: dict(REGION_COLORS))
    dpi: int = 110


LIGHT = Theme()
# Matches site/assets/style.css (card background, text colours) and the WT/TC/ET overlay colours.
DARK = Theme(
    background="#111114",
    text="#ededf0",
    text_2="#a1a1aa",
    grid="#2a2a31",
    regions=dict(zip(REGIONS, OVERLAY_COLORS, strict=True)),
    dpi=220,
)


def plot_dice_vs_volume(
    rows: list[dict],
    path: Path,
    subset: str = "test",
    theme: Theme = LIGHT,
    title: str | None = None,
) -> Path:
    """Per-case Dice against ground-truth region volume (log scale), one panel per region."""
    t = theme
    # Hundreds of cases (external data) need smaller, lighter markers to stay readable.
    size, alpha = (22, 1.0) if len(rows) <= 200 else (9, 0.55)
    fig = Figure(figsize=(10, 3.4), facecolor=t.background)
    axes = fig.subplots(1, 3, sharey=True)
    for ax, region in zip(axes, REGIONS, strict=True):
        key = region.lower()
        vol = np.array([float(r[f"gt_ml_{key}"]) for r in rows])
        dice = np.array([float(r[f"dice_{key}"]) for r in rows])
        shown = vol > 0
        ax.set_facecolor(t.background)
        ax.scatter(vol[shown], dice[shown], s=size, color=t.regions[region], alpha=alpha,
                   edgecolors=t.background, linewidths=0.8 if alpha == 1 else 0.3,
                   zorder=3)  # fmt: skip
        ax.set_xscale("log")
        if shown.any():
            ax.xaxis.set_major_locator(FixedLocator(log_ticks(vol[shown].min(), vol[shown].max())))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="x", labelsize=7.5)
        ax.set_ylim(-0.03, 1.03)
        med = float(np.median(dice))
        ax.axhline(med, color=t.text_2, linewidth=1, linestyle=(0, (3, 2)))
        ax.text(0.02, med, f"median {med:.2f}", transform=ax.get_yaxis_transform(),
                fontsize=7.5, color=t.text_2, va="bottom")  # fmt: skip
        hidden = int((~shown).sum())
        note = f", {hidden} empty case not shown" if hidden == 1 else (
            f", {hidden} empty cases not shown" if hidden else ""
        )  # fmt: skip
        ax.set_title(f"{REGION_TITLES[region]} ({region}){note}", fontsize=8.5, color=t.text,
                     loc="left")  # fmt: skip
        ax.set_xlabel("Ground-truth volume (mL, log scale)", fontsize=8, color=t.text_2)
        _style(ax, grid=t.grid, text_2=t.text_2)
        ax.grid(axis="x", color=t.grid, linewidth=0.5)
    axes[0].set_ylabel("Dice per case", fontsize=8, color=t.text_2)
    title = title or f"{subset.capitalize()} split (n = {len(rows)}): Dice vs tumor-region size"
    fig.suptitle(title, fontsize=10, color=t.text, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, path, dpi=t.dpi, facecolor=t.background)


def disagreement_map(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(3, *spatial) masks -> (*spatial) ints: 0 agree, 1 missed, 2 extra.

    Compares the innermost region per voxel (background < WT < TC < ET), so a voxel the
    ground truth calls ET and the prediction calls TC counts as missed.
    """
    g, p = regions_to_overlay(gt), regions_to_overlay(pred)
    out = np.zeros(g.shape, dtype=np.uint8)
    out[p < g] = 1
    out[p > g] = 2
    return out


def save_comparison(
    image: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    path: Path,
    title: str = "",
    scores: dict[str, float] | None = None,
) -> Path:
    """T1c, ground truth, prediction and their disagreement on one axial slice.

    The slice is the one with the largest whole-tumor area in ground truth or prediction,
    so false positives away from the tumor are shown too.
    """
    image = np.asarray(image, dtype=np.float32)
    gt, pred = np.asarray(gt) > 0.5, np.asarray(pred) > 0.5
    area = (gt[0] | pred[0]).sum(axis=(0, 1))
    z = int(area.argmax()) if area.any() else image.shape[-1] // 2
    flair, t1c = image[CHANNELS.index("FLAIR")], image[CHANNELS.index("T1c")]
    errors = disagreement_map(gt[:, :, :, z], pred[:, :, :, z])

    fig = Figure(figsize=(14, 4.3))
    axes = fig.subplots(1, 4)
    _show(axes[0], t1c[:, :, z], None, f"T1c, axial z={z}")
    _show(axes[1], flair[:, :, z], regions_to_overlay(gt[:, :, :, z]), "Ground truth on FLAIR")
    _show(axes[2], flair[:, :, z], regions_to_overlay(pred[:, :, :, z]), "Prediction on FLAIR")
    _show(axes[3], flair[:, :, z], None, "Disagreement")
    masked = np.ma.masked_equal(np.flipud(errors.T), 0)
    axes[3].imshow(masked, cmap=ListedColormap(ERROR_COLORS), vmin=1, vmax=2, alpha=0.8,
                   interpolation="nearest")  # fmt: skip

    if scores:
        title += "   Dice " + ", ".join(f"{r} {scores[r]:.3f}" for r in REGIONS if r in scores)
    fig.suptitle(title, fontsize=10, color=TEXT)
    handles = [Patch(color=c, label=n) for c, n in zip(OVERLAY_COLORS, OVERLAY_NAMES, strict=True)]
    handles += [Patch(color=c, label=n) for c, n in zip(ERROR_COLORS, ERROR_NAMES, strict=True)]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.04))  # fmt: skip
    fig.text(0.5, 0.01, CREDIT, ha="center", fontsize=7, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    return _save(fig, path, dpi=90)


def _save(fig: Figure, path: Path, dpi: int = 110, facecolor: str = "white") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=facecolor)
    return path
