"""Architecture figure of the SegResNet as configured for training.

Usage::

    uv run --no-sync python -m brats_seg.architecture   # writes docs/figures/architecture.png

Channel counts, block counts, feature sizes and the parameter count come from the config and
from the model that :func:`brats_seg.train.build_model` builds, so the figure follows the code.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from brats_seg.config import Config, load_config
from brats_seg.eda import TEXT, TEXT_2
from brats_seg.labels import REGIONS
from brats_seg.overlay import OVERLAY_COLORS
from brats_seg.sources import CHANNELS

ENCODER = ("#dbe7f3", "#3b6ea5")  # fill, edge
DECODER = ("#f8e5d2", "#b8733a")
IO = ("#f2f2f2", "#7a7a7a")
TIMES = "\u00d7"  # multiplication sign


@dataclass
class Level:
    channels: int
    size: int  # edge length of the cubic feature map
    blocks: int


def describe(cfg: Config) -> tuple[list[Level], list[Level], int]:
    """Encoder and decoder levels (top to bottom) and the parameter count of the model."""
    from brats_seg.train import build_model

    m = cfg.model
    if m.name != "segresnet":
        raise ValueError(f"The figure draws SegResNet only, not {m.name!r}")
    patch = int(cfg.data.patch_size[0])
    encoder = [Level(m.init_filters * 2**i, patch // 2**i, b) for i, b in enumerate(m.blocks_down)]
    levels = reversed(range(len(m.blocks_up)))
    decoder = [
        Level(encoder[i].channels, encoder[i].size, b)
        for i, b in zip(levels, m.blocks_up, strict=True)
    ]
    params = sum(p.numel() for p in build_model(m).parameters())
    return encoder, decoder[::-1], params


def _box(ax, x, y, w, h, colors, text, size=10.5, weight="normal"):
    style = "round,pad=0.02,rounding_size=0.08"
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle=style,
            facecolor=colors[0],
            edgecolor=colors[1],
            linewidth=1.4,
        )
    )
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color=TEXT,
        weight=weight,
        linespacing=1.35,
    )


def _arrow(ax, start, end, color=TEXT_2, style="-|>", dashed=False):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=13,
            color=color,
            linewidth=1.4,
            linestyle=(0, (4, 3)) if dashed else "-",
            shrinkA=2,
            shrinkB=2,
        )
    )


def _blocks(n: int) -> str:
    return f"{n} ResBlock" + ("s" if n != 1 else "")


def plot_architecture(cfg: Config, path: Path) -> Path:
    encoder, decoder, params = describe(cfg)
    depth = len(encoder)
    fig = Figure(figsize=(12.5, 6.3))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0.3, 6.6)
    ax.axis("off")

    top, step, w, h = 5.25, 1.12, 2.0, 0.78
    x_in, x_enc, x_dec, x_out = 0.95, 4.0, 8.6, 11.6
    ys = [top - i * step for i in range(depth)]
    patch = encoder[0].size

    ax.text(
        0.25,
        6.3,
        f"SegResNet as trained here ({params / 1e6:.1f} M parameters)",
        fontsize=15,
        color=TEXT,
        weight="bold",
        va="center",
    )
    ax.text(
        0.25,
        5.95,
        f"Training input: random {patch}³ patches. At inference the same network "
        f"slides a {patch}³ window over the whole brain volume.",
        fontsize=10.5,
        color=TEXT_2,
        va="center",
    )

    # Input and stem.
    _box(
        ax,
        x_in,
        ys[0],
        1.55,
        h,
        IO,
        f"{len(CHANNELS)} {TIMES} {patch}³\n" + ", ".join(CHANNELS),
        9.5,
    )
    _arrow(ax, (x_in + 0.8, ys[0]), (x_enc - w / 2, ys[0]))
    ax.text(
        (x_in + 0.8 + x_enc - w / 2) / 2,
        ys[0] + 0.2,
        f"3³ conv → {encoder[0].channels}",
        ha="center",
        fontsize=8.5,
        color=TEXT_2,
    )
    ax.text(
        (x_in + 0.8 + x_enc - w / 2) / 2,
        ys[0] - 0.26,
        f"dropout {cfg.model.dropout:g}",
        ha="center",
        fontsize=8.5,
        color=TEXT_2,
    )

    # Encoder (the last level is the bottleneck, drawn centered at the bottom).
    for i, level in enumerate(encoder):
        x = x_enc if i < depth - 1 else (x_enc + x_dec) / 2
        label = f"{level.channels} ch · {level.size}³\n{_blocks(level.blocks)}"
        _box(ax, x, ys[i], w, h, ENCODER, label, weight="bold" if i == depth - 1 else "normal")
        if i > 0:
            x_prev = x_enc
            start = (x_prev, ys[i - 1] - h / 2)
            end = (x, ys[i] + h / 2) if i < depth - 1 else (x - w / 2, ys[i] + h / 4)
            _arrow(ax, start, end)
            ax.text(
                x_prev - 0.12,
                (ys[i - 1] + ys[i]) / 2,
                "3³ conv\nstride 2",
                ha="right",
                va="center",
                fontsize=8.5,
                color=TEXT_2,
            )
    ax.text(
        (x_enc + x_dec) / 2,
        ys[-1] - 0.62,
        "bottleneck",
        ha="center",
        fontsize=9,
        color=TEXT_2,
        style="italic",
    )

    # Decoder, bottom to top, with additive skip connections.
    for i in reversed(range(depth - 1)):
        level = decoder[i]
        label = f"{level.channels} ch · {level.size}³\n{_blocks(level.blocks)}"
        _box(ax, x_dec, ys[i], w, h, DECODER, label)
        if i == depth - 2:
            start = ((x_enc + x_dec) / 2 + w / 2, ys[i + 1] + h / 4)
        else:
            start = (x_dec, ys[i + 1] + h / 2)
        _arrow(ax, start, (x_dec, ys[i] - h / 2))
        ax.text(
            x_dec + 0.12,
            (ys[i] + ys[i + 1]) / 2,
            f"1³ conv, then\n{TIMES}2 trilinear up",
            ha="left",
            va="center",
            fontsize=8.5,
            color=TEXT_2,
        )
        _arrow(ax, (x_enc + w / 2, ys[i]), (x_dec - w / 2, ys[i]), dashed=True)
        ax.text(
            (x_enc + x_dec) / 2,
            ys[i] + 0.13,
            "skip: add (+)",
            ha="center",
            fontsize=8.5,
            color=TEXT_2,
        )

    # Head and outputs.
    n_out = len(REGIONS)
    _box(ax, x_out, ys[0], 1.6, h, IO, f"{n_out} {TIMES} {patch}³\nsigmoid", 9.5)
    _arrow(ax, (x_dec + w / 2, ys[0]), (x_out - 0.8, ys[0]))
    ax.text(
        (x_dec + w / 2 + x_out - 0.8) / 2,
        ys[0] + 0.2,
        f"1³ conv → {n_out}",
        ha="center",
        fontsize=8.5,
        color=TEXT_2,
    )
    names = {"WT": "whole tumor", "TC": "tumor core", "ET": "enhancing"}
    for j, (region, color) in enumerate(zip(REGIONS, OVERLAY_COLORS, strict=True)):
        y = ys[0] - 0.75 - 0.33 * j
        ax.add_patch(
            FancyBboxPatch(
                (x_out - 0.75, y - 0.1),
                0.2,
                0.2,
                boxstyle="round,pad=0.01",
                facecolor=color,
                edgecolor="none",
            )
        )
        ax.text(
            x_out - 0.45,
            y,
            f"{region}  {names.get(region, '')}",
            va="center",
            fontsize=9.5,
            color=TEXT,
        )
    ax.text(
        x_out - 0.75,
        ys[0] - 0.75 - 0.33 * n_out,
        "threshold 0.5 each",
        fontsize=8.5,
        color=TEXT_2,
        va="center",
    )

    # Legend for the building block.
    ax.text(
        0.25,
        0.92,
        "ResBlock: GroupNorm → ReLU → 3³ conv → GroupNorm → ReLU → 3³ conv, plus "
        "the input (identity shortcut). GroupNorm uses 8 groups, so batch size 1 works.",
        fontsize=9.5,
        color=TEXT_2,
        va="center",
    )
    ax.text(
        0.25,
        0.6,
        "Channels double at each stride-2 step; the decoder halves them again and "
        "adds the encoder features of the same size.",
        fontsize=9.5,
        color=TEXT_2,
        va="center",
    )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor="white")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the SegResNet architecture figure.")
    parser.add_argument("--config", type=Path, default=Path("configs/segresnet_baseline.yaml"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures/architecture.png"))
    args = parser.parse_args(argv)
    print(plot_architecture(load_config(args.config, []), args.out))


if __name__ == "__main__":
    main()
