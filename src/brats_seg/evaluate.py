"""Evaluate a trained checkpoint on the held-out test split: Dice and HD95 per region.

Usage::

    uv run --no-sync python -m brats_seg.evaluate \\
        --checkpoint checkpoints/segresnet_baseline_v2/best.pt --figures docs/figures/v2
    # validation, saving probabilities for brats_seg.postprocess
    uv run --no-sync python -m brats_seg.evaluate --subset val --save-probs \\
        --checkpoint checkpoints/segresnet_baseline_v2/best.pt

The test split is never used for training or for picking the checkpoint (``best.pt`` is
chosen on the validation split), and post-processing is tuned on validation only
(``--save-probs`` refuses the test split), so test numbers stay unbiased.

Outputs:

- ``outputs/eval/<run>/<subset>/`` (``<subset>_post/`` with ``--postprocess``):
  ``per_case.csv``, ``summary.json`` and ``summary.md``; with ``--save-probs`` also
  ``probs/<id>.npz`` (git-ignored)
- with ``--figures DIR``: training curves, Dice vs tumor volume, and best / median / worst
  cases with prediction and ground truth overlaid

Scoring of empty regions (the BraTS convention). Some cases have no enhancing tumor:

- Dice: 1 if both prediction and ground truth are empty, 0 if only one of them is.
- HD95: 0 mm if both are empty, ``HD95_EMPTY_MM`` (373.13 mm, the diagonal of a
  240 x 240 x 155 mm BraTS volume) if only one of them is.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance

from brats_seg.config import Config, config_from_dict
from brats_seg.datasets import build_datasets
from brats_seg.labels import REGIONS
from brats_seg.postprocess import PostProcess, save_probs
from brats_seg.train import build_model, sliding_window_logits

HD95_EMPTY_MM = 373.13  # sqrt(240^2 + 240^2 + 155^2), the BraTS 2021+ value
METRICS = ("dice", "hd95")
EVAL_SUBSETS = ("test", "val")  # never "train"


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice of two binary masks; 1.0 if both are empty."""
    pred, gt = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    total = int(pred.sum()) + int(gt.sum())
    if total == 0:
        return 1.0
    return 2.0 * int(np.logical_and(pred, gt).sum()) / total


def hd95(pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float] = (1.0, 1.0, 1.0)) -> float:
    """Symmetric 95th-percentile Hausdorff distance in mm between two binary masks.

    0 if both are empty, ``HD95_EMPTY_MM`` if exactly one is empty.
    """
    pred, gt = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    p_any, g_any = bool(pred.any()), bool(gt.any())
    if not p_any and not g_any:
        return 0.0
    if p_any != g_any:
        return HD95_EMPTY_MM
    value = compute_hausdorff_distance(
        torch.from_numpy(pred)[None, None],
        torch.from_numpy(gt)[None, None],
        include_background=True,
        percentile=95,
        spacing=[float(s) for s in spacing],
    )
    return float(value.item())


def case_metrics(
    pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float] = (1.0, 1.0, 1.0)
) -> dict[str, float]:
    """Dice, HD95 and volumes (mL) per region for one case; inputs are (3, *spatial) masks."""
    voxel_ml = float(np.prod(spacing)) / 1000.0
    row: dict[str, float] = {}
    for name, p, g in zip(REGIONS, pred, gt, strict=True):
        key = name.lower()
        row[f"dice_{key}"] = round(dice_score(p, g), 4)
        row[f"hd95_{key}"] = round(hd95(p, g, spacing), 2)
        row[f"gt_ml_{key}"] = round(float(np.count_nonzero(g)) * voxel_ml, 3)
        row[f"pred_ml_{key}"] = round(float(np.count_nonzero(p)) * voxel_ml, 3)
    row["dice_mean"] = round(float(np.mean([row[f"dice_{r.lower()}"] for r in REGIONS])), 4)
    return row


def summarize(rows: list[dict]) -> dict[str, dict[str, dict[str, float]]]:
    """``{metric: {region: {mean, std, median, n}}}`` over all cases (population std)."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for metric in METRICS:
        out[metric] = {}
        for region in REGIONS:
            values = np.array([float(r[f"{metric}_{region.lower()}"]) for r in rows])
            out[metric][region] = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "median": float(np.median(values)),
                "n": len(values),
            }
    return out


def pick_cases(rows: list[dict], key: str = "dice_mean") -> dict[str, dict]:
    """Best, median and worst case by ``key`` (median = middle of the sorted list)."""
    ordered = sorted(rows, key=lambda r: (float(r[key]), str(r["id"])))
    return {"best": ordered[-1], "median": ordered[len(ordered) // 2], "worst": ordered[0]}


def summary_markdown(summary: dict, rows: list[dict]) -> str:
    """Results table plus the empty-ET note, ready to paste into docs/RESULTS.md."""
    lines = [
        "| Region | Dice mean ± std | Dice median | HD95 mean ± std (mm) | HD95 median (mm) |",
        "|---|---|---|---|---|",
    ]
    for region in REGIONS:
        d, h = summary["dice"][region], summary["hd95"][region]
        lines.append(
            f"| {region} | {d['mean']:.3f} ± {d['std']:.3f} | {d['median']:.3f} | "
            f"{h['mean']:.1f} ± {h['std']:.1f} | {h['median']:.1f} |"
        )
    empty = [r for r in rows if float(r["gt_ml_et"]) == 0]
    lines.append(f"\nCases: {len(rows)}. Cases with no ET in the ground truth: {len(empty)}.")
    for r in empty:
        verdict = "correctly predicted no ET" if float(r["pred_ml_et"]) == 0 else (
            f"predicted {float(r['pred_ml_et']):.2f} mL of ET"
        )  # fmt: skip
        lines.append(
            f"- {r['id']}: {verdict} (ET Dice {float(r['dice_et']):.0f}, "
            f"HD95 {float(r['hd95_et']):.1f} mm)"
        )
    if empty:
        rest = [r for r in rows if float(r["gt_ml_et"]) > 0]
        dice = np.array([float(r["dice_et"]) for r in rest])
        hd = np.array([float(r["hd95_et"]) for r in rest])
        lines.append(
            f"\nET over the {len(rest)} cases that have ET: Dice {dice.mean():.3f} ± "
            f"{dice.std():.3f} (median {np.median(dice):.3f}), HD95 {hd.mean():.1f} ± "
            f"{hd.std():.1f} mm (median {np.median(hd):.1f})."
        )
    return "\n".join(lines) + "\n"


def load_checkpoint(path: Path, device: torch.device) -> tuple[torch.nn.Module, Config, dict]:
    """Model in eval mode, its training config, and ``{"epoch", "best_dice"}``."""
    state = torch.load(path, map_location=device, weights_only=False)
    cfg = config_from_dict(state["config"])
    model = build_model(cfg.model).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, cfg, {"epoch": state["epoch"], "best_dice": state["best_dice"]}


@torch.no_grad()
def predict_probs(
    model: torch.nn.Module, image: torch.Tensor, cfg: Config, device: torch.device
) -> np.ndarray:
    """(4, *spatial) image -> (3, *spatial) float32 sigmoid probabilities for WT/TC/ET."""
    logits = sliding_window_logits(model, image[None], cfg, device)[0]
    return torch.sigmoid(logits).cpu().numpy()


def to_masks(probs: np.ndarray, cfg: Config, post: PostProcess | None = None) -> np.ndarray:
    """Probabilities -> boolean masks: tuned post-processing, or the plain training threshold."""
    return post.apply(probs) if post is not None else probs > cfg.val.threshold


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    image: torch.Tensor,
    cfg: Config,
    device: torch.device,
    post: PostProcess | None = None,
) -> np.ndarray:
    """(4, *spatial) image -> (3, *spatial) boolean WT/TC/ET masks."""
    return to_masks(predict_probs(model, image, cfg, device), cfg, post)


def _post_info(post: PostProcess | None, path: Path | None) -> dict | None:
    if post is None or path is None:
        return None
    return {"file": Path(path).as_posix(), **asdict(post)}


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(
    checkpoint: Path,
    *,
    subset: str = "test",
    root: Path | None = None,
    split: Path | None = None,
    out_dir: Path | None = None,
    figures_dir: Path | None = None,
    log_path: Path | None = None,
    device: torch.device | None = None,
    postprocess: Path | None = None,
    save_probabilities: bool = False,
) -> dict:
    """Run inference on ``subset``, score every case and write the tables (and figures)."""
    from brats_seg import report  # matplotlib is only needed here

    if subset not in EVAL_SUBSETS:
        raise ValueError(f"subset must be one of {EVAL_SUBSETS}, not {subset!r}")
    if save_probabilities and subset != "val":
        raise ValueError("Probabilities are saved for tuning, which uses the val split only")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, info = load_checkpoint(Path(checkpoint), device)
    post = PostProcess.load(postprocess) if postprocess else None
    name = f"{subset}_post" if post else subset
    out_dir = Path(out_dir) if out_dir else Path("outputs/eval") / cfg.run_name / name
    spacing = tuple(float(s) for s in cfg.data.spacing)

    dataset = build_datasets(
        cfg.data.source,
        Path(root or cfg.data.root),
        Path(split or cfg.data.split),
        patch_size=cfg.data.patch_size,
        spacing=spacing,
    )[subset]
    print(f"{cfg.run_name} epoch {info['epoch']} | {subset}: {len(dataset)} cases | {device}"
          + (f" | post-processing {postprocess}" if post else ""))  # fmt: skip

    rows: list[dict] = []
    for i in range(len(dataset)):
        data = dataset[i]
        gt = data["label"].numpy() > 0.5
        probs = predict_probs(model, data["image"], cfg, device)
        if save_probabilities:
            save_probs(out_dir / "probs" / f"{data['id']}.npz", probs, gt, spacing)
        pred = to_masks(probs, cfg, post)
        row = {"id": str(data["id"]), **case_metrics(pred, gt, spacing)}
        rows.append(row)
        dice = " ".join(f"{r} {row[f'dice_{r.lower()}']:.3f}" for r in REGIONS)
        print(f"[{i + 1}/{len(dataset)}] {row['id']}  Dice {dice}")

    summary = summarize(rows)
    picks = pick_cases(rows)
    write_csv(rows, out_dir / "per_case.csv")
    table = summary_markdown(summary, rows)
    (out_dir / "summary.md").write_text(table, encoding="utf-8", newline="\n")
    result = {
        "checkpoint": Path(checkpoint).as_posix(),
        "epoch": info["epoch"],
        "val_mean_dice": info["best_dice"],
        "subset": subset,
        "postprocess": _post_info(post, postprocess),
        "n_cases": len(rows),
        "summary": summary,
        "picked": {k: v["id"] for k, v in picks.items()},
        "hd95_empty_mm": HD95_EMPTY_MM,
    }
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    if figures_dir is not None:
        figures_dir = Path(figures_dir)
        log_path = Path(log_path) if log_path else cfg.log_dir / "log.csv"
        if log_path.is_file():
            report.plot_training_curves(
                log_path, figures_dir / "training_curves.png", best_epoch=info["epoch"]
            )
        report.plot_dice_vs_volume(rows, figures_dir / f"{subset}_dice_vs_volume.png", subset)
        by_id = {str(item["id"]): i for i, item in enumerate(dataset.data)}  # type: ignore[attr-defined]
        for kind, row in picks.items():
            data = dataset[by_id[row["id"]]]
            pred = predict(model, data["image"], cfg, device, post)
            report.save_comparison(
                data["image"].numpy(),
                data["label"].numpy() > 0.5,
                pred,
                figures_dir / f"{subset}_case_{kind}.png",
                title=f"{kind.capitalize()} {subset} case by mean Dice: {row['id']}",
                scores={r: float(row[f"dice_{r.lower()}"]) for r in REGIONS},
            )

    print(table)
    print(f"Wrote {out_dir}/per_case.csv, summary.json, summary.md")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Dice and HD95 per region on test or val.")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/segresnet_baseline_v2/best.pt")
    )
    parser.add_argument("--subset", default="test", choices=EVAL_SUBSETS)
    parser.add_argument("--root", type=Path, default=None, help="data root (default: config)")
    parser.add_argument("--split", type=Path, default=None, help="split file (default: config)")
    parser.add_argument(
        "--out", type=Path, default=None, help="default: outputs/eval/<run>/<subset>[_post]"
    )
    parser.add_argument("--figures", type=Path, default=None, help="write figures here")
    parser.add_argument("--log", type=Path, default=None, help="training log.csv to plot")
    parser.add_argument("--postprocess", type=Path, default=None, help="postprocess.json (val)")
    parser.add_argument(
        "--save-probs", action="store_true", help="save probabilities (val only) for tuning"
    )
    args = parser.parse_args(argv)
    evaluate(
        args.checkpoint,
        subset=args.subset,
        root=args.root,
        split=args.split,
        out_dir=args.out,
        figures_dir=args.figures,
        log_path=args.log,
        postprocess=args.postprocess,
        save_probabilities=args.save_probs,
    )


if __name__ == "__main__":
    main()
