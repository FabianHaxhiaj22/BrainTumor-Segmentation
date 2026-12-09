"""Post-processing of the sigmoid outputs, tuned on the validation split only.

Usage::

    # 1. Save validation probabilities (float16) for a run
    uv run --no-sync python -m brats_seg.evaluate --subset val --save-probs \\
        --checkpoint checkpoints/segresnet_baseline/best.pt
    # 2. Search thresholds, minimum component sizes and nesting on them
    uv run --no-sync python -m brats_seg.postprocess tune --run segresnet_baseline
    # 3. Apply the result when evaluating (the test split is evaluated once, at the end)
    uv run --no-sync python -m brats_seg.evaluate --subset test \\
        --checkpoint checkpoints/segresnet_baseline/best.pt \\
        --postprocess outputs/eval/segresnet_baseline/postprocess.json

Steps, in order, per region (WT, TC, ET):

1. **Threshold** the probability (default 0.5, as in training validation).
2. **Remove connected components** (26-connectivity) smaller than ``min_size`` voxels.
3. **Nesting** of the regions: ``"none"`` keeps them independent; ``"intersect"`` keeps
   TC only inside WT and ET only inside TC; ``"union"`` adds ET to TC and TC to WT.

The search is a coordinate search: first threshold and ``min_size`` for each region on its
own (maximizing that region's mean Dice over all validation cases, with the BraTS rule for
empty regions), then the nesting mode for the chosen settings. The validation numbers it
reports are optimistic, because they are measured on the cases the settings were picked on.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from brats_seg.labels import REGIONS

NEST_MODES = ("none", "intersect", "union")
THRESHOLDS = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)
MIN_SIZES = (0, 10, 25, 50, 100, 200, 500)
STRUCTURE = np.ones((3, 3, 3), dtype=bool)  # 26-connectivity
SMALL_ET_ML = 5.0


@dataclass
class PostProcess:
    """Per-region thresholds and minimum component sizes (voxels), then a nesting mode."""

    thresholds: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    min_size: list[int] = field(default_factory=lambda: [0, 0, 0])
    nest: str = "none"

    def __post_init__(self) -> None:
        if len(self.thresholds) != len(REGIONS) or len(self.min_size) != len(REGIONS):
            raise ValueError(f"thresholds and min_size need one value per region {REGIONS}")
        if self.nest not in NEST_MODES:
            raise ValueError(f"nest must be one of {NEST_MODES}, not {self.nest!r}")

    def apply(self, probs: np.ndarray) -> np.ndarray:
        """(3, *spatial) probabilities -> (3, *spatial) boolean WT/TC/ET masks."""
        settings = zip(probs, self.thresholds, self.min_size, strict=True)
        masks = np.stack([remove_small(p > t, m) for p, t, m in settings])
        return nest_regions(masks, self.nest)

    def save(self, path: Path, **extra) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**asdict(self), **extra}, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> PostProcess:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: values[k] for k in ("thresholds", "min_size", "nest")})


def remove_small(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Drop connected components with fewer than ``min_size`` voxels."""
    if min_size <= 0 or not mask.any():
        return mask
    labels, n = ndimage.label(mask, structure=STRUCTURE)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    keep = sizes >= min_size
    keep[0] = False
    return keep[labels]


def nest_regions(masks: np.ndarray, mode: str) -> np.ndarray:
    """Enforce ET inside TC inside WT by intersection or union (``"none"``: unchanged)."""
    wt, tc, et = (m.copy() for m in masks)
    if mode == "intersect":
        tc &= wt
        et &= tc
    elif mode == "union":
        tc |= et
        wt |= tc
    elif mode != "none":
        raise ValueError(f"nest must be one of {NEST_MODES}, not {mode!r}")
    return np.stack([wt, tc, et])


def _dice(inter: float, pred: float, gt: float) -> float:
    return 1.0 if pred + gt == 0 else 2.0 * inter / (pred + gt)


def region_dice_grid(
    prob: np.ndarray,
    gt: np.ndarray,
    thresholds: Sequence[float] = THRESHOLDS,
    min_sizes: Sequence[int] = MIN_SIZES,
) -> np.ndarray:
    """Dice of one region for every (threshold, min_size): shape (len(thresholds), len(sizes)).

    One connected-component labelling per threshold; per component we keep its size and its
    overlap with the ground truth, so every ``min_size`` is scored without new masks.
    """
    gt = np.asarray(gt, dtype=bool)
    gt_vol = float(gt.sum())
    out = np.zeros((len(thresholds), len(min_sizes)))
    for i, t in enumerate(thresholds):
        labels, n = ndimage.label(prob > t, structure=STRUCTURE)
        sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:].astype(float)
        overlap = np.bincount(labels.ravel(), weights=gt.ravel(), minlength=n + 1)[1:]
        for j, m in enumerate(min_sizes):
            keep = sizes >= m
            out[i, j] = _dice(float(overlap[keep].sum()), float(sizes[keep].sum()), gt_vol)
    return out


def iter_probs(folder: Path) -> Iterable[tuple[str, np.ndarray, np.ndarray, list[float]]]:
    """Yield ``(id, probs (3, ...) float32, gt (3, ...) bool, spacing)`` from saved ``.npz``."""
    for path in sorted(Path(folder).glob("*.npz")):
        with np.load(path) as f:
            shape = tuple(int(s) for s in f["shape"])
            gt = np.unpackbits(f["label_bits"], count=int(np.prod(shape))).reshape(shape)
            yield path.stem, f["probs"].astype(np.float32), gt.astype(bool), list(f["spacing"])


def save_probs(path: Path, probs: np.ndarray, gt: np.ndarray, spacing: Sequence[float]) -> Path:
    """Probabilities as float16 and the ground truth as packed bits (validation only)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gt = np.asarray(gt, dtype=bool)
    np.savez_compressed(
        path,
        probs=probs.astype(np.float16),
        label_bits=np.packbits(gt.ravel()),
        shape=np.array(gt.shape),
        spacing=np.array(spacing, dtype=float),
    )
    return path


def _small_et_mean(dice_et: list[float], gt_ml_et: list[float]) -> tuple[float, int]:
    vals = [d for d, v in zip(dice_et, gt_ml_et, strict=True) if 0 < v < SMALL_ET_ML]
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


def tune(
    probs_dir: Path,
    thresholds: Sequence[float] = THRESHOLDS,
    min_sizes: Sequence[int] = MIN_SIZES,
) -> tuple[PostProcess, dict]:
    """Coordinate search on saved validation probabilities; returns the settings and a report."""
    grids: list[np.ndarray] = [[] for _ in REGIONS]  # type: ignore[misc]
    cases = []
    for case_id, probs, gt, _spacing in iter_probs(probs_dir):
        cases.append(case_id)
        for r in range(len(REGIONS)):
            grids[r].append(region_dice_grid(probs[r], gt[r], thresholds, min_sizes))
    if not cases:
        raise FileNotFoundError(f"No saved probabilities (*.npz) in {probs_dir}")
    best_t, best_m = [], []
    for r in range(len(REGIONS)):
        mean = np.mean(grids[r], axis=0)
        i, j = np.unravel_index(int(np.argmax(mean)), mean.shape)
        best_t.append(float(thresholds[i]))
        best_m.append(int(min_sizes[j]))

    default = PostProcess()
    scores: dict[str, dict] = {}
    for mode in NEST_MODES:
        scores[mode] = _score(probs_dir, PostProcess(best_t, best_m, mode))
    best_mode = max(NEST_MODES, key=lambda m: scores[m]["dice_mean"])
    chosen = PostProcess(best_t, best_m, best_mode)
    report = {
        "n_cases": len(cases),
        "default": _score(probs_dir, default),
        "tuned": scores[best_mode],
        "nest_scores": {m: scores[m]["dice_mean"] for m in NEST_MODES},
        "grid": {"thresholds": list(thresholds), "min_sizes": list(min_sizes)},
    }
    return chosen, report


def _score(probs_dir: Path, pp: PostProcess) -> dict:
    """Mean Dice per region and on small-ET cases for one setting (validation)."""
    from brats_seg.evaluate import dice_score

    per_region: list[list[float]] = [[] for _ in REGIONS]
    gt_ml_et: list[float] = []
    for _, probs, gt, spacing in iter_probs(probs_dir):
        masks = pp.apply(probs)
        for r in range(len(REGIONS)):
            per_region[r].append(dice_score(masks[r], gt[r]))
        gt_ml_et.append(float(gt[REGIONS.index("ET")].sum()) * float(np.prod(spacing)) / 1000)
    out = {f"dice_{r.lower()}": float(np.mean(v)) for r, v in zip(REGIONS, per_region,
                                                                    strict=True)}  # fmt: skip
    out["dice_mean"] = float(np.mean(list(out.values())))
    small, n_small = _small_et_mean(per_region[REGIONS.index("ET")], gt_ml_et)
    out["dice_et_small"], out["n_small_et"] = small, n_small
    return out


def report_markdown(chosen: PostProcess, report: dict) -> str:
    d, t = report["default"], report["tuned"]
    rows = [("WT", "dice_wt"), ("TC", "dice_tc"), ("ET", "dice_et"), ("Mean", "dice_mean"),
            (f"ET, cases with 0 < ET < {SMALL_ET_ML:g} mL (n = {t['n_small_et']})",
             "dice_et_small")]  # fmt: skip
    lines = [
        f"Validation, {report['n_cases']} cases. Tuned: thresholds {chosen.thresholds}, "
        f"min component size {chosen.min_size} voxels, nesting {chosen.nest!r}.",
        "Tuned numbers are optimistic: picked and measured on the same cases.",
        "",
        "| Dice | Default (0.5, no post-processing) | Tuned |",
        "|---|---|---|",
    ]
    lines += [f"| {name} | {d[k]:.4f} | {t[k]:.4f} |" for name, k in rows]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tune post-processing on validation outputs.")
    sub = parser.add_subparsers(dest="command", required=True)
    tune_p = sub.add_parser("tune", help="search settings on saved validation probabilities")
    tune_p.add_argument("--run", required=True, help="run name, e.g. segresnet_baseline")
    tune_p.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    args = parser.parse_args(argv)

    run_dir = args.eval_dir / args.run
    chosen, report = tune(run_dir / "val" / "probs")
    chosen.save(run_dir / "postprocess.json", tuned_on="val", report=report)
    text = report_markdown(chosen, report)
    (run_dir / "postprocess.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"Wrote {run_dir / 'postprocess.json'}")


if __name__ == "__main__":
    main()
