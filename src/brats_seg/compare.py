"""Compare evaluated models case by case: overall table, tumor-size bins, paired differences.

Usage::

    uv run --no-sync python -m brats_seg.compare segresnet_baseline dynunet_baseline \\
        --subset test --out outputs/compare/test.md
    # an entry can also name a folder: outputs/eval/<run>/test_post or any path with per_case.csv

Each entry resolves to a ``per_case.csv`` written by :mod:`brats_seg.evaluate`. All entries
must cover the same cases. Differences are paired (same case, model minus the first entry)
with a percentile bootstrap 95% interval over cases.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from brats_seg.labels import REGIONS

EVAL_DIR = Path("outputs/eval")
ET_BINS = ((0.0, 5.0, "0 < ET < 5 mL"), (5.0, 15.0, "5 ≤ ET < 15 mL"),
           (15.0, float("inf"), "ET ≥ 15 mL"))  # fmt: skip
TC_SMALL_ML = 10.0
N_BOOT = 10_000


def resolve(spec: str, subset: str, eval_dir: Path = EVAL_DIR) -> Path:
    """``per_case.csv`` for a folder, ``<run>/<folder>`` or a run name (``<run>/<subset>``)."""
    for folder in (Path(spec), eval_dir / spec, eval_dir / spec / subset):
        if (folder / "per_case.csv").is_file():
            return folder / "per_case.csv"
    raise FileNotFoundError(f"No per_case.csv for {spec!r} (subset {subset!r}) under {eval_dir}")


def read_rows(path: Path) -> dict[str, dict[str, float]]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["id"]: {k: float(v) for k, v in r.items() if k != "id"} for r in rows}


def bootstrap_ci(
    diffs: np.ndarray, n_boot: int = N_BOOT, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of paired differences and its percentile bootstrap 95% interval."""
    diffs = np.asarray(diffs, dtype=float)
    if diffs.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, diffs.size, size=(n_boot, diffs.size))].mean(axis=1)
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _mean(rows: list[dict[str, float]], key: str) -> float:
    return float(np.mean([r[key] for r in rows])) if rows else float("nan")


def _select(rows: dict[str, dict[str, float]], keep: Callable[[dict], bool]) -> list[str]:
    return [cid for cid, r in rows.items() if keep(r)]


def compare(entries: Sequence[tuple[str, dict[str, dict[str, float]]]]) -> str:
    """Markdown with the overall table, size bins, small-ET detection and paired differences."""
    names = [n for n, _ in entries]
    ref_name, ref = entries[0]
    for name, rows in entries[1:]:
        if set(rows) != set(ref):
            raise ValueError(f"{name} and {ref_name} cover different cases")
    ids = sorted(ref)
    out = [f"Cases: {len(ids)}. Dice: mean ± std (median). HD95 in mm: median.", ""]

    out += ["| Model | WT Dice | TC Dice | ET Dice | Mean Dice | HD95 WT / TC / ET |",
            "|---|---|---|---|---|---|"]  # fmt: skip
    for name, rows in entries:
        cells = []
        for region in REGIONS:
            v = np.array([rows[i][f"dice_{region.lower()}"] for i in ids])
            cells.append(f"{v.mean():.3f} ± {v.std():.3f} ({np.median(v):.3f})")
        mean = np.mean([rows[i]["dice_mean"] for i in ids])
        hd = " / ".join(
            f"{np.median([rows[i][f'hd95_{r.lower()}'] for i in ids]):.1f}" for r in REGIONS
        )
        out.append(f"| {name} | {' | '.join(cells)} | {mean:.3f} | {hd} |")

    # Size bins use the ground truth, which is the same for every entry.
    bins = [(label, _select(ref, lambda r, lo=lo, hi=hi: lo < r["gt_ml_et"] < hi
                            if lo == 0 else lo <= r["gt_ml_et"] < hi))
            for lo, hi, label in ET_BINS]  # fmt: skip
    tc_small = _select(ref, lambda r: r["gt_ml_tc"] < TC_SMALL_ML)
    tc_rest = [i for i in ids if i not in tc_small]
    out += ["", "| ET Dice by true ET volume | Cases | " + " | ".join(names) + " |",
            "|---|---|" + "---|" * len(names)]  # fmt: skip
    for label, sel in bins:
        vals = [_mean([rows[i] for i in sel], "dice_et") for _, rows in entries]
        out.append(f"| {label} | {len(sel)} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    for label, sel in ((f"TC Dice, TC < {TC_SMALL_ML:g} mL", tc_small),
                       (f"TC Dice, TC ≥ {TC_SMALL_ML:g} mL", tc_rest)):  # fmt: skip
        vals = [_mean([rows[i] for i in sel], "dice_tc") for _, rows in entries]
        out.append(f"| {label} | {len(sel)} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")

    small = bins[0][1]
    out += ["", f"Small ET found (0 < true ET < 5 mL, n = {len(small)}; found = any overlap "
            "with the true ET):", ""]  # fmt: skip
    for name, rows in entries:
        found = sum(rows[i]["dice_et"] > 0 for i in small)
        out.append(f"- {name}: {found} / {len(small)}")

    if len(entries) > 1:
        out += ["", f"Paired differences against {ref_name} (mean, bootstrap 95% CI):", "",
                "| Model | WT Dice | TC Dice | ET Dice | Mean Dice | ET Dice, 0 < ET < 5 mL |",
                "|---|---|---|---|---|---|"]  # fmt: skip
        for name, rows in entries[1:]:
            cells = []
            for key, sel in [*((f"dice_{r.lower()}", ids) for r in REGIONS),
                             ("dice_mean", ids), ("dice_et", small)]:  # fmt: skip
                d = np.array([rows[i][key] - ref[i][key] for i in sel])
                m, lo, hi = bootstrap_ci(d)
                cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare evaluated models case by case.")
    parser.add_argument("entries", nargs="+", help="run names or folders with per_case.csv")
    parser.add_argument("--subset", default="test", choices=("test", "val"))
    parser.add_argument("--names", nargs="*", default=None, help="labels for the table")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--out", type=Path, default=None, help="write the markdown here")
    args = parser.parse_args(argv)
    names = args.names or args.entries
    if len(names) != len(args.entries):
        parser.error("--names needs one label per entry")
    entries = [(n, read_rows(resolve(e, args.subset, args.eval_dir)))
               for n, e in zip(names, args.entries, strict=True)]  # fmt: skip
    text = compare(entries)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252: no ≤
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)


if __name__ == "__main__":
    main()
