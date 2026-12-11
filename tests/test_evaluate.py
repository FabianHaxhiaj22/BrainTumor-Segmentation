"""Metrics, case picking, figures and an end-to-end evaluation on synthetic volumes (CPU)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from brats_seg.config import load_config
from brats_seg.evaluate import (
    HD95_EMPTY_MM,
    case_metrics,
    dice_score,
    evaluate,
    hd95,
    main,
    pick_cases,
    summarize,
    summary_markdown,
)
from brats_seg.report import disagreement_map, plot_training_curves, save_comparison
from brats_seg.split import load_split
from brats_seg.train import train

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "segresnet_baseline.yaml"


def _cube(lo: int, hi: int, shape=(20, 20, 20), shift: int = 0) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[lo + shift : hi + shift, lo:hi, lo:hi] = True
    return mask


def test_dice_known_values() -> None:
    a = _cube(5, 10)
    assert dice_score(a, a) == 1.0
    assert dice_score(a, _cube(12, 16)) == 0.0
    # 5x5x5 cubes overlapping in 3 of 5 rows: 2 * 75 / 250
    assert dice_score(a, _cube(5, 10, shift=2)) == pytest.approx(0.6)


def test_dice_empty_regions_follow_brats_convention() -> None:
    empty = np.zeros((8, 8, 8), dtype=bool)
    assert dice_score(empty, empty) == 1.0
    assert dice_score(_cube(2, 4, (8, 8, 8)), empty) == 0.0
    assert dice_score(empty, _cube(2, 4, (8, 8, 8))) == 0.0


def test_hd95_known_values() -> None:
    a = _cube(5, 10)
    assert hd95(a, a) == 0.0
    assert hd95(a, _cube(5, 10, shift=2)) == pytest.approx(2.0)
    # Spacing scales distances: a 2-voxel shift along x at 1.5 mm is 3 mm.
    assert hd95(a, _cube(5, 10, shift=2), spacing=(1.5, 1.0, 1.0)) == pytest.approx(3.0)


def test_hd95_empty_regions() -> None:
    empty = np.zeros((20, 20, 20), dtype=bool)
    assert hd95(empty, empty) == 0.0
    assert hd95(_cube(5, 10), empty) == HD95_EMPTY_MM
    assert hd95(empty, _cube(5, 10)) == HD95_EMPTY_MM


def test_case_metrics_per_region() -> None:
    gt = np.stack([_cube(4, 14), _cube(6, 12), np.zeros((20, 20, 20), dtype=bool)])
    pred = np.stack([_cube(4, 14), _cube(6, 12, shift=2), np.zeros((20, 20, 20), dtype=bool)])
    row = case_metrics(pred, gt, spacing=(1.0, 1.0, 1.0))
    assert row["dice_wt"] == 1.0 and row["hd95_wt"] == 0.0
    assert 0 < row["dice_tc"] < 1 and row["hd95_tc"] == pytest.approx(2.0)
    assert row["dice_et"] == 1.0 and row["hd95_et"] == 0.0  # both empty
    assert row["gt_ml_wt"] == pytest.approx(1.0)  # 10^3 voxels of 1 mm^3
    assert row["dice_mean"] == pytest.approx((2 + row["dice_tc"]) / 3, abs=1e-4)


def _rows(dice_means: list[float]) -> list[dict]:
    rows = []
    for i, d in enumerate(dice_means):
        row = {"id": f"case{i}", "dice_mean": d, "gt_ml_et": 1.0, "pred_ml_et": 1.0}
        for region in ("wt", "tc", "et"):
            row[f"dice_{region}"] = d
            row[f"hd95_{region}"] = 10 * (1 - d)
        rows.append(row)
    return rows


def test_summarize_and_pick_cases() -> None:
    rows = _rows([0.9, 0.5, 0.7, 0.8, 0.6])
    summary = summarize(rows)
    wt = summary["dice"]["WT"]
    assert wt["mean"] == pytest.approx(0.7)
    assert wt["median"] == pytest.approx(0.7)
    assert wt["std"] == pytest.approx(np.std([0.9, 0.5, 0.7, 0.8, 0.6]))
    assert wt["n"] == 5
    assert summary["hd95"]["ET"]["mean"] == pytest.approx(3.0)
    picks = pick_cases(rows)
    assert {k: v["id"] for k, v in picks.items()} == {
        "best": "case0",
        "median": "case2",
        "worst": "case1",
    }


def test_summary_markdown_reports_empty_et_cases() -> None:
    rows = _rows([0.9, 0.5, 0.7])
    rows[1].update(gt_ml_et=0.0, pred_ml_et=0.4, dice_et=0.0, hd95_et=HD95_EMPTY_MM)
    text = summary_markdown(summarize(rows), rows)
    assert "| WT |" in text and "| ET |" in text
    assert "Cases with no ET in the ground truth: 1" in text
    assert "case1: predicted 0.40 mL of ET" in text
    assert "ET over the 2 cases that have ET" in text


def test_disagreement_map() -> None:
    gt = np.zeros((3, 4, 4, 4), dtype=bool)
    pred = np.zeros_like(gt)
    gt[:, 0, 0, 0] = True  # GT says ET, prediction background -> missed
    pred[0, 1, 1, 1] = True  # prediction WT where GT is background -> extra
    gt[0:2, 2, 2, 2] = pred[0:2, 2, 2, 2] = True  # agree on TC
    errors = disagreement_map(gt, pred)
    assert errors[0, 0, 0] == 1 and errors[1, 1, 1] == 2 and errors[2, 2, 2] == 0
    assert errors.sum() == 3


def test_figures_render(tmp_path: Path) -> None:
    log = tmp_path / "log.csv"
    log.write_text(
        "epoch,train_loss,lr,val_dice_wt,val_dice_tc,val_dice_et,val_dice_mean\n"
        "1,1.2,2e-4,,,,\n2,0.9,2e-4,0.5,0.4,0.3,0.4\n3,0.8,1e-4,,,,\n4,0.7,1e-5,0.8,0.7,0.69,0.73\n",
        encoding="utf-8",
    )
    curves = plot_training_curves(log, tmp_path / "curves.png", best_epoch=4)
    assert curves.stat().st_size > 0

    rng = np.random.default_rng(0)
    image = rng.normal(size=(4, 24, 24, 16)).astype(np.float32)
    gt = np.zeros((3, 24, 24, 16), dtype=bool)
    gt[0, 8:16, 8:16, 4:12] = gt[1, 10:14, 10:14, 6:10] = gt[2, 11:13, 11:13, 7:9] = True
    out = save_comparison(image, gt, np.roll(gt, 2, axis=1), tmp_path / "case.png", "t", {})
    assert out.stat().st_size > 0


def test_evaluate_runs_on_test_split_only(tiny_cfg, tmp_path: Path) -> None:
    cfg = load_config(CONFIG, [*tiny_cfg, "train.epochs=1"])
    train(cfg)
    ckpt = tmp_path / "ckpt" / "tiny" / "best.pt"
    out, figs = tmp_path / "eval", tmp_path / "figures"

    result = evaluate(ckpt, out_dir=out, figures_dir=figs, log_path=cfg.log_dir / "log.csv")

    with (out / "per_case.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    test_ids = list(load_split(Path(cfg.data.split))["test"])
    assert [r["id"] for r in rows] == test_ids
    for row in rows:
        for region in ("wt", "tc", "et"):
            assert 0.0 <= float(row[f"dice_{region}"]) <= 1.0
            assert 0.0 <= float(row[f"hd95_{region}"]) <= HD95_EMPTY_MM
    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["subset"] == "test" and saved["n_cases"] == len(test_ids) == result["n_cases"]
    assert "| WT |" in (out / "summary.md").read_text(encoding="utf-8")
    names = {p.name for p in figs.iterdir()}
    assert {"training_curves.png", "test_dice_vs_volume.png"} <= names
    assert {f"test_case_{k}.png" for k in ("best", "median", "worst")} <= names


def test_cli_refuses_the_training_split(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--checkpoint", str(tmp_path / "none.pt"), "--subset", "train"])


def test_log_ticks_are_few_readable_and_in_range() -> None:
    from brats_seg.report import log_ticks

    assert log_ticks(12.9, 227.1) == [20.0, 50.0, 100.0, 200.0]  # less than a decade: 1-2-5
    assert log_ticks(0.023, 80.8) == [0.1, 1.0, 10.0]  # wide range: decades only
    for lo, hi in ((0.006, 300.0), (1.0, 1.5), (3.0, 7.0)):
        ticks = log_ticks(lo, hi)
        assert 1 <= len(ticks) <= 6 and ticks == sorted(ticks)
    with pytest.raises(ValueError):
        log_ticks(0.0, 10.0)
