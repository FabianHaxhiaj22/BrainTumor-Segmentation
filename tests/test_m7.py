"""M7 pieces on synthetic data: DynUNet, weighted loss, label sampling, disk cache,
post-processing tuned on validation, and the model comparison."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from monai.losses import DiceLoss

from brats_seg import compare, postprocess
from brats_seg.config import load_config
from brats_seg.datasets import build_datasets
from brats_seg.evaluate import evaluate
from brats_seg.labels import MSD_TASK01
from brats_seg.postprocess import PostProcess, nest_regions, region_dice_grid, remove_small
from brats_seg.sources import msd_datalist
from brats_seg.split import load_split
from brats_seg.train import DiceBCELoss, build_loss, build_model, supervised_loss, train
from brats_seg.transforms import Compactd, get_train_transforms

ROOT = Path(__file__).resolve().parents[1]
DYN = ["model.name=dynunet", "model.filters=[4, 8, 16]"]

# --- model and loss ----------------------------------------------------------------------


def test_dynunet_shapes_and_deep_supervision() -> None:
    model = build_model(load_config(None, DYN).model).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 4, 16, 16, 16)).shape == (1, 3, 16, 16, 16)
    deep = build_model(load_config(None, [*DYN, "model.deep_supervision=true",
                                          "model.deep_supr_num=1"]).model).train()  # fmt: skip
    out = deep(torch.randn(1, 4, 16, 16, 16))
    assert out.shape == (1, 2, 3, 16, 16, 16)  # main head + 1 deep-supervision head
    target = (torch.rand(1, 3, 16, 16, 16) > 0.5).float()
    loss_fn = build_loss(load_config())
    loss = supervised_loss(loss_fn, out, target)
    expected = (loss_fn(out[:, 0], target) + 0.5 * loss_fn(out[:, 1], target)) / 1.5
    assert torch.isclose(loss, expected)
    loss.backward()


def test_dynunet_config_matches_the_plan() -> None:
    cfg = load_config(ROOT / "configs" / "dynunet_baseline.yaml")
    assert cfg.model.name == "dynunet" and cfg.data.cache_dir == "data/cache"
    params = sum(p.numel() for p in build_model(cfg.model).parameters())
    assert round(params / 1e6, 1) == 31.2


def test_equal_region_weights_match_the_original_loss() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 8, 8, 8)
    target = (torch.rand(2, 3, 8, 8, 8) > 0.7).float()
    old = DiceLoss(sigmoid=True)(logits, target) + torch.nn.BCEWithLogitsLoss()(logits, target)
    assert torch.isclose(build_loss(load_config())(logits, target), old, atol=1e-6)


def test_region_weights_and_tversky_emphasize_et() -> None:
    target = torch.zeros(1, 3, 8, 8, 8)
    target[:, :, 2:6, 2:6, 2:6] = 1
    logits = target * 20 - 10
    logits[:, 2] = -10  # every ET voxel missed, WT and TC right
    plain = DiceBCELoss()(logits, target)
    weighted = DiceBCELoss(region_weights=[1, 1, 2])(logits, target)
    tversky = DiceBCELoss(lambda_tversky_et=1.0)(logits, target)
    assert weighted > plain and tversky > plain
    with pytest.raises(ValueError, match="region_weights"):
        DiceBCELoss(region_weights=[1, 1])


# --- sampling and cache ------------------------------------------------------------------


def test_label_sampling_centres_patches_on_et(msd_root: Path) -> None:
    item = msd_datalist(msd_root)[0]
    tf = get_train_transforms(MSD_TASK01, (8, 8, 8), sampling="labels",
                              label_ratios=[0, 0, 0, 1])  # fmt: skip
    for seed in range(5):
        tf.set_random_state(seed)
        out = tf(dict(item))
        out = out[0] if isinstance(out, list) else out
        assert out["label"].shape == (3, 8, 8, 8) and out["label"].dtype == torch.uint8
        assert out["label"][2].any(), "an ET-centred patch must contain ET"
        assert "crop_label" not in out
    with pytest.raises(ValueError, match="sampling"):
        get_train_transforms(MSD_TASK01, sampling="tumor")
    with pytest.raises(ValueError, match="label_ratios"):
        get_train_transforms(MSD_TASK01, sampling="labels", label_ratios=[1, 1])


def test_preprocessed_tensors_own_exact_storage() -> None:
    view = torch.arange(4 * 20 * 20 * 20, dtype=torch.float32).reshape(4, 20, 20, 20)[:, 2:9]
    out = Compactd(keys="image")({"image": view})["image"]
    assert torch.equal(out, view) and out.is_contiguous()
    assert out.untyped_storage().nbytes() == out.numel() * out.element_size()


def test_cache_is_keyed_by_the_pipeline(msd_root: Path, tiny_cfg, tmp_path: Path) -> None:
    split = Path(next(o.split("=", 1)[1] for o in tiny_cfg if o.startswith("data.split=")))
    cache = tmp_path / "cache"
    for sampling in ("random", "labels"):
        ds = build_datasets("msd", msd_root, split, patch_size=(16, 16, 16), cache_dir=cache,
                            sampling=sampling)["train"]  # fmt: skip
        ds[0]
    # One cached file per pipeline: the label-sampling run did not reuse the other's items.
    assert len(list((cache / "msd").glob("*.pt"))) == 2


def test_training_with_dynunet_labels_and_cache(tiny_cfg, tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "dynunet_baseline.yaml",
                      [*tiny_cfg, *DYN, "train.epochs=1", "model.deep_supervision=true",
                       "model.deep_supr_num=1", "data.sampling=labels",
                       "data.label_ratios=[1, 1, 1, 2]", "optim.region_weights=[1, 1, 2]",
                       f"data.cache_dir={(tmp_path / 'cache').as_posix()}"])  # fmt: skip
    result = train(cfg)
    assert 0.0 <= result["best_dice"] <= 1.0
    assert (tmp_path / "ckpt" / "tiny" / "best.pt").is_file()


# --- post-processing ---------------------------------------------------------------------


def test_remove_small_and_nesting() -> None:
    mask = np.zeros((10, 10, 10), dtype=bool)
    mask[1:4, 1:4, 1:4] = True  # 27 voxels
    mask[8, 8, 8] = True  # 1 voxel
    assert remove_small(mask, 2).sum() == 27
    assert remove_small(mask, 0).sum() == 28
    wt, tc, et = np.zeros((3, 4, 4, 4), dtype=bool)
    wt[:2] = True
    tc[1:3] = True
    et[2:] = True
    inter = nest_regions(np.stack([wt, tc, et]), "intersect")
    assert not (inter[1] & ~inter[0]).any() and not (inter[2] & ~inter[1]).any()
    union = nest_regions(np.stack([wt, tc, et]), "union")
    assert not (union[2] & ~union[1]).any() and not (union[1] & ~union[0]).any()
    with pytest.raises(ValueError, match="nest"):
        PostProcess(nest="both")


def test_region_dice_grid_matches_direct_masks() -> None:
    rng = np.random.default_rng(0)
    prob = rng.random((12, 12, 12))
    gt = rng.random((12, 12, 12)) > 0.6
    grid = region_dice_grid(prob, gt, thresholds=(0.4, 0.7), min_sizes=(0, 5))
    from brats_seg.evaluate import dice_score

    for i, t in enumerate((0.4, 0.7)):
        for j, m in enumerate((0, 5)):
            assert grid[i, j, 0] == pytest.approx(dice_score(remove_small(prob > t, m), gt))


def test_et_to_ncr_moves_small_et_into_tc(tmp_path: Path) -> None:
    probs = np.zeros((3, 10, 10, 10), dtype=np.float32)
    probs[:2, 2:8, 2:8, 2:8] = 0.9
    probs[2, 4:6, 4:6, 4:6] = 0.9  # 8 voxels of ET
    out = PostProcess(et_to_ncr=10).apply(probs)
    assert not out[2].any() and out[1, 4:6, 4:6, 4:6].all()
    assert PostProcess(et_to_ncr=8).apply(probs)[2].sum() == 8  # not below the cutoff
    # the grid sees the same rule: no true ET -> Dice 1 once the 8 voxels are relabelled
    grid = region_dice_grid(probs[2], np.zeros((10, 10, 10), bool), (0.5,), (0,), (0, 10))
    assert grid[0, 0].tolist() == [0.0, 1.0]
    saved = PostProcess(et_to_ncr=10).save(tmp_path / "p.json")
    assert PostProcess.load(saved).et_to_ncr == 10


def _write_probs(folder: Path, n: int = 4) -> None:
    """Cases where the true regions have probability 0.42 and a noise blob 0.9 sits outside."""
    for k in range(n):
        gt = np.zeros((3, 16, 16, 16), dtype=bool)
        gt[0, 3:12, 3:12, 3:12] = True
        gt[1, 5:10, 5:10, 5:10] = True
        gt[2, 6:9, 6:9, 6:9] = True
        probs = np.where(gt, 0.42, 0.05).astype(np.float32)
        probs[:, 14, 14, 14 - k % 2] = 0.9  # 1-voxel false positive in every region
        postprocess.save_probs(folder / f"BRATS_{k:03d}.npz", probs, gt, (1.0, 1.0, 1.0))


def test_tune_finds_threshold_and_min_size(tmp_path: Path) -> None:
    _write_probs(tmp_path / "probs")
    chosen, report = postprocess.tune(tmp_path / "probs")
    assert all(t <= 0.4 for t in chosen.thresholds)
    assert all(m >= 10 for m in chosen.min_size)
    assert report["tuned"]["dice_mean"] == pytest.approx(1.0)
    assert report["default"]["dice_mean"] < 0.1  # 0.42 < 0.5: nothing found by default
    assert report["cross_validated"]["dice_mean"] == pytest.approx(1.0)
    path = chosen.save(tmp_path / "pp.json", report=report)
    assert PostProcess.load(path) == chosen
    assert "| Mean |" in postprocess.report_markdown(chosen, report)


def test_evaluate_val_probs_tune_and_test_with_postprocess(tiny_cfg, tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "segresnet_baseline.yaml", [*tiny_cfg, "train.epochs=1"])
    train(cfg)
    ckpt = tmp_path / "ckpt" / "tiny" / "best.pt"
    eval_dir = tmp_path / "eval"
    with pytest.raises(ValueError, match="val"):
        evaluate(ckpt, subset="test", out_dir=eval_dir / "x", save_probabilities=True)

    evaluate(ckpt, subset="val", out_dir=eval_dir / "tiny" / "val", save_probabilities=True)
    val_ids = list(load_split(Path(cfg.data.split))["val"])
    saved = sorted(p.stem for p in (eval_dir / "tiny" / "val" / "probs").glob("*.npz"))
    assert saved == sorted(val_ids)

    postprocess.main(["tune", "--run", "tiny", "--eval-dir", str(eval_dir)])
    pp_file = eval_dir / "tiny" / "postprocess.json"
    assert json.loads(pp_file.read_text())["tuned_on"] == "val"

    result = evaluate(ckpt, subset="test", out_dir=eval_dir / "tiny" / "test_post",
                      postprocess=pp_file)  # fmt: skip
    assert result["postprocess"]["file"] == pp_file.as_posix()
    assert not list((eval_dir / "tiny" / "test_post").glob("probs"))


# --- comparison --------------------------------------------------------------------------


def _per_case(path: Path, dice_et: list[float], gt_et: list[float]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    fields = ["id"] + [f"{m}_{r}" for r in ("wt", "tc", "et")
                       for m in ("dice", "hd95", "gt_ml", "pred_ml")] + ["dice_mean"]  # fmt: skip
    with (path / "per_case.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, (d, v) in enumerate(zip(dice_et, gt_et, strict=True)):
            row = {k: 1.0 for k in fields[1:]}
            row.update(id=f"BRATS_{i:03d}", dice_et=d, gt_ml_et=v, gt_ml_tc=v * 2,
                       dice_mean=(2 + d) / 3)  # fmt: skip
            w.writerow(row)
    return path


def test_compare_tables_and_paired_differences(tmp_path: Path) -> None:
    gt_et = [1.0, 3.0, 8.0, 20.0, 30.0]
    a = _per_case(tmp_path / "a" / "test", [0.0, 0.5, 0.8, 0.9, 0.9], gt_et)
    _per_case(tmp_path / "b" / "test", [0.4, 0.7, 0.8, 0.9, 0.9], gt_et)
    entries = [(n, compare.read_rows(compare.resolve(n, "test", tmp_path))) for n in "ab"]
    text = compare.compare(entries)
    assert "| 0 < ET < 5 mL | 2 | 0.250 | 0.550 |" in text
    assert "- a: 1 / 2" in text and "- b: 2 / 2" in text
    assert "| b | +0.000" in text and "+0.300" in text  # small-ET paired difference
    assert compare.resolve(str(a), "test") == a / "per_case.csv"
    m, lo, hi = compare.bootstrap_ci(np.full(10, 0.2))
    assert m == pytest.approx(0.2) and lo == pytest.approx(0.2) and hi == pytest.approx(0.2)
    _per_case(tmp_path / "c" / "test", [0.1] * 4, gt_et[:4])
    with pytest.raises(ValueError, match="different cases"):
        compare.compare([entries[0], ("c", compare.read_rows(tmp_path / "c/test/per_case.csv"))])
    with pytest.raises(FileNotFoundError):
        compare.resolve("missing", "test", tmp_path)
