"""Model, loss, validation and an end-to-end training run on tiny synthetic volumes (CPU)."""

import csv
from pathlib import Path

import pytest
import torch

from brats_seg.config import load_config
from brats_seg.sources import msd_datalist
from brats_seg.split import make_split, save_split
from brats_seg.train import LOG_FIELDS, build_loss, build_model, main, train

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "segresnet_baseline.yaml"


@pytest.mark.parametrize(
    "overrides",
    [
        ["model.name=segresnet", "model.init_filters=8"],
        ["model.name=unet", "model.channels=[4, 8, 16]", "model.strides=[2, 2]"],
    ],
)
def test_model_shapes(overrides) -> None:
    cfg = load_config(None, overrides)
    model = build_model(cfg.model).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 4, 16, 16, 16))
    assert out.shape == (1, 3, 16, 16, 16)


def test_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        build_model(load_config(None, ["model.name=vit"]).model)


def test_loss_prefers_correct_prediction() -> None:
    loss_fn = build_loss(load_config())
    target = torch.zeros(1, 3, 8, 8, 8)
    target[:, :, 2:6, 2:6, 2:6] = 1
    good = loss_fn(target * 20 - 10, target)
    bad = loss_fn(10 - target * 20, target)
    assert good < 0.1 < bad


@pytest.fixture
def tiny_cfg(msd_root: Path, tmp_path: Path):
    ids = [i["id"] for i in msd_datalist(msd_root)]
    split = tmp_path / "split.json"
    save_split(make_split(ids, val_fraction=0.34, test_fraction=0.34, seed=0), split)
    overrides = [
        f"data.root={msd_root.as_posix()}",
        f"data.split={split.as_posix()}",
        "data.patch_size=[16, 16, 16]",
        "data.num_workers=0",
        "model.init_filters=8",
        "train.epochs=2",
        "train.val_every=1",
        "val.sw_batch_size=1",
        f"output.checkpoint_dir={(tmp_path / 'ckpt').as_posix()}",
        f"output.log_dir={(tmp_path / 'runs').as_posix()}",
        "run_name=tiny",
    ]
    return overrides


def _read_log(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_end_to_end_training(tiny_cfg, tmp_path: Path) -> None:
    cfg = load_config(CONFIG, tiny_cfg)
    result = train(cfg)

    ckpt = tmp_path / "ckpt" / "tiny"
    assert (ckpt / "last.pt").is_file() and (ckpt / "best.pt").is_file()
    assert (tmp_path / "runs" / "tiny" / "config.yaml").is_file()
    rows = _read_log(result["log"])
    assert list(rows[0]) == LOG_FIELDS
    assert [r["epoch"] for r in rows] == ["1", "2"]
    for row in rows:
        assert float(row["train_loss"]) > 0
        dice = [float(row[f"val_dice_{r}"]) for r in ("wt", "tc", "et")]
        assert all(0.0 <= d <= 1.0 for d in dice)
    assert 0.0 <= result["best_dice"] <= 1.0

    state = torch.load(ckpt / "last.pt", weights_only=False)
    assert state["epoch"] == 2 and state["config"]["run_name"] == "tiny"


def test_resume_continues_the_log(tiny_cfg, tmp_path: Path) -> None:
    config = str(CONFIG)
    main(["--config", config, "--set", *tiny_cfg])
    main(["--config", config, "--set", *tiny_cfg, "train.epochs=3", "--resume"])
    rows = _read_log(tmp_path / "runs" / "tiny" / "log.csv")
    assert [r["epoch"] for r in rows] == ["1", "2", "3"]
