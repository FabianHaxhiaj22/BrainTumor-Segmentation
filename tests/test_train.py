"""Model, loss, validation and an end-to-end training run on tiny synthetic volumes (CPU)."""

import csv
from pathlib import Path

import pytest
import torch

from brats_seg.config import load_config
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
