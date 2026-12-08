from pathlib import Path

import pytest

from brats_seg.config import Config, apply_overrides, load_config, save_config

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "configs" / "segresnet_baseline.yaml"


def test_committed_baseline_config_loads() -> None:
    cfg = load_config(BASELINE)
    assert cfg.model.name == "segresnet"
    assert cfg.data.patch_size == [128, 128, 128]
    assert cfg.train.amp is True
    assert cfg.seed == 42
    assert cfg.checkpoint_dir == Path("checkpoints") / cfg.run_name


def test_overrides_are_parsed_as_yaml() -> None:
    cfg = load_config(
        BASELINE,
        ["train.epochs=2", "data.max_train_cases=8", "data.cache_dir=null", "run_name=smoke"],
    )
    assert cfg.train.epochs == 2
    assert cfg.data.max_train_cases == 8
    assert cfg.data.cache_dir is None
    assert cfg.run_name == "smoke"


def test_unknown_keys_fail() -> None:
    with pytest.raises(KeyError, match="epochz"):
        load_config(BASELINE, ["train.epochz=2"])
    with pytest.raises(ValueError, match=r"key\.sub=value"):
        apply_overrides({}, ["no-equals-sign"])


def test_defaults_without_file() -> None:
    assert load_config() == Config()


def test_save_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(BASELINE, ["optim.lr=0.001"])
    save_config(cfg, tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml") == cfg
