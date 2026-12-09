"""Architecture figure, drawn from a small synthetic config."""

from pathlib import Path

import pytest

from brats_seg.architecture import describe, plot_architecture
from brats_seg.config import load_config


def test_describe_follows_the_config() -> None:
    cfg = load_config(None, ["model.init_filters=8", "data.patch_size=[32, 32, 32]",
                             "model.blocks_down=[1, 2, 2]", "model.blocks_up=[1, 1]"])  # fmt: skip
    encoder, decoder, params = describe(cfg)
    assert [(lv.channels, lv.size, lv.blocks) for lv in encoder] == [(8, 32, 1), (16, 16, 2),
                                                                    (32, 8, 2)]  # fmt: skip
    assert [(lv.channels, lv.size) for lv in decoder] == [(8, 32), (16, 16)]
    assert params > 0


def test_baseline_config_has_4_7_m_parameters() -> None:
    cfg = load_config(Path(__file__).parents[1] / "configs" / "segresnet_baseline.yaml", [])
    encoder, _, params = describe(cfg)
    assert [lv.channels for lv in encoder] == [16, 32, 64, 128]
    assert round(params / 1e6, 1) == 4.7


def test_plot_architecture_writes_png(tmp_path: Path) -> None:
    cfg = load_config(None, ["model.init_filters=8", "data.patch_size=[32, 32, 32]"])
    out = plot_architecture(cfg, tmp_path / "arch.png")
    assert out.read_bytes()[:4] == b"\x89PNG"


def test_only_segresnet_is_drawn() -> None:
    with pytest.raises(ValueError, match="SegResNet"):
        describe(load_config(None, ["model.name=unet"]))
