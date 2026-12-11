"""Training configuration: typed dataclasses loaded from YAML, with ``key.sub=value`` overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    source: str = "msd"
    root: str = "data/raw"
    split: str = "splits/msd_task01_patients.json"
    patch_size: list[int] = field(default_factory=lambda: [128, 128, 128])
    spacing: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    batch_size: int = 1
    num_workers: int = 8
    # Validation loader workers. Each worker is a separate process (~0.75 GB RAM on Windows,
    # where it re-imports torch), so validation uses few and they exit after each validation.
    val_num_workers: int = 2
    cache_dir: str | None = None
    # Training patch sampling: "random" (any position) or "labels" (centred on a voxel of a
    # class drawn with `label_ratios` for [background, WT, TC, ET]).
    sampling: str = "random"
    label_ratios: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    # Limit the number of cases (smoke tests); None = all cases of the subset.
    max_train_cases: int | None = None
    max_val_cases: int | None = None


@dataclass
class ModelConfig:
    name: str = "segresnet"  # "segresnet", "dynunet" or "unet"
    init_filters: int = 16  # SegResNet width; UNet uses `channels`, DynUNet `filters`
    dropout: float = 0.2
    blocks_down: list[int] = field(default_factory=lambda: [1, 2, 2, 4])
    blocks_up: list[int] = field(default_factory=lambda: [1, 1, 1])
    channels: list[int] = field(default_factory=lambda: [16, 32, 64, 128, 256])
    strides: list[int] = field(default_factory=lambda: [2, 2, 2, 2])
    num_res_units: int = 2
    # DynUNet (nnU-Net-style 3D U-Net): channels per level, the first at full resolution.
    filters: list[int] = field(default_factory=lambda: [32, 64, 128, 256, 320, 320])
    deep_supervision: bool = False
    deep_supr_num: int = 2


@dataclass
class OptimConfig:
    lr: float = 2e-4
    weight_decay: float = 1e-5
    lambda_dice: float = 1.0
    lambda_bce: float = 1.0
    # Weight of each region (WT, TC, ET) in the Dice and BCE terms.
    region_weights: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    # Optional extra Tversky loss on ET only; beta > 0.5 penalizes missed ET voxels more.
    lambda_tversky_et: float = 0.0
    tversky_beta: float = 0.7


@dataclass
class TrainConfig:
    epochs: int = 200
    amp: bool = True
    val_every: int = 5
    grad_clip: float | None = 1.0
    # Steps per epoch; None = one pass over the training cases.
    steps_per_epoch: int | None = None


@dataclass
class ValConfig:
    sw_batch_size: int = 2
    overlap: float = 0.5
    threshold: float = 0.5


@dataclass
class OutputConfig:
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "outputs/runs"


@dataclass
class Config:
    run_name: str = "segresnet_baseline"
    seed: int = 42
    # True = cuDNN deterministic algorithms (bitwise repeatable, slower). False keeps the
    # seeds fixed but lets cuDNN pick the fastest kernels.
    deterministic: bool = False
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    val: ValConfig = field(default_factory=ValConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @property
    def checkpoint_dir(self) -> Path:
        return Path(self.output.checkpoint_dir) / self.run_name

    @property
    def log_dir(self) -> Path:
        return Path(self.output.log_dir) / self.run_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls: type, values: dict[str, Any], where: str = "") -> Any:
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise KeyError(f"Unknown config key(s) {sorted(unknown)} in {where or 'top level'}")
    kwargs = {}
    for name, value in values.items():
        default = getattr(cls(), name)
        if dataclasses.is_dataclass(default):
            kwargs[name] = _build(type(default), value or {}, f"{where}{name}.")
        else:
            kwargs[name] = value
    return cls(**kwargs)


def config_from_dict(values: dict[str, Any]) -> Config:
    return _build(Config, values)


def apply_overrides(values: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``a.b=value`` strings; values are parsed as YAML (``2``, ``null``, ``[1, 2]``)."""
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"Override {item!r} must look like key.sub=value")
        node = values
        *parents, leaf = key.strip().split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(raw)
    return values


def load_config(path: Path | None = None, overrides: list[str] | None = None) -> Config:
    values: dict[str, Any] = {}
    if path is not None:
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return config_from_dict(apply_overrides(values, overrides or []))


def save_config(config: Config, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(config.to_dict(), sort_keys=False)
    path.write_text(text, encoding="utf-8", newline="\n")
