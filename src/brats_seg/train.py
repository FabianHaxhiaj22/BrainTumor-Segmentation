"""Train a 3D segmentation model (SegResNet by default, or DynUNet / UNet) on WT/TC/ET.

Usage::

    uv run --no-sync python -m brats_seg.train --config configs/segresnet_baseline.yaml
    # smoke test: 2 epochs on a few cases
    uv run --no-sync python -m brats_seg.train --config configs/segresnet_baseline.yaml \\
        --set run_name=smoke train.epochs=2 train.val_every=1 \\
        data.max_train_cases=8 data.max_val_cases=2
    # resume an interrupted run from checkpoints/<run_name>/last.pt
    uv run --no-sync python -m brats_seg.train --config ... --resume

Outputs: ``checkpoints/<run_name>/{last,best}.pt`` and ``outputs/runs/<run_name>/`` with
``config.yaml`` and ``log.csv`` (one row per epoch). Both folders are git-ignored.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
from monai.data import DataLoader
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss, TverskyLoss
from monai.metrics import DiceMetric
from monai.networks.nets import DynUNet, SegResNet, UNet
from monai.utils import set_determinism
from torch.utils.data import Subset

from brats_seg.config import Config, ModelConfig, load_config, save_config
from brats_seg.datasets import build_datasets
from brats_seg.labels import REGIONS
from brats_seg.sources import CHANNELS

LOG_FIELDS = [
    "epoch",
    "train_loss",
    "lr",
    *(f"val_dice_{r.lower()}" for r in REGIONS),
    "val_dice_mean",
    "epoch_seconds",
    "peak_gpu_gb",
]


def build_model(cfg: ModelConfig) -> torch.nn.Module:
    """4 MRI channels in, 3 region logits (WT, TC, ET) out."""
    in_ch, out_ch = len(CHANNELS), len(REGIONS)
    if cfg.name == "segresnet":
        return SegResNet(
            spatial_dims=3,
            in_channels=in_ch,
            out_channels=out_ch,
            init_filters=cfg.init_filters,
            dropout_prob=cfg.dropout,
            blocks_down=tuple(cfg.blocks_down),
            blocks_up=tuple(cfg.blocks_up),
        )
    if cfg.name == "dynunet":
        # nnU-Net-style 3D U-Net: two 3x3x3 convs per level, instance norm, LeakyReLU; the
        # first level stays at full resolution, then each level halves it.
        n = len(cfg.filters)
        strides = [1] + [2] * (n - 1)
        return DynUNet(
            spatial_dims=3,
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=[3] * n,
            strides=strides,
            upsample_kernel_size=strides[1:],
            filters=list(cfg.filters),
            dropout=cfg.dropout or None,
            norm_name="instance",
            deep_supervision=cfg.deep_supervision,
            deep_supr_num=cfg.deep_supr_num,
            res_block=False,
        )
    if cfg.name == "unet":
        return UNet(
            spatial_dims=3,
            in_channels=in_ch,
            out_channels=out_ch,
            channels=tuple(cfg.channels),
            strides=tuple(cfg.strides),
            num_res_units=cfg.num_res_units,
            dropout=cfg.dropout,
            norm="instance",
        )
    raise ValueError(f"Unknown model {cfg.name!r}; use 'segresnet', 'dynunet' or 'unet'")


class DiceBCELoss(torch.nn.Module):
    """Soft Dice (sigmoid) + binary cross-entropy, both per channel.

    The three regions overlap (ET in TC in WT), so this is three binary problems, not one
    softmax. MONAI's ``DiceCELoss`` can't be used here: for multi-channel input it applies
    softmax cross-entropy across channels even with ``sigmoid=True`` (BCE only for 1 channel).

    ``region_weights`` weight the WT, TC and ET terms (a weighted mean, so ``[1, 1, 1]`` is the
    plain mean). ``lambda_tversky_et`` adds a Tversky loss on ET alone; with ``beta > 0.5`` it
    costs more to miss ET voxels than to add false ones.
    """

    def __init__(
        self,
        lambda_dice: float = 1.0,
        lambda_bce: float = 1.0,
        region_weights: list[float] | None = None,
        lambda_tversky_et: float = 0.0,
        tversky_beta: float = 0.7,
    ) -> None:
        super().__init__()
        weights = torch.tensor(region_weights or [1.0] * len(REGIONS), dtype=torch.float32)
        if weights.numel() != len(REGIONS) or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError(f"region_weights needs {len(REGIONS)} weights >= 0, got {weights}")
        self.register_buffer("weights", weights / weights.sum())
        self.dice = DiceLoss(sigmoid=True, reduction="none")
        self.tversky = TverskyLoss(sigmoid=True, alpha=1.0 - tversky_beta, beta=tversky_beta)
        self.lambda_dice, self.lambda_bce = lambda_dice, lambda_bce
        self.lambda_tversky_et = lambda_tversky_et

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.to(logits.dtype)
        spatial = tuple(range(2, logits.ndim))
        dice = self.dice(logits, target).reshape(logits.shape[:2]).mean(0)  # per region
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        bce = bce.mean(dim=spatial).mean(0)  # per region
        w = self.weights.to(logits.dtype)
        loss = self.lambda_dice * (w * dice).sum() + self.lambda_bce * (w * bce).sum()
        if self.lambda_tversky_et:
            et = REGIONS.index("ET")
            loss = loss + self.lambda_tversky_et * self.tversky(
                logits[:, et : et + 1], target[:, et : et + 1]
            )
        return loss


def build_loss(cfg: Config) -> DiceBCELoss:
    o = cfg.optim
    return DiceBCELoss(
        lambda_dice=o.lambda_dice,
        lambda_bce=o.lambda_bce,
        region_weights=list(o.region_weights),
        lambda_tversky_et=o.lambda_tversky_et,
        tversky_beta=o.tversky_beta,
    )


def supervised_loss(
    loss_fn: torch.nn.Module, output: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Loss for a plain output, or for DynUNet's deep-supervision stack ``(B, heads, C, ...)``.

    MONAI resizes every head to full size; head ``i`` gets weight ``0.5**i`` (normalized), as in
    nnU-Net, so the full-resolution output counts most.
    """
    if output.ndim == target.ndim:
        return loss_fn(output, target)
    weights = [0.5**i for i in range(output.shape[1])]
    total = sum(w * loss_fn(output[:, i], target) for i, w in enumerate(weights))
    return total / sum(weights)


def _limit(dataset, n: int | None):
    return dataset if n is None or n >= len(dataset) else Subset(dataset, range(n))


@torch.no_grad()
def sliding_window_logits(
    model: torch.nn.Module, image: torch.Tensor, cfg: Config, device: torch.device
) -> torch.Tensor:
    """Whole-volume logits (B, 3, *spatial) from patch-sized windows with Gaussian blending."""
    use_amp = cfg.train.amp and device.type == "cuda"
    with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
        logits = sliding_window_inference(
            image.to(device),
            roi_size=tuple(cfg.data.patch_size),
            sw_batch_size=cfg.val.sw_batch_size,
            predictor=model,
            overlap=cfg.val.overlap,
            mode="gaussian",
        )
    return logits.float()  # type: ignore[union-attr]


@torch.no_grad()
def validate(
    model: torch.nn.Module, loader: DataLoader, cfg: Config, device: torch.device
) -> list[float]:
    """Sliding-window inference on whole volumes; mean Dice per region (WT, TC, ET).

    An empty ground-truth region scores 1 if the prediction is also empty, else 0
    (the BraTS convention, ``ignore_empty=False``).
    """
    model.eval()
    metric = DiceMetric(include_background=True, reduction="mean_batch", ignore_empty=False)
    for batch in loader:
        label = batch["label"].to(device)
        logits = sliding_window_logits(model, batch["image"], cfg, device)
        pred = (torch.sigmoid(logits) > cfg.val.threshold).float()
        metric(y_pred=pred, y=label)
    scores = metric.aggregate()
    return [float(s) for s in scores]  # type: ignore[union-attr]


def _append_log(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def train(cfg: Config, resume: bool = False) -> dict:
    """Run training; return a summary with the best validation Dice and file paths."""
    set_determinism(seed=cfg.seed)
    if not cfg.deterministic:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.train.amp and device.type == "cuda"

    ckpt_dir, log_dir = cfg.checkpoint_dir, cfg.log_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, log_dir / "config.yaml")
    log_path = log_dir / "log.csv"

    datasets = build_datasets(
        cfg.data.source,
        Path(cfg.data.root),
        Path(cfg.data.split),
        patch_size=cfg.data.patch_size,
        spacing=cfg.data.spacing,
        cache_dir=Path(cfg.data.cache_dir) if cfg.data.cache_dir else None,
        sampling=cfg.data.sampling,
        label_ratios=cfg.data.label_ratios,
    )
    train_ds = _limit(datasets["train"], cfg.data.max_train_cases)
    val_ds = _limit(datasets["val"], cfg.data.max_val_cases)
    # Training workers persist across epochs. Validation workers don't: kept alive they would
    # hold their RAM through every training epoch (8 + 8 persistent workers used ~17 GB).
    # Whole validation volumes are not pinned: pinned copies of each prefetched volume add up.
    workers = cfg.data.num_workers
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=cfg.data.val_num_workers
    )

    model = build_model(cfg.model).to(device)
    loss_fn = build_loss(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    start_epoch, best = 1, -1.0
    if resume and (ckpt_dir / "last.pt").is_file():
        state = torch.load(ckpt_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best = state["epoch"] + 1, state["best_dice"]
        print(f"Resumed from epoch {state['epoch']} (best mean Dice {best:.4f})")
    elif log_path.exists():
        log_path.unlink()  # fresh run: start a new log

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"{cfg.model.name}: {n_params / 1e6:.1f} M params | device {device} | AMP {use_amp} | "
        f"train {len(train_ds)} / val {len(val_ds)} cases"
    )

    for epoch in range(start_epoch, cfg.train.epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0, total, steps = time.perf_counter(), 0.0, 0
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = supervised_loss(loss_fn, model(image), label)
            scaler.scale(loss).backward()
            if cfg.train.grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
            steps += 1
            if cfg.train.steps_per_epoch and steps >= cfg.train.steps_per_epoch:
                break
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        train_loss = total / max(steps, 1)
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"Training loss is {train_loss} at epoch {epoch}")

        row: dict = {"epoch": epoch, "train_loss": round(train_loss, 5), "lr": f"{lr:.3e}"}
        is_val_epoch = epoch % cfg.train.val_every == 0 or epoch == cfg.train.epochs
        if is_val_epoch and len(val_ds) > 0:
            dice = validate(model, val_loader, cfg, device)
            mean = sum(dice) / len(dice)
            row.update(
                {f"val_dice_{r.lower()}": round(d, 4) for r, d in zip(REGIONS, dice, strict=True)}
            )
            row["val_dice_mean"] = round(mean, 4)
            if mean > best:
                best = mean
                torch.save(
                    _state(model, optimizer, scheduler, scaler, epoch, best, cfg),
                    ckpt_dir / "best.pt",
                )
        row["epoch_seconds"] = round(time.perf_counter() - t0, 1)
        if device.type == "cuda":
            row["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated(device) / 1024**3, 2)
        torch.save(
            _state(model, optimizer, scheduler, scaler, epoch, best, cfg), ckpt_dir / "last.pt"
        )
        _append_log(log_path, row)
        print(" | ".join(f"{k} {v}" for k, v in row.items()))

    return {"best_dice": best, "checkpoint_dir": ckpt_dir, "log": log_path}


def _state(model, optimizer, scheduler, scaler, epoch: int, best: float, cfg: Config) -> dict:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best_dice": best,
        "config": cfg.to_dict(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the WT/TC/ET segmentation baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/segresnet_baseline.yaml"))
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE", help="override, e.g. train.epochs=2"
    )
    parser.add_argument("--resume", action="store_true", help="continue from last.pt")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    result = train(cfg, resume=args.resume)
    print(f"Done. Best mean val Dice {result['best_dice']:.4f}. Log: {result['log']}")


if __name__ == "__main__":
    main()
