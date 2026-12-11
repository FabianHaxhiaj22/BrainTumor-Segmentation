"""Segment a new case from four NIfTI sequences with exported weights (used by the demo).

The model sees exactly the evaluation preprocessing (RAS, 1 mm, brain crop, z-score) and the
same sliding-window inference as the test evaluation, so the demo reproduces those results.

Export the weights from a training checkpoint first (drops the optimizer state, ~19 MB)::

    uv run --no-sync python -m brats_seg.inference export \\
        --checkpoint checkpoints/segresnet_baseline_v2/best.pt --out outputs/space/model/model.pt
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from brats_seg.config import Config, config_from_dict
from brats_seg.labels import REGIONS
from brats_seg.sources import CHANNELS
from brats_seg.train import build_model, sliding_window_logits
from brats_seg.transforms import get_inference_transforms

# Input limits, sized for a 2-vCPU "CPU basic" Space. A BraTS volume is 240 x 240 x 155 at 1 mm.
MAX_INPUT_VOXELS = 256**3
MAX_BRAIN_EXTENT_MM = 240  # per axis, after resampling to 1 mm and cropping to the brain
MIN_ZERO_FRACTION = 0.3  # skull-stripped scans have a lot of exact-zero background
NIFTI_SUFFIXES = (".nii", ".nii.gz")


class InputError(ValueError):
    """The uploaded files can't be segmented; the message is shown to the user."""


@dataclass
class Segmentation:
    """Preprocessed image (C, x, y, z), predicted WT/TC/ET masks (3, x, y, z) and timings."""

    image: np.ndarray
    masks: np.ndarray
    spacing: tuple[float, float, float]
    seconds: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def volumes_ml(self) -> dict[str, float]:
        voxel_ml = float(np.prod(self.spacing)) / 1000.0
        masks = zip(REGIONS, self.masks, strict=True)
        return {r: float(np.count_nonzero(m)) * voxel_ml for r, m in masks}


def export_weights(checkpoint: Path, out: Path) -> Path:
    """Write model weights + the settings inference needs; loadable with ``weights_only=True``."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = config_from_dict(state["config"])
    payload = {
        "model": {
            k: (v.float() if v.is_floating_point() else v) for k, v in state["model"].items()
        },
        "config": {
            "model": asdict(cfg.model),
            "data": {"patch_size": list(cfg.data.patch_size), "spacing": list(cfg.data.spacing)},
            "val": asdict(cfg.val),
        },
        "meta": {
            "run_name": cfg.run_name,
            "epoch": int(state["epoch"]),
            "val_mean_dice": float(state["best_dice"]),
            "channels": list(CHANNELS),
            "regions": list(REGIONS),
        },
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    return out


def _suffix_ok(path: Path) -> bool:
    return path.name.lower().endswith(NIFTI_SUFFIXES)


def validate_inputs(paths: Sequence[str | Path | None]) -> list[str]:
    """Check the four files before the slow part; raise ``InputError`` or return warnings."""
    if len(paths) != len(CHANNELS) or any(p is None for p in paths):
        missing = [c for c, p in zip(CHANNELS, paths, strict=False) if p is None]
        raise InputError(f"Upload all four sequences ({', '.join(CHANNELS)}). Missing: {missing}")
    images = []
    for name, p in zip(CHANNELS, paths, strict=True):
        path = Path(p)  # type: ignore[arg-type]
        if not _suffix_ok(path):
            raise InputError(f"{name}: expected a .nii or .nii.gz file, got {path.name!r}")
        try:
            img = nib.load(str(path))
        except Exception as exc:  # nibabel raises several types for broken files
            raise InputError(f"{name}: could not read {path.name!r} as NIfTI ({exc})") from exc
        shape = img.shape if len(img.shape) == 3 else img.shape[:3]
        if len(img.shape) not in (3, 4) or (len(img.shape) == 4 and img.shape[3] != 1):
            raise InputError(f"{name}: expected one 3D volume, got shape {img.shape}")
        if int(np.prod(shape)) > MAX_INPUT_VOXELS:
            raise InputError(
                f"{name}: {shape} has more than {MAX_INPUT_VOXELS:,} voxels, too large for this "
                "CPU demo. Resample to about 1 mm first."
            )
        images.append((name, img, shape))

    ref_name, ref, ref_shape = images[0]
    for name, img, shape in images[1:]:
        if shape != ref_shape:
            raise InputError(
                f"{name} has shape {shape} but {ref_name} has {ref_shape}. The sequences must be "
                "co-registered to the same grid."
            )
        if not np.allclose(img.affine, ref.affine, atol=1e-2):
            raise InputError(
                f"{name} and {ref_name} have different affines (position or orientation). The "
                "sequences must be co-registered to the same grid."
            )

    warnings = []
    flair = np.asarray(ref.dataobj)
    if float((flair == 0).mean()) < MIN_ZERO_FRACTION:
        warnings.append(
            "FLAIR has little exact-zero background, so the scan may not be skull-stripped. "
            "The model was trained on skull-stripped BraTS-style scans; results may be poor."
        )
    return warnings


class Segmenter:
    """Load exported weights once; call with four sequence paths (FLAIR, T1, T1c, T2)."""

    def __init__(self, weights: Path, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        state = torch.load(weights, map_location=self.device, weights_only=True)
        self.cfg: Config = config_from_dict({**state["config"], "train": {"amp": False}})
        self.meta: dict = state.get("meta", {})
        self.model = build_model(self.cfg.model).to(self.device)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.transform = get_inference_transforms(self.cfg.data.spacing)

    def __call__(self, paths: Sequence[str | Path | None]) -> Segmentation:
        warnings = validate_inputs(paths)
        t0 = time.perf_counter()
        data = self.transform({"image": [str(p) for p in paths]})
        image = data["image"]
        spacing = tuple(float(s) for s in self.cfg.data.spacing)
        extent = [round(n * s) for n, s in zip(image.shape[1:], spacing, strict=True)]
        if max(extent) > MAX_BRAIN_EXTENT_MM:
            raise InputError(
                f"The non-zero region spans {extent} mm, more than {MAX_BRAIN_EXTENT_MM} mm on an "
                "axis. Upload skull-stripped scans of the head only."
            )
        t1 = time.perf_counter()
        logits = sliding_window_logits(self.model, image.as_tensor()[None], self.cfg, self.device)
        masks = (torch.sigmoid(logits[0]) > self.cfg.val.threshold).cpu().numpy()
        t2 = time.perf_counter()
        return Segmentation(
            image=image.as_tensor().cpu().numpy().astype(np.float32),
            masks=masks,
            spacing=spacing,  # type: ignore[arg-type]
            seconds={"preprocess": t1 - t0, "model": t2 - t1, "total": t2 - t0},
            warnings=warnings,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export weights or segment one case.")
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export", help="training checkpoint -> inference weights")
    exp.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/segresnet_baseline_v2/best.pt")
    )
    exp.add_argument("--out", type=Path, default=Path("outputs/space/model/model.pt"))
    seg = sub.add_parser("segment", help="print WT/TC/ET volumes for four NIfTI files")
    seg.add_argument("--weights", type=Path, default=Path("outputs/space/model/model.pt"))
    seg.add_argument("files", nargs=4, type=Path, metavar="FILE", help="FLAIR T1 T1c T2")
    args = parser.parse_args(argv)

    if args.command == "export":
        print(f"Wrote {export_weights(args.checkpoint, args.out)}")
        return
    result = Segmenter(args.weights)(args.files)
    vols = ", ".join(f"{r} {v:.1f} mL" for r, v in result.volumes_ml().items())
    print(f"{vols} | {result.seconds['total']:.1f} s on CPU")
    for w in result.warnings:
        print(f"Warning: {w}")


if __name__ == "__main__":
    main()
