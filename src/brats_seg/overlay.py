"""Draw WT/TC/ET overlays on MRI slices with NumPy only (no matplotlib), for the demo."""

from __future__ import annotations

import numpy as np

# Overlay classes, innermost wins: 1 = edema / rest of WT, 2 = TC without ET, 3 = ET.
OVERLAY_COLORS = ["#2ca02c", "#ffd92f", "#d62728"]
OVERLAY_NAMES = ["WT (edema)", "TC (core, non-enhancing)", "ET (enhancing)"]
PLANES = ("axial", "coronal", "sagittal")


def regions_to_overlay(regions: np.ndarray) -> np.ndarray:
    """(3, *spatial) binary WT/TC/ET -> (*spatial) ints 0..3 for drawing nested regions."""
    overlay = np.zeros(regions.shape[1:], dtype=np.uint8)
    for value, channel in enumerate(np.asarray(regions) > 0.5, start=1):
        overlay[channel] = value
    return overlay


def to_display(image: np.ndarray, percentiles: tuple[float, float] = (0.5, 99.5)) -> np.ndarray:
    """(C, *spatial) float image -> uint8, windowed per channel over non-zero (brain) voxels.

    Background stays 0, so it renders black.
    """
    image = np.asarray(image, dtype=np.float32)
    out = np.zeros(image.shape, dtype=np.uint8)
    for c, channel in enumerate(image):
        brain = channel != 0
        if not brain.any():
            continue
        lo, hi = np.percentile(channel[brain], percentiles)
        scaled = (channel - lo) / max(float(hi - lo), 1e-6)
        out[c][brain] = (np.clip(scaled[brain], 0, 1) * 254 + 1).astype(np.uint8)
    return out


def _hex_to_rgb(color: str) -> np.ndarray:
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


def _axis(plane: str) -> int:
    """Array axis a plane cuts across in a (x, y, z) RAS volume."""
    axes = {"sagittal": 0, "coronal": 1, "axial": 2}
    if plane not in axes:
        raise ValueError(f"plane must be one of {PLANES}, not {plane!r}")
    return axes[plane]


def _take(volume: np.ndarray, plane: str, index: int) -> np.ndarray:
    return np.take(volume, index, axis=_axis(plane))


def plane_size(shape: tuple[int, ...], plane: str) -> int:
    """Number of slices along ``plane`` for a (x, y, z) RAS volume."""
    return shape[_axis(plane)]


def best_slice(overlay: np.ndarray, plane: str) -> int:
    """Slice index with the largest tumor area along ``plane``; the middle one if no tumor."""
    axis = _axis(plane)
    area = (overlay > 0).sum(axis=tuple(a for a in range(3) if a != axis))
    return int(area.argmax()) if area.any() else overlay.shape[axis] // 2


def render_slice(
    display: np.ndarray,
    overlay: np.ndarray | None,
    plane: str,
    index: int,
    *,
    alpha: float = 0.45,
    scale: int = 2,
) -> np.ndarray:
    """One slice of a uint8 (x, y, z) volume as an RGB image, regions blended on top.

    Volumes are RAS, so the slice is transposed and flipped to put anterior / superior up.
    Left-right follows the neurological convention: the patient's left is on the image's left.
    """
    index = int(np.clip(index, 0, plane_size(display.shape, plane) - 1))
    gray = np.flipud(_take(display, plane, index).T).astype(np.float32)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    if overlay is not None:
        classes = np.flipud(_take(overlay, plane, index).T)
        for value, color in enumerate(OVERLAY_COLORS, start=1):
            where = classes == value
            rgb[where] = (1 - alpha) * rgb[where] + alpha * _hex_to_rgb(color)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if scale > 1:
        rgb = rgb.repeat(scale, axis=0).repeat(scale, axis=1)
    return rgb
