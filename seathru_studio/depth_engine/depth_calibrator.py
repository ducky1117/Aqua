"""Convert relative monocular disparity into calibrated metric-like range maps z(x)."""

from __future__ import annotations

import cv2
import numpy as np


def calibrate_range_map(
    raw_pred: np.ndarray,
    z_min: float = 1.5,
    z_max: float = 9.0,
    is_disparity: bool = True,
    p_low: float = 1.0,
    p_high: float = 99.0,
    smooth_sigma: float = 1.5,
) -> np.ndarray:
    """Map raw relative depth/disparity to a smooth pseudo-metric range map in [z_min, z_max].

    For disparity outputs (Depth Anything V2, MiDaS): larger values mean closer objects.
    We normalize robustly between [p_low, p_high] percentiles and invert cleanly into
    physical distance so that near objects map to z_min and far regions map to z_max.
    """
    pred = raw_pred.astype(np.float32, copy=True)
    if not 0.0 < z_min < z_max:
        raise ValueError("Range limits must satisfy 0 < z_min < z_max")
    if not 0.0 <= p_low < p_high <= 100.0:
        raise ValueError("Depth percentiles must satisfy 0 <= low < high <= 100")
    finite = np.isfinite(pred)
    if not np.any(finite):
        raise ValueError("Depth calibration requires finite predictions")
    pred[~finite] = np.median(pred[finite])
    lo, hi = np.percentile(pred[finite], [p_low, p_high])
    # Near-constant model output is uncertainty, not evidence of a far plane.
    if float(hi - lo) <= 1e-6 * max(float(np.max(np.abs(pred))), 1.0):
        return np.full_like(pred, (z_min + z_max) * 0.5)
    span = max(float(hi - lo), 1e-6)
    norm = np.clip((pred - lo) / span, 0.0, 1.0)

    if is_disparity:
        # Inverse-linear disparity mapping: avoids extreme spikes at near-zero disparity
        # while preserving realistic perspective depth compression.
        # d_norm in [0, 1] (1=closest, 0=farthest) -> z in [z_min, z_max]
        inv_min = 1.0 / z_max
        inv_max = 1.0 / z_min
        inv_z = inv_min + norm * (inv_max - inv_min)
        z = 1.0 / np.maximum(inv_z, 1e-6)
    else:
        z = z_min + norm * (z_max - z_min)

    if smooth_sigma > 0.0:
        # Edge-preserving bilateral filter keeps object depth boundaries crisp
        ksize = max(5, int(round(smooth_sigma * 4)) | 1)
        z = cv2.bilateralFilter(z.astype(np.float32), d=ksize, sigmaColor=0.35, sigmaSpace=smooth_sigma * 3.0)

    return np.clip(z, z_min, z_max).astype(np.float32)


def render_depth_colormap(depth: np.ndarray) -> np.ndarray:
    """Render a float range map into an RGB uint8 Inferno colormap (bright=near, dark=far)."""
    d_min, d_max = float(depth.min()), float(depth.max())
    norm = (depth - d_min) / max(d_max - d_min, 1e-6)
    # Invert so closer objects appear warmer/brighter
    vis_u8 = np.clip((1.0 - norm) * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(vis_u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
