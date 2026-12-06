"""Stage 5: Photo Finish — white balance, highlight roll-off, chroma denoising, gamma."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from ..io_layer.image_io import linear_to_srgb
from .attenuation import far_depth_weight


def _soft_contrast(img: np.ndarray, strength: float) -> np.ndarray:
    """Monotone S-curve with fixed black/white endpoints and protected extremes."""
    x = np.clip(img, 0.0, 1.0)
    # Derivative is >= 0.5 at strength=1, so no tone reversals or clipping.
    return x + float(np.clip(strength, 0.0, 1.0)) * x * (1.0 - x) * (x - 0.5)


def _far_chroma_suppress(srgb: np.ndarray, depth: np.ndarray, strength: float, start: float) -> np.ndarray:
    """Attenuate distant chroma and positive red residuals at fixed Y luminance."""
    if depth.shape != srgb.shape[:2]:
        raise ValueError("depth must match image height and width")
    weight = (float(np.clip(strength, 0.0, 1.0)) * far_depth_weight(depth, start))[:, :, None]
    ycc = cv2.cvtColor(srgb.astype(np.float32), cv2.COLOR_RGB2YCrCb)
    chroma = ycc[:, :, 1:] - 0.5
    # Reduce both chroma noise axes; further damp positive Cr (red/magenta)
    # while leaving negative Cr ocean cyan direction intact.
    chroma *= 1.0 - weight
    chroma[:, :, 0] *= 1.0 - weight[:, :, 0] * (chroma[:, :, 0] > 0.0)
    ycc[:, :, 1:] = chroma + 0.5
    cleaned = np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0.0, 1.0)
    # Avoid even color-conversion roundoff on unprotected foreground pixels.
    return np.where(weight > 0.0, cleaned, srgb)


def _sample_flat(arr: np.ndarray, max_samples: int = 120_000) -> np.ndarray:
    flat = arr.reshape(-1)
    if flat.size <= max_samples:
        return flat
    step = max(1, flat.size // max_samples)
    return flat[::step]


def _trimmed_mean(channel: np.ndarray, low_pct: float = 5.0, high_pct: float = 95.0) -> float:
    sample = _sample_flat(channel)
    lo, hi = np.percentile(sample, [low_pct, high_pct])
    mask = (sample >= lo) & (sample <= hi)
    if np.any(mask):
        return float(sample[mask].mean())
    return float(sample.mean())


def _apply_highlight_rolloff(img: np.ndarray, knee: float = 0.95) -> np.ndarray:
    """Smooth Reinhard-style shoulder compression above `knee` to prevent harsh clipping."""
    x = np.maximum(img, 0.0)
    if knee <= 0.0 or knee >= 1.0:
        return np.clip(x, 0.0, 1.0)
    above = x > knee
    if not np.any(above):
        return x
    headroom = 1.0 - knee
    excess = x[above] - knee
    out = x.copy()
    out[above] = knee + headroom * (excess / (excess + headroom))
    return np.clip(out, 0.0, 1.0)


def _chroma_denoise_srgb(img_u8: np.ndarray, strength: float) -> np.ndarray:
    """Suppress far-field Red/Magenta chroma noise while preserving luminance sharpness."""
    if strength <= 0.0:
        return img_u8
    ycrcb = cv2.cvtColor(img_u8, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    h, w = y.shape
    sigma_color = float(strength * 6.0)
    if max(h, w) > 640:
        # Chroma is perceptually low-frequency; half-res bilateral filtering preserves
        # full-res Y sharpness while cutting latency ~4x for real-time previews.
        half_w, half_h = max(1, w // 2), max(1, h // 2)
        d = max(5, int(round(strength * 0.6)) * 2 + 1)
        sigma_space = float(strength * 1.25)
        cr_s = cv2.resize(cr, (half_w, half_h), interpolation=cv2.INTER_AREA)
        cb_s = cv2.resize(cb, (half_w, half_h), interpolation=cv2.INTER_AREA)
        cr_s = cv2.bilateralFilter(cr_s, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
        cb_s = cv2.bilateralFilter(cb_s, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
        cr_clean = cv2.resize(cr_s, (w, h), interpolation=cv2.INTER_LINEAR)
        cb_clean = cv2.resize(cb_s, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        d = max(5, int(round(strength)) * 2 + 1)
        sigma_space = float(strength * 2.5)
        cr_clean = cv2.bilateralFilter(cr, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
        cb_clean = cv2.bilateralFilter(cb, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    merged = cv2.merge([y, cr_clean, cb_clean])
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2RGB)


def photo_finish(
    recovered_linear: np.ndarray,
    wb_mode: Literal["gray_world", "percentile", "none"] = "gray_world",
    wb_percentile_low: float = 0.5,
    wb_percentile_high: float = 99.5,
    black_point_pct: float = 0.5,
    color_matrix: np.ndarray | None = None,
    camera_matrix_weight: float = 0.35,
    highlight_rolloff: float = 0.95,
    chroma_denoise_strength: float = 6.0,
    gamma: float = 2.2,
    depth: np.ndarray | None = None,
    far_desat_strength: float = 0.0,
    far_desat_start_frac: float = 0.65,
    contrast_strength: float = 0.0,
) -> np.ndarray:
    """Convert recovered linear float32 scene J_c into display-ready uint8 RGB."""
    img = np.maximum(recovered_linear.astype(np.float32, copy=True), 0.0)

    def _apply_damped_matrix(arr: np.ndarray) -> np.ndarray:
        if color_matrix is None or camera_matrix_weight <= 0.0:
            return arr
        w = float(np.clip(camera_matrix_weight, 0.0, 1.0))
        mat = (1.0 - w) * np.eye(3, dtype=np.float32) + w * color_matrix.astype(np.float32)
        return np.maximum(np.tensordot(arr, mat.T, axes=([2], [0])), 0.0)

    if wb_mode == "gray_world":
        # Trimmed Gray World balancing in linear light
        means = np.array([max(_trimmed_mean(img[:, :, c]), 1e-6) for c in range(3)], dtype=np.float32)
        target = float(np.mean(means))
        scales = target / means
        # Prevent extreme single-channel runaway (e.g. if Red was near-zero)
        scales = np.clip(scales, 0.25, 4.0)
        img *= scales[None, None, :]

        # Neutral (common) black-point anchor preserves shadow color balance without magenta shift
        if black_point_pct > 0.0:
            bps = [float(np.percentile(_sample_flat(img[:, :, c]), black_point_pct)) for c in range(3)]
            common_bp = min(bps) * 0.85
            if common_bp > 0.0:
                img = np.maximum(img - common_bp, 0.0)

        # Apply damped camera -> linear sRGB matrix AFTER R/G/B balance is restored
        img = _apply_damped_matrix(img)

        # Exposure normalize using 99th percentile luminance -> 0.88
        lum = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
        p_hi = max(float(np.percentile(_sample_flat(lum), 99.0)), 1e-5)
        img = img * (0.88 / p_hi)
    elif wb_mode == "percentile":
        for c in range(3):
            lo, hi = np.percentile(_sample_flat(img[:, :, c]), [wb_percentile_low, wb_percentile_high])
            span = max(float(hi - lo), 1e-5)
            img[:, :, c] = np.maximum((img[:, :, c] - lo) / span, 0.0)
        img = _apply_damped_matrix(img)
    else:
        img = _apply_damped_matrix(img)
        p_hi = max(float(np.percentile(_sample_flat(img), 99.5)), 1e-5)
        img = img / p_hi

    img = _apply_highlight_rolloff(img, knee=highlight_rolloff)
    srgb = linear_to_srgb(img, gamma=gamma)
    if contrast_strength > 0.0:
        srgb = _soft_contrast(srgb, contrast_strength)
    if depth is not None and far_desat_strength > 0.0:
        srgb = _far_chroma_suppress(srgb, depth, far_desat_strength, far_desat_start_frac)
    out_u8 = np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    if chroma_denoise_strength > 0.0:
        out_u8 = _chroma_denoise_srgb(out_u8, strength=chroma_denoise_strength)

    return out_u8
