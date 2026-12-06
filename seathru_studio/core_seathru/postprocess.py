"""Stage 5: Photo Finish — white balance, highlight roll-off, chroma denoising, gamma."""

from __future__ import annotations

from typing import Literal
from dataclasses import dataclass

import cv2
import numpy as np

from ..io_layer.image_io import linear_to_srgb
from .attenuation import far_depth_weight
from .illuminant import guided_filter


@dataclass
class ToneStats:
    """Linear-light Gray World scales, luminance pedestal and exposure anchor."""

    wb_scales: np.ndarray
    bp_y: float
    p_hi: float

    @staticmethod
    def interpolate(start: "ToneStats", end: "ToneStats", t: float) -> "ToneStats":
        t = float(np.clip(t, 0.0, 1.0))
        return ToneStats((1 - t) * start.wb_scales + t * end.wb_scales,
                         (1 - t) * start.bp_y + t * end.bp_y,
                         (1 - t) * start.p_hi + t * end.p_hi)


def estimate_tone_stats(recovered_linear: np.ndarray, black_point_pct: float = 0.5,
                        water_mask: np.ndarray | None = None,
                        color_matrix: np.ndarray | None = None,
                        camera_matrix_weight: float = 0.35,
                        wb_scale_limits: tuple[float, float] = (0.25, 4.0)) -> ToneStats:
    """Estimate the same Gray World statistics as photo_finish, without rendering."""
    img = np.maximum(recovered_linear.astype(np.float32, copy=True), 0.0)
    subject = None
    if water_mask is not None:
        if water_mask.shape != img.shape[:2]:
            raise ValueError("water_mask must match image height and width")
        candidate = _sample_flat(water_mask) < 0.5
        if np.count_nonzero(candidate) >= 0.15 * candidate.size:
            subject = candidate
    means = []
    for c in range(3):
        sample = _sample_flat(img[:, :, c])
        means.append(max(_trimmed_mean(sample if subject is None else sample[subject]), 1e-6))
    means = np.array(means, dtype=np.float32)
    scales = np.clip(float(np.mean(means)) / means, *wb_scale_limits)
    img *= scales[None, None, :]
    if color_matrix is not None and camera_matrix_weight > 0:
        w = float(np.clip(camera_matrix_weight, 0.0, 1.0))
        mat = (1 - w) * np.eye(3, dtype=np.float32) + w * color_matrix.astype(np.float32)
        img = np.maximum(np.tensordot(img, mat.T, axes=([2], [0])), 0.0)
    lum = img @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    sample = _sample_flat(lum)
    bp = float(np.percentile(sample if subject is None else sample[subject], black_point_pct)) * 0.85 if black_point_pct > 0 else 0.0
    lum = np.maximum(lum - bp, 0.0)
    return ToneStats(scales, bp, max(float(np.percentile(_sample_flat(lum), 99.0)), 1e-5))


def _soft_contrast(img: np.ndarray, strength: float) -> np.ndarray:
    """Monotone S-curve with fixed black/white endpoints and protected extremes."""
    x = np.clip(img, 0.0, 1.0)
    # Derivative remains >= 0.1 even at full strength.
    return x + 1.8 * float(np.clip(strength, 0.0, 1.0)) * x * (1.0 - x) * (x - 0.5)


def _far_chroma_suppress(srgb: np.ndarray, depth: np.ndarray, strength: float, start: float) -> np.ndarray:
    """Attenuate distant chroma and positive red residuals at fixed Y luminance."""
    if depth.shape != srgb.shape[:2]:
        raise ValueError("depth must match image height and width")
    weight = (float(np.clip(strength, 0.0, 1.0)) * far_depth_weight(depth, start))[:, :, None]
    y = 0.299 * srgb[:, :, 0] + 0.587 * srgb[:, :, 1] + 0.114 * srgb[:, :, 2]
    # Analytic YCrCb update avoids two full-frame color conversions. Only Cr moves.
    delta = np.maximum(0.713 * (srgb[:, :, 0] - y), 0.0) * weight[:, :, 0]
    cleaned = srgb.copy()
    cleaned[:, :, 0] -= 1.403 * delta
    cleaned[:, :, 1] += 0.714 * delta
    return np.clip(cleaned, 0.0, 1.0)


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


def _fast_guided_chroma(guide_y: np.ndarray, src_crcb: np.ndarray, radius: int, eps: float = 1e-4) -> np.ndarray:
    """Fast Guided Filter (He & Sun 2015): compute linear coefficients at half-res, apply at full-res Y."""
    h, w = guide_y.shape
    if max(h, w) <= 640:
        return guided_filter(guide_y, src_crcb, radius=radius, eps=eps)
    sh, sw = max(1, h // 2), max(1, w // 2)
    r_sub = max(1, radius // 2)
    k = 2 * r_sub + 1
    I_s = cv2.resize(guide_y, (sw, sh), interpolation=cv2.INTER_AREA)
    p_s = cv2.resize(src_crcb, (sw, sh), interpolation=cv2.INTER_AREA)
    mean_I = cv2.boxFilter(I_s, -1, (k, k), borderType=cv2.BORDER_REFLECT)
    var_I = np.maximum(cv2.boxFilter(I_s * I_s, -1, (k, k), borderType=cv2.BORDER_REFLECT) - mean_I * mean_I, 0.0)
    denom = var_I + eps
    out = np.empty_like(src_crcb)
    for c in range(src_crcb.shape[2]):
        pc = p_s[:, :, c]
        mean_p = cv2.boxFilter(pc, -1, (k, k), borderType=cv2.BORDER_REFLECT)
        cov_Ip = cv2.boxFilter(I_s * pc, -1, (k, k), borderType=cv2.BORDER_REFLECT) - mean_I * mean_p
        a = cov_Ip / denom
        b = mean_p - a * mean_I
        mean_a = cv2.resize(cv2.boxFilter(a, -1, (k, k), borderType=cv2.BORDER_REFLECT), (w, h), interpolation=cv2.INTER_LINEAR)
        mean_b = cv2.resize(cv2.boxFilter(b, -1, (k, k), borderType=cv2.BORDER_REFLECT), (w, h), interpolation=cv2.INTER_LINEAR)
        out[:, :, c] = mean_a * guide_y + mean_b
    return out


def _chroma_denoise_srgb(img_u8: np.ndarray, strength: float) -> np.ndarray:
    """Suppress far-field Red/Magenta chroma noise while preserving luminance sharpness."""
    if strength <= 0.0:
        return img_u8
    ycc = cv2.cvtColor(img_u8.astype(np.float32) * (1.0 / 255.0), cv2.COLOR_RGB2YCrCb)
    y = ycc[:, :, 0]
    radius = max(1, int(round(strength)))
    clean = _fast_guided_chroma(y, ycc[:, :, 1:], radius=radius, eps=1e-5)
    blend = float(np.clip(strength / 6.0, 0.0, 1.0))
    ycc[:, :, 1:] += blend * (clean - ycc[:, :, 1:])
    rgb = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    return np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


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
    contrast_strength: float = 0.35,
    water_mask: np.ndarray | None = None,
    original_preview_u8: np.ndarray | None = None,
    bluewater_protect: float = 0.0,
    tone_stats: ToneStats | None = None,
) -> np.ndarray:
    """Convert recovered linear float32 scene J_c into display-ready uint8 RGB."""
    img = np.maximum(recovered_linear.astype(np.float32, copy=True), 0.0)
    subject_sample: np.ndarray | None = None
    if water_mask is not None:
        if water_mask.shape != img.shape[:2]:
            raise ValueError("water_mask must match image height and width")
        cand_sample = _sample_flat(water_mask) < 0.5
        if np.count_nonzero(cand_sample) >= 0.15 * cand_sample.size:
            subject_sample = cand_sample

    def channel_samples(c: int) -> np.ndarray:
        s = _sample_flat(img[:, :, c])
        return s if subject_sample is None else s[subject_sample]

    def _apply_damped_matrix(arr: np.ndarray) -> np.ndarray:
        if color_matrix is None or camera_matrix_weight <= 0.0:
            return arr
        w = float(np.clip(camera_matrix_weight, 0.0, 1.0))
        mat = (1.0 - w) * np.eye(3, dtype=np.float32) + w * color_matrix.astype(np.float32)
        return np.maximum(np.tensordot(arr, mat.T, axes=([2], [0])), 0.0)

    if wb_mode == "gray_world":
        # Trimmed Gray World balancing in linear light
        if tone_stats is None:
            means = np.array([max(_trimmed_mean(channel_samples(c)), 1e-6) for c in range(3)], dtype=np.float32)
            target = float(np.mean(means))
            # Prevent extreme single-channel runaway (e.g. if Red was near-zero)
            scales = np.clip(target / means, 0.25, 4.0)
        else:
            scales = tone_stats.wb_scales
        img *= scales[None, None, :]

        # Apply damped camera -> linear sRGB matrix AFTER R/G/B balance is restored
        img = _apply_damped_matrix(img)

        # Luminance-proportional black-point removal clears residual haze pedestals
        # (even when Red is near 0) without altering dark RGB ratios into magenta.
        lum = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
        lum_sample = _sample_flat(lum)
        lum_subj = lum_sample if subject_sample is None else lum_sample[subject_sample]
        if black_point_pct > 0.0:
            bp_y = (float(np.percentile(lum_subj, black_point_pct)) * 0.85
                    if tone_stats is None else tone_stats.bp_y)
            if bp_y > 0.0:
                lum_new = np.maximum(lum - bp_y, 0.0)
                scale_y = np.where(lum > 1e-6, lum_new / np.maximum(lum, 1e-6), 0.0)
                img *= scale_y[:, :, None]
                lum = lum_new
                lum_sample = _sample_flat(lum)

        # Exposure normalize using 99th percentile luminance -> 0.88
        p_hi = max(float(np.percentile(lum_sample, 99.0)) if tone_stats is None else float(tone_stats.p_hi), 1e-5)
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
        y = srgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        srgb = np.clip(srgb * (_soft_contrast(y, contrast_strength) / np.maximum(y, 1e-5))[:, :, None], 0.0, 1.0)
    if depth is not None and far_desat_strength > 0.0:
        srgb = _far_chroma_suppress(srgb, depth, far_desat_strength, far_desat_start_frac)
    if water_mask is not None and original_preview_u8 is not None and bluewater_protect > 0.0:
        if original_preview_u8.shape != img.shape:
            raise ValueError("original_preview_u8 must match image shape")
        w = np.clip(bluewater_protect * water_mask, 0.0, 0.90)[:, :, None]
        srgb = (1.0 - w) * srgb + w * (original_preview_u8.astype(np.float32) / 255.0)
    out_u8 = np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    if chroma_denoise_strength > 0.0:
        out_u8 = _chroma_denoise_srgb(out_u8, strength=chroma_denoise_strength)

    return out_u8


def photo_finish_tensor(recovered, cfg, depth, water_mask, preview, tone_stats):
    """Video Gray World finish on the input tensor's device using cached tone stats.

    Quantization and the OpenCV guided chroma filter are shared with the NumPy
    backend, avoiding a second implementation of its boundary/color conventions.
    """
    import torch

    img = recovered.clamp_min(0) * torch.as_tensor(tone_stats.wb_scales, dtype=torch.float32, device=recovered.device)
    lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    if cfg.black_point_pct > 0 and tone_stats.bp_y > 0:
        new_lum = (lum - tone_stats.bp_y).clamp_min(0)
        img = img * torch.where(lum > 1e-6, new_lum / lum.clamp_min(1e-6), 0)[..., None]
    img = img * (0.88 / max(float(tone_stats.p_hi), 1e-5))
    knee = cfg.highlight_rolloff
    if 0 < knee < 1:
        excess = (img - knee).clamp_min(0)
        img = torch.where(img > knee, knee + (1 - knee) * excess / (excess + 1 - knee), img)
    img = img.clamp(0, 1)
    if abs(cfg.gamma - 2.2) < 1e-3:
        srgb = torch.where(img <= 0.0031308, 12.92 * img,
                           1.055 * img.clamp_min(1e-12).pow(1 / 2.4) - 0.055)
    else:
        srgb = img.pow(1 / cfg.gamma)
    if cfg.contrast_strength > 0:
        y = 0.2126 * srgb[..., 0] + 0.7152 * srgb[..., 1] + 0.0722 * srgb[..., 2]
        x = y.clamp(0, 1)
        curved = x + 1.8 * float(np.clip(cfg.contrast_strength, 0, 1)) * x * (1 - x) * (x - 0.5)
        srgb = (srgb * (curved / y.clamp_min(1e-5))[..., None]).clamp(0, 1)
    if cfg.far_desat_strength > 0:
        span = (depth.max() - depth.min()).clamp_min(1e-6)
        start = cfg.far_desat_start_frac
        t = (((depth - depth.min()) / span - start) / max(1 - start, 1e-6)).clamp(0, 1)
        weight = cfg.far_desat_strength * t * t * (3 - 2 * t)
        y = 0.299 * srgb[..., 0] + 0.587 * srgb[..., 1] + 0.114 * srgb[..., 2]
        delta = (0.713 * (srgb[..., 0] - y)).clamp_min(0) * weight
        srgb = srgb.clone()
        srgb[..., 0] -= 1.403 * delta
        srgb[..., 1] += 0.714 * delta
        srgb = srgb.clamp(0, 1)
    if water_mask is not None and preview is not None and cfg.bluewater_protect > 0:
        w = (cfg.bluewater_protect * water_mask).clamp(0, 0.90)[..., None]
        srgb = (1 - w) * srgb + w * (preview / 255.0)
    out = (srgb * 255 + 0.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return _chroma_denoise_srgb(out, cfg.chroma_denoise_strength)
