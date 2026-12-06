"""Stage 4: Distance-dependent attenuation beta_D(z) fitting and scene recovery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import cv2
from scipy.optimize import curve_fit

from .illuminant import guided_filter


@dataclass
class AttenChannelParams:
    """2-term exponential attenuation parameters: beta_D(z) = a*exp(b*z) + c*exp(d*z)."""

    a: float
    b: float
    c: float
    d: float
    rmse: float = 0.0


@dataclass
class AttenParams:
    """Per-channel attenuation parameters (R, G, B)."""

    channels: tuple[AttenChannelParams, AttenChannelParams, AttenChannelParams]

    def as_array(self) -> np.ndarray:
        return np.array([[p.a, p.b, p.c, p.d] for p in self.channels], dtype=np.float64)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "AttenParams":
        return cls(
            channels=tuple(
                AttenChannelParams(
                    a=float(arr[i, 0]),
                    b=float(arr[i, 1]),
                    c=float(arr[i, 2]),
                    d=float(arr[i, 3]),
                )
                for i in range(3)
            )  # type: ignore[arg-type]
        )


def _double_exp(z: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Sea-Thru 2-term exponential model for beta_c^D(z)."""
    return a * np.exp(b * z) + c * np.exp(d * z)


def far_depth_weight(depth: np.ndarray, start_frac: float = 0.65) -> np.ndarray:
    """Smooth range weight without spatial blur across reef/water boundaries.

    A constant range map contains no evidence of a far field, so gets zero weight.
    """
    z = np.asarray(depth, dtype=np.float32)
    span = float(np.max(z) - np.min(z))
    if span <= 1e-6:
        return np.zeros_like(z)
    start = float(np.clip(start_frac, 0.0, 1.0))
    frac = (z - float(np.min(z))) / span
    t = np.clip((frac - start) / max(1.0 - start, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _stratified_sample_indices(
    depth_flat: np.ndarray,
    max_samples: int,
    n_bins: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Sample pixels evenly across depth bins so near/mid/far ranges have balanced weight."""
    rng = np.random.default_rng(seed)
    z_min, z_max = float(depth_flat.min()), float(depth_flat.max())
    edges = np.linspace(z_min, z_max, n_bins + 1)
    per_bin = max(10, max_samples // n_bins)
    chosen: list[np.ndarray] = []

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (depth_flat >= lo) & (depth_flat <= hi if b == n_bins - 1 else depth_flat < hi)
        idx = np.nonzero(mask)[0]
        if idx.size == 0:
            continue
        if idx.size > per_bin:
            idx = rng.choice(idx, size=per_bin, replace=False)
        chosen.append(idx)

    return np.concatenate(chosen) if chosen else np.arange(min(depth_flat.size, max_samples))


def compute_open_water_mask(
    original_linear: np.ndarray,
    direct_signal: np.ndarray,
    depth: np.ndarray,
    far_desat_start_frac: float = 0.65,
    guide_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Range/color confidence for both veiled and smooth sunlit open water."""
    h, w = depth.shape
    if max(h, w) >= 1280:
        size = (max(1, w // 2), max(1, h // 2))
        small = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        mask = compute_open_water_mask(small(original_linear), small(direct_signal),
                                       small(depth), far_desat_start_frac,
                                       None if guide_rgb is None else small(guide_rgb))
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        # Never bleed the half-resolution confidence across a near silhouette.
        return np.minimum(mask, far_depth_weight(depth, max(0.35, far_desat_start_frac - 0.25)))
    original = np.maximum(original_linear.astype(np.float32), 0.0)
    direct = np.maximum(direct_signal.astype(np.float32), 0.0)
    ratio = original[:, :, 0] / np.maximum(np.maximum(original[:, :, 1], original[:, :, 2]), 1e-5)
    low_red = np.clip((0.35 - ratio) / 0.30, 0.0, 1.0)
    dominance = np.clip(1.0 - direct[:, :, 1:].sum(axis=2) /
                        np.maximum(original[:, :, 1:].sum(axis=2), 1e-5), 0.0, 1.0)
    dominance = np.clip((dominance - 0.30) / 0.40, 0.0, 1.0)
    far = far_depth_weight(depth, max(0.35, far_desat_start_frac - 0.25))
    mask = far * (low_red ** 2 * (3.0 - 2.0 * low_red)) * (dominance ** 2 * (3.0 - 2.0 * dominance))
    guide = original if guide_rgb is None else guide_rgb.astype(np.float32)
    if guide_rgb is not None and guide_rgb.dtype == np.uint8:
        guide = guide / 255.0
    luminance = guide @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    texture = np.abs(luminance - cv2.boxFilter(luminance, -1, (15, 15), borderType=cv2.BORDER_REFLECT))
    cool = np.clip((0.55 - ratio) / 0.20, 0.0, 1.0)
    smooth = np.clip((0.035 - texture) / 0.020, 0.0, 1.0)
    mask = np.maximum(mask, far * cool * smooth)
    refined = guided_filter(luminance, mask, radius=4, eps=1e-5)
    # Confidence cannot spread onto a foreground silhouette with no water evidence.
    return np.clip(np.minimum(refined, mask), 0.0, 1.0).astype(np.float32)


def fit_attenuation(
    illuminant: np.ndarray,
    depth: np.ndarray,
    max_samples: int = 40000,
    n_restarts: int = 8,
    seed: int = 42,
) -> AttenParams:
    """Fit relative transmission after removing each channel's scene exposure."""
    rng = np.random.default_rng(seed)
    valid = np.isfinite(depth.reshape(-1)) & np.all(np.isfinite(illuminant.reshape(-1, 3)), axis=1)
    if not np.any(valid):
        raise ValueError("Attenuation fitting requires finite depth and illuminant samples")
    z_flat = np.maximum(depth.reshape(-1)[valid], 0.1).astype(np.float64)
    e_flat = illuminant.reshape(-1, 3)[valid]
    sample_idx = _stratified_sample_indices(z_flat, max_samples=max_samples, seed=seed)
    z_s = z_flat[sample_idx]

    lower = np.array([0.0, -5.0, 0.0, -5.0], dtype=np.float64)
    upper = np.array([5.0, 0.0, 5.0, 0.0], dtype=np.float64)

    fitted: list[AttenChannelParams] = []
    for c in range(3):
        reference = max(float(np.percentile(e_flat[:, c], 98)), 1e-4)
        e_s = np.clip(e_flat[sample_idx, c].astype(np.float64) / reference, 1e-4, 1.0)
        beta_est = np.clip(-np.log(e_s) / z_s, 0.0, 6.0)
        # Tiny spans and two-layer scenes cannot identify four exponential terms.
        degenerate = np.unique(z_s).size < 4 or np.ptp(z_s) < 0.02 * max(float(np.median(z_s)), 0.1)

        best_popt: np.ndarray | None = None
        best_loss = float("inf")

        for trial in range(max(1, n_restarts)):
            if degenerate:
                break
            if trial == 0:
                med_b = float(np.median(beta_est))
                p0 = np.array([med_b * 0.7, -0.3, med_b * 0.3, -0.05])
            else:
                p0 = np.array(
                    [
                        rng.uniform(0.01, 2.5),
                        rng.uniform(-2.0, -0.01),
                        rng.uniform(0.01, 1.5),
                        rng.uniform(-1.0, -0.001),
                    ]
                )
            p0 = np.clip(p0, lower + 1e-5, upper - 1e-5)
            try:
                popt, _ = curve_fit(
                    _double_exp,
                    z_s,
                    beta_est,
                    p0=p0,
                    bounds=(lower, upper),
                    maxfev=4000,
                    loss="soft_l1",
                    f_scale=0.1,
                )
                pred = _double_exp(z_s, *popt)
                loss = float(np.mean((pred - beta_est) ** 2))
                if loss < best_loss:
                    best_loss = loss
                    best_popt = popt
            except Exception:
                continue

        if best_popt is None:
            med_b = float(np.median(beta_est))
            best_popt = np.array([med_b, 0.0, 0.0, 0.0])
            best_loss = float(np.mean((_double_exp(z_s, *best_popt) - beta_est) ** 2))

        fitted.append(
            AttenChannelParams(
                a=float(best_popt[0]),
                b=float(best_popt[1]),
                c=float(best_popt[2]),
                d=float(best_popt[3]),
                rmse=float(np.sqrt(best_loss)),
            )
        )

    return AttenParams(channels=(fitted[0], fitted[1], fitted[2]))


def evaluate_attenuation(depth: np.ndarray, params: AttenParams) -> np.ndarray:
    """Evaluate fitted beta_c^D(z) across the range map -> float32 [H, W, 3]."""
    h, w = depth.shape
    z = depth.astype(np.float32, copy=False)
    out = np.empty((h, w, 3), dtype=np.float32)
    for c, cp in enumerate(params.channels):
        out[:, :, c] = cp.a * np.exp(cp.b * z) + cp.c * np.exp(cp.d * z)
    return out


def physical_attenuation_envelope(beta: np.ndarray) -> np.ndarray:
    """Video-only ocean envelope, valid at every depth including interpolated fits."""
    return np.minimum.accumulate(beta, axis=-1)


def recover_scene(
    direct_signal: np.ndarray,
    depth: np.ndarray,
    atten_params: AttenParams,
    max_gain: float = 8.0,
    z_clip: float | None = None,
    strength: float = 1.0,
    near_preserve_z: float = 0.0,
    original_linear: np.ndarray | None = None,
    bluewater_protect: float = 0.0,
    far_desat_start_frac: float = 0.65,
    auto_z_clip: bool = False,
    enforce_physical_order: bool = False,
) -> np.ndarray:
    """Recover unattenuated scene J_c = D_c * min(exp(beta_D(z) * z), max_gain).

    Supports far-field gain capping (max_gain, z_clip), near-field strobe protection
    (near_preserve_z), and linear strength blending with the original image.
    """
    if z_clip is not None and (not np.isfinite(z_clip) or z_clip <= 0.0):
        raise ValueError("z_clip must be finite and positive")
    if not np.isfinite(max_gain) or max_gain < 1.0:
        raise ValueError("max_gain must be finite and at least 1")
    if max_gain == 1.0:
        recovered = direct_signal.astype(np.float32, copy=False)
        if original_linear is not None:
            s = float(np.clip(strength, 0.0, 1.0))
            recovered = (1.0 - s) * original_linear + s * recovered
        return np.maximum(recovered, 0.0).astype(np.float32)
    # Explicit clipping takes precedence over automatic outlier rejection.
    clip = z_clip if z_clip is not None else (float(np.percentile(depth, 95.0)) if auto_z_clip else None)
    z_eff = np.minimum(depth, float(clip)) if clip is not None else depth
    z_eff = z_eff.astype(np.float32, copy=False)
    beta = evaluate_attenuation(z_eff, atten_params)
    if enforce_physical_order:
        beta = physical_attenuation_envelope(beta)

    exponent = np.clip(beta * z_eff[:, :, None], 0.0, 15.0)
    raw_gain = np.exp(exponent)
    # Identity below the shoulder preserves exact low-gain physical recovery.
    knee = max(1.0, 0.75 * max_gain)
    headroom = max(max_gain - knee, 1e-6)
    gain = raw_gain
    shoulder = gain > knee
    gain[shoulder] = knee + headroom * np.tanh((gain[shoulder] - knee) / headroom)

    if original_linear is not None or bluewater_protect > 0.0:
        direct = np.maximum(direct_signal, 0.0)
        ratio = direct[:, :, 0] / np.maximum(np.maximum(direct[:, :, 1], direct[:, :, 2]), 1e-5)
        noise = np.clip((0.008 - direct[:, :, 0]) / 0.008, 0.0, 1.0)
        noise *= np.clip((0.12 - ratio) / 0.12, 0.0, 1.0)
        noise = noise * noise * (3.0 - 2.0 * noise)
        if original_linear is None:
            noise *= far_depth_weight(depth, far_desat_start_frac)
        noisy = noise > 0.0
        red_log = np.log(gain[:, :, 0][noisy])
        mean_log = (red_log + np.log(gain[:, :, 1][noisy]) + np.log(gain[:, :, 2][noisy])) / 3.0
        gain[:, :, 0][noisy] *= np.exp(-noise[noisy] * np.maximum(red_log - mean_log, 0.0))
    if bluewater_protect > 0.0:
        color_src = np.maximum(original_linear, 0.0) if original_linear is not None else direct
        # Red with little measurable signal cannot support strong inverse transmission.
        # Measuring ratio on original_linear avoids missing open water when backscatter
        # subtraction drives far Green/Blue direct signal near the floor.
        reference = np.maximum(np.maximum(color_src[:, :, 1], color_src[:, :, 2]), 1e-5)
        ratio = color_src[:, :, 0] / reference
        low_red = np.clip((0.35 - ratio) / 0.30, 0.0, 1.0)
        low_red = low_red * low_red * (3.0 - 2.0 * low_red)
        far_w = far_depth_weight(depth, far_desat_start_frac)
        bw_strength = float(np.clip(bluewater_protect, 0.0, 1.0))
        weight = bw_strength * far_w * low_red
        # Damp excessive Red gain in far bluewater, and only damp Green excess above
        # Blue so Green is never pulled below Blue (which creates a purple cast).
        gb_min = np.minimum(gain[:, :, 1], gain[:, :, 2])
        red_target = np.minimum(gb_min, np.sqrt(np.maximum(gain[:, :, 0], 1.0)))
        gain[:, :, 0] -= weight * np.maximum(gain[:, :, 0] - red_target, 0.0)
        gain[:, :, 1] -= 0.5 * weight * np.maximum(gain[:, :, 1] - gain[:, :, 2], 0.0)

    if near_preserve_z > 0.0:
        # Smooth ramp from 0 at z=0 to 1 at z=near_preserve_z for strobe-lit near objects
        t = np.clip(depth / float(near_preserve_z), 0.0, 1.0)[:, :, None]
        weight = t * t * (3.0 - 2.0 * t)
        gain = 1.0 + (gain - 1.0) * weight

    recovered = direct_signal.astype(np.float32, copy=False) * gain
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength < 1.0 and original_linear is not None:
        recovered = (1.0 - strength) * original_linear.astype(np.float32, copy=False) + strength * recovered

    return np.maximum(recovered, 0.0).astype(np.float32)
