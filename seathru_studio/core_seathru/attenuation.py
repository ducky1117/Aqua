"""Stage 4: Distance-dependent attenuation beta_D(z) fitting and scene recovery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit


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


def fit_attenuation(
    illuminant: np.ndarray,
    depth: np.ndarray,
    max_samples: int = 40000,
    n_restarts: int = 8,
    seed: int = 42,
) -> AttenParams:
    """Estimate initial beta_D(z) = -log(E_c) / z and fit 2-term exponential per channel."""
    rng = np.random.default_rng(seed)
    z_flat = np.maximum(depth.reshape(-1), 0.1).astype(np.float64)
    sample_idx = _stratified_sample_indices(z_flat, max_samples=max_samples, seed=seed)
    z_s = z_flat[sample_idx]

    lower = np.array([0.0, -5.0, 0.0, -5.0], dtype=np.float64)
    upper = np.array([5.0, 0.0, 5.0, 0.0], dtype=np.float64)

    fitted: list[AttenChannelParams] = []
    for c in range(3):
        e_s = np.clip(illuminant[:, :, c].reshape(-1)[sample_idx].astype(np.float64), 1e-5, 1.0)
        beta_est = np.clip(-np.log(e_s) / z_s, 0.0, 6.0)

        best_popt: np.ndarray | None = None
        best_loss = float("inf")

        for trial in range(max(1, n_restarts)):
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


def recover_scene(
    direct_signal: np.ndarray,
    depth: np.ndarray,
    atten_params: AttenParams,
    max_gain: float = 8.0,
    z_clip: float | None = None,
    strength: float = 1.0,
    near_preserve_z: float = 0.0,
    original_linear: np.ndarray | None = None,
) -> np.ndarray:
    """Recover unattenuated scene J_c = D_c * min(exp(beta_D(z) * z), max_gain).

    Supports far-field gain capping (max_gain, z_clip), near-field strobe protection
    (near_preserve_z), and linear strength blending with the original image.
    """
    z_eff = np.minimum(depth, float(z_clip)) if z_clip is not None else depth
    z_eff = z_eff.astype(np.float32, copy=False)
    beta = evaluate_attenuation(z_eff, atten_params)

    exponent = np.clip(beta * z_eff[:, :, None], 0.0, 15.0)
    gain = np.minimum(np.exp(exponent), float(max_gain))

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
