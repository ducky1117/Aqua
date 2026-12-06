"""Stage 2: Backscatter (B_c) estimation from dark pixels per depth bin and removal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit

CHANNEL_NAMES = ("R", "G", "B")


@dataclass
class BackscatterChannelParams:
    """Fitted parameters for a single color channel."""

    B_inf: float
    beta_B: float
    J_prime: float
    beta_D_prime: float
    rmse: float = 0.0


@dataclass
class BackscatterParams:
    """Per-channel backscatter parameters (R, G, B)."""

    channels: tuple[BackscatterChannelParams, BackscatterChannelParams, BackscatterChannelParams]

    def as_array(self) -> np.ndarray:
        return np.array(
            [[c.B_inf, c.beta_B, c.J_prime, c.beta_D_prime] for c in self.channels],
            dtype=np.float64,
        )

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "BackscatterParams":
        return cls(
            channels=tuple(
                BackscatterChannelParams(
                    B_inf=float(arr[i, 0]),
                    beta_B=float(arr[i, 1]),
                    J_prime=float(arr[i, 2]),
                    beta_D_prime=float(arr[i, 3]),
                )
                for i in range(3)
            )  # type: ignore[arg-type]
        )


def _backscatter_fit_model(
    z: np.ndarray, b_inf: float, beta_b: float, j_prime: float, beta_d_prime: float
) -> np.ndarray:
    """Sea-Thru Eq. 11 fitting model including near-field residual reflectance."""
    return b_inf * (1.0 - np.exp(-beta_b * z)) + j_prime * np.exp(-beta_d_prime * z)


def sample_dark_pixels(
    img: np.ndarray,
    depth: np.ndarray,
    n_bins: int = 10,
    pct: float = 0.01,
    max_per_bin: int = 400,
    seed: int = 42,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Extract the darkest `pct` pixels per depth bin for each RGB channel.

    Returns:
        dict mapping channel index (0=R, 1=G, 2=B) to (z_samples, intensity_samples).
    """
    rng = np.random.default_rng(seed)
    z_flat = depth.reshape(-1)
    finite_z = z_flat[np.isfinite(z_flat)]
    if finite_z.size == 0:
        raise ValueError("Dark pixel sampling requires finite depths")
    z_min, z_max = float(finite_z.min()), float(finite_z.max())
    edges = np.linspace(z_min, z_max, n_bins + 1)

    result: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for c in range(3):
        ch_flat = img[:, :, c].reshape(-1)
        z_list: list[np.ndarray] = []
        i_list: list[np.ndarray] = []

        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            mask = (z_flat >= lo) & (z_flat <= hi if b == n_bins - 1 else z_flat < hi)
            idx = np.nonzero(mask & np.isfinite(ch_flat) & (z_flat >= 0.0))[0]
            if idx.size == 0:
                continue

            vals = ch_flat[idx]
            # Several samples keep a single dead/noisy pixel from defining a bin.
            k = min(idx.size, max(4, int(np.ceil(idx.size * np.clip(pct, 0.0, 1.0)))))
            if k < idx.size:
                dark_rel = np.argpartition(vals, k - 1)[:k]
            else:
                dark_rel = np.arange(idx.size)
            dark_idx = idx[dark_rel]

            if dark_idx.size > max_per_bin:
                dark_idx = rng.choice(dark_idx, size=max_per_bin, replace=False)

            z_list.append(z_flat[dark_idx])
            dark_vals = ch_flat[dark_idx]
            if dark_vals.size >= 4:
                lo_q, hi_q = np.percentile(dark_vals, [10.0, 90.0])
                dark_vals = np.clip(dark_vals, lo_q, hi_q)
            i_list.append(dark_vals)

        if z_list:
            result[c] = (
                np.concatenate(z_list).astype(np.float64),
                np.concatenate(i_list).astype(np.float64),
            )
        else:
            raise ValueError(f"No finite dark samples for channel {c}")

    return result


def fit_backscatter(
    dark_pts: dict[int, tuple[np.ndarray, np.ndarray]],
    n_restarts: int = 12,
    seed: int = 42,
) -> BackscatterParams:
    """Fit per-channel Sea-Thru backscatter curves using multi-start bounded curve_fit."""
    rng = np.random.default_rng(seed)
    lower = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    upper = np.array([1.0, 5.0, 1.0, 5.0], dtype=np.float64)

    fitted: list[BackscatterChannelParams] = []
    for c in range(3):
        z_pts, i_pts = dark_pts[c]
        valid = np.isfinite(z_pts) & np.isfinite(i_pts) & (z_pts >= 0.0)
        z_pts, i_pts = np.asarray(z_pts)[valid], np.asarray(i_pts)[valid]
        if z_pts.size == 0:
            raise ValueError(f"No finite backscatter samples for channel {c}")
        i_pts = np.clip(i_pts, 0.0, 1.0)
        degenerate = np.unique(z_pts).size < 4 or np.ptp(z_pts) < 0.02 * max(float(np.median(z_pts)), 0.1)
        i_max = max(float(np.percentile(i_pts, 98)), 1e-4)
        best_popt: np.ndarray | None = None
        best_loss = float("inf")

        for trial in range(max(1, n_restarts)):
            if degenerate:
                break
            if trial == 0:
                p0 = np.array([min(i_max, 0.5), 0.3, min(i_max * 0.2, 0.1), 0.5])
            else:
                p0 = np.array(
                    [
                        rng.uniform(1e-4, min(1.0, i_max * 2.0 + 0.05)),
                        rng.uniform(0.01, 2.5),
                        rng.uniform(0.0, min(1.0, i_max + 0.05)),
                        rng.uniform(0.01, 2.5),
                    ]
                )
            p0 = np.clip(p0, lower + 1e-6, upper - 1e-6)
            try:
                popt, _ = curve_fit(
                    _backscatter_fit_model,
                    z_pts,
                    i_pts,
                    p0=p0,
                    bounds=(lower, upper),
                    maxfev=4000,
                    loss="soft_l1",
                    f_scale=0.01,
                )
                pred = _backscatter_fit_model(z_pts, *popt)
                loss = float(np.mean((pred - i_pts) ** 2))
                if loss < best_loss:
                    best_loss = loss
                    best_popt = popt
            except Exception:
                continue

        if best_popt is None:
            # No range leverage: treat brightness as residual scene reflectance
            # rather than subtracting an unconstrained water veil.
            best_popt = np.array([0.0, 0.0, float(np.median(i_pts)), 0.0])
            best_loss = float(
                np.mean((_backscatter_fit_model(z_pts, *best_popt) - i_pts) ** 2)
            )

        fitted.append(
            BackscatterChannelParams(
                B_inf=float(best_popt[0]),
                beta_B=float(best_popt[1]),
                J_prime=float(best_popt[2]),
                beta_D_prime=float(best_popt[3]),
                rmse=float(np.sqrt(best_loss)),
            )
        )

    return BackscatterParams(channels=(fitted[0], fitted[1], fitted[2]))


def evaluate_backscatter(depth: np.ndarray, params: BackscatterParams) -> np.ndarray:
    """Evaluate pure water backscatter B_c(z) = B_inf * (1 - exp(-beta_B * z)) [H, W, 3]."""
    h, w = depth.shape
    out = np.empty((h, w, 3), dtype=np.float32)
    z = depth.astype(np.float32, copy=False)
    for c, cp in enumerate(params.channels):
        out[:, :, c] = cp.B_inf * (1.0 - np.exp(-cp.beta_B * z))
    return out


def remove_backscatter(
    img: np.ndarray,
    depth: np.ndarray,
    params: BackscatterParams,
    min_direct: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract water backscatter from linear image and return (D_c, B_c)."""
    bc = evaluate_backscatter(depth, params)
    dc = np.maximum(img.astype(np.float32, copy=False) - bc, min_direct)
    return dc, bc
