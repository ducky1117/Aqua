"""Stage 3: Local Illuminant Map estimation (GPU-vectorized + Guided Filter upsampling)."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 16, eps: float = 1e-3) -> np.ndarray:
    """Fast edge-preserving Guided Filter (He et al. 2010) using OpenCV box filters.

    Args:
        guide: Single-channel float32 guide image [H, W] normalized roughly to [0, 1].
        src: Single-channel or multi-channel float32 image [H, W] or [H, W, C].
        radius: Box window radius.
        eps: Regularization term controlling edge preservation.
    """
    ksize = (2 * radius + 1, 2 * radius + 1)
    I = guide.astype(np.float32, copy=False)
    mean_I = cv2.boxFilter(I, ddepth=-1, ksize=ksize)
    corr_I = cv2.boxFilter(I * I, ddepth=-1, ksize=ksize)
    var_I = corr_I - mean_I * mean_I

    def _filter_single(p: np.ndarray) -> np.ndarray:
        p32 = p.astype(np.float32, copy=False)
        mean_p = cv2.boxFilter(p32, ddepth=-1, ksize=ksize)
        corr_Ip = cv2.boxFilter(I * p32, ddepth=-1, ksize=ksize)
        cov_Ip = corr_Ip - mean_I * mean_p
        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I
        mean_a = cv2.boxFilter(a, ddepth=-1, ksize=ksize)
        mean_b = cv2.boxFilter(b, ddepth=-1, ksize=ksize)
        return mean_a * I + mean_b

    if src.ndim == 2:
        return _filter_single(src)

    out = np.empty_like(src, dtype=np.float32)
    for c in range(src.shape[2]):
        out[:, :, c] = _filter_single(src[:, :, c])
    return out


@torch.inference_mode()
def estimate_illuminant(
    direct_signal: np.ndarray,
    depth: np.ndarray,
    p: float = 0.08,
    f: float = 2.0,
    eps: float = 0.05,
    iters: int = 400,
    scale: float = 0.25,
    guided_radius: int = 16,
    guided_eps: float = 1e-3,
    device: str = "auto",
) -> np.ndarray:
    """Estimate Local Space Average Color illuminant map E_c (Sea-Thru Eq. 13-14).

    Runs vectorized 4-neighbor depth-masked averaging on GPU (or CPU) at `scale`
    resolution, then upsamples cleanly to full resolution using a depth-guided filter.
    """
    h, w, _ = direct_signal.shape
    if device == "auto":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    scale = float(np.clip(scale, 0.05, 1.0))
    if scale < 1.0:
        sh = max(32, int(round(h * scale)))
        sw = max(32, int(round(w * scale)))
        d_small = cv2.resize(direct_signal, (sw, sh), interpolation=cv2.INTER_AREA)
        z_small = cv2.resize(depth, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        d_small = direct_signal
        z_small = depth

    # Relative depth threshold scaled to range span so eps behaves consistently across scenes
    z_span = max(float(z_small.max() - z_small.min()), 1e-3)
    z_thresh = eps * z_span

    # Tensors: D [1, 3, sh, sw], Z [1, 1, sh, sw]
    D = torch.from_numpy(d_small.transpose(2, 0, 1)).unsqueeze(0).to(torch_device, dtype=torch.float32)
    Z = torch.from_numpy(z_small).unsqueeze(0).unsqueeze(0).to(torch_device, dtype=torch.float32)

    # Precompute 4-connected neighbor masks (N, S, W, E) once since depth is static
    Z_pad = F.pad(Z, (1, 1, 1, 1), mode="replicate")
    z_top = Z_pad[:, :, :-2, 1:-1]
    z_bot = Z_pad[:, :, 2:, 1:-1]
    z_lft = Z_pad[:, :, 1:-1, :-2]
    z_rgt = Z_pad[:, :, 1:-1, 2:]

    m_top = (torch.abs(Z - z_top) <= z_thresh).to(torch.float32)
    m_bot = (torch.abs(Z - z_bot) <= z_thresh).to(torch.float32)
    m_lft = (torch.abs(Z - z_lft) <= z_thresh).to(torch.float32)
    m_rgt = (torch.abs(Z - z_rgt) <= z_thresh).to(torch.float32)

    # Zero out out-of-bounds edges
    m_top[:, :, 0, :] = 0.0
    m_bot[:, :, -1, :] = 0.0
    m_lft[:, :, :, 0] = 0.0
    m_rgt[:, :, :, -1] = 0.0

    count = m_top + m_bot + m_lft + m_rgt  # [1, 1, sh, sw]
    has_nbr = count > 0
    inv_count = torch.where(has_nbr, 1.0 / torch.clamp(count, min=1.0), torch.zeros_like(count))

    # Initialize local space average color with channel mean (or direct signal)
    a = D.clone()
    one_minus_p = 1.0 - p

    for _ in range(iters):
        a_pad = F.pad(a, (1, 1, 1, 1), mode="replicate")
        nbr_sum = (
            a_pad[:, :, :-2, 1:-1] * m_top
            + a_pad[:, :, 2:, 1:-1] * m_bot
            + a_pad[:, :, 1:-1, :-2] * m_lft
            + a_pad[:, :, 1:-1, 2:] * m_rgt
        )
        nbr_avg = nbr_sum * inv_count
        updated = D * p + nbr_avg * one_minus_p
        a = torch.where(has_nbr, updated, a)

    e_small = (a * f).squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)

    if scale < 1.0:
        e_up = cv2.resize(e_small, (w, h), interpolation=cv2.INTER_LINEAR)
        z_norm = (depth - float(depth.min())) / max(float(depth.max() - depth.min()), 1e-6)
        e_full = guided_filter(z_norm, e_up, radius=guided_radius, eps=guided_eps)
    else:
        e_full = e_small

    return np.clip(e_full, 1e-5, 1.0).astype(np.float32)
