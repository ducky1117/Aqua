"""Smoke & synthetic unit tests for Sea-Thru core modules."""

from __future__ import annotations

import numpy as np

from seathru_studio.core_seathru import (
    AttenChannelParams,
    AttenParams,
    BackscatterChannelParams,
    BackscatterParams,
    estimate_illuminant,
    fit_attenuation,
    fit_backscatter,
    photo_finish,
    recover_scene,
    remove_backscatter,
    sample_dark_pixels,
)
from seathru_studio.depth_engine import calibrate_range_map
from seathru_studio.io_layer import linear_to_srgb, srgb_to_linear
from seathru_studio.video_pipeline import TemporalParamFilter


def test_srgb_linear_roundtrip() -> None:
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    rt = linear_to_srgb(srgb_to_linear(x))
    assert np.allclose(x, rt, atol=1e-4)


def test_depth_calibration_bounds() -> None:
    disp = np.linspace(0.0, 100.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    z = calibrate_range_map(disp, z_min=1.5, z_max=9.0, is_disparity=True, smooth_sigma=0.0)
    assert z.shape == (64, 64)
    assert float(z.min()) >= 1.5 - 1e-4
    assert float(z.max()) <= 9.0 + 1e-4
    # Higher disparity (bottom-right) must map to closer range than lower disparity (top-left)
    assert z[-1, -1] < z[0, 0]


def test_synthetic_seathru_pipeline() -> None:
    h, w = 64, 64
    rng = np.random.default_rng(0)
    depth = np.linspace(1.5, 8.0, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
    # Synthetic scene with dark shadow stripes + gray midtones
    scene = np.full((h, w, 3), 0.5, dtype=np.float32)
    scene[:, :4, :] = 0.002  # Dark pixels at every depth

    true_bs = BackscatterParams(
        channels=(
            BackscatterChannelParams(0.05, 0.30, 0.0, 0.5),
            BackscatterChannelParams(0.12, 0.25, 0.0, 0.5),
            BackscatterChannelParams(0.18, 0.22, 0.0, 0.5),
        )
    )
    true_atten = AttenParams(
        channels=(
            AttenChannelParams(0.4, -0.1, 0.1, -0.02),
            AttenChannelParams(0.2, -0.1, 0.05, -0.02),
            AttenChannelParams(0.15, -0.1, 0.05, -0.02),
        )
    )
    # Forward underwater formation model
    img = np.zeros_like(scene)
    for c in range(3):
        bp = true_bs.channels[c]
        ap = true_atten.channels[c]
        beta_d = ap.a * np.exp(ap.b * depth) + ap.c * np.exp(ap.d * depth)
        bc = bp.B_inf * (1.0 - np.exp(-bp.beta_B * depth))
        img[:, :, c] = scene[:, :, c] * np.exp(-beta_d * depth) + bc
    img = np.clip(img + rng.normal(0, 1e-4, img.shape).astype(np.float32), 0.0, 1.0)

    dark = sample_dark_pixels(img, depth, n_bins=8, pct=0.05)
    bs_fit = fit_backscatter(dark, n_restarts=4)
    dc, _ = remove_backscatter(img, depth, bs_fit)
    illum = estimate_illuminant(dc, depth, iters=30, scale=0.5, device="cpu")
    atten_fit = fit_attenuation(illum, depth, max_samples=2000, n_restarts=3)
    rec = recover_scene(dc, depth, atten_fit, max_gain=8.0)
    out = photo_finish(rec, chroma_denoise_strength=0.0)

    assert out.shape == (h, w, 3)
    assert out.dtype == np.uint8


def test_temporal_filter_ema_and_cut() -> None:
    tf = TemporalParamFilter(alpha=0.2, scene_cut_threshold=0.2)
    bs1 = BackscatterParams.from_array(np.ones((3, 4)))
    bs2 = BackscatterParams.from_array(np.ones((3, 4)) * 2.0)
    at1 = AttenParams.from_array(np.ones((3, 4)))
    at2 = AttenParams.from_array(np.ones((3, 4)) * 2.0)

    b_out1, _ = tf.smooth(bs1, at1)
    assert np.allclose(b_out1.as_array(), 1.0)
    b_out2, _ = tf.smooth(bs2, at2)
    assert np.allclose(b_out2.as_array(), 1.2)
    # Scene cut resets EMA immediately
    b_cut, _ = tf.smooth(bs2, at2, reset_on_cut=True)
    assert np.allclose(b_cut.as_array(), 2.0)
