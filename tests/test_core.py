"""Smoke & synthetic unit tests for Sea-Thru core modules."""

from __future__ import annotations

import numpy as np
import json
import os
from pathlib import Path
import subprocess
import sys

import tempfile
import unittest
from PIL import Image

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


def test_bluewater_protection_preserves_foreground_and_blue() -> None:
    depth = np.array([[1.5, 4.0, 9.0, 9.0]], dtype=np.float32)
    direct = np.array([[[0.2, 0.15, 0.12], [0.002, 0.1, 0.2], [0.002, 0.1, 0.2], [0.2, 0.1, 0.12]]], dtype=np.float32)
    params = AttenParams.from_array(np.array([[0.9, 0, 0, 0], [0.5, 0, 0, 0], [0.2, 0, 0, 0]]))
    plain = recover_scene(direct, depth, params)
    protected = recover_scene(direct, depth, params, bluewater_protect=1.0)
    assert protected[0, 2, 0] < plain[0, 2, 0] * 0.5
    assert protected[0, 2, 1] < plain[0, 2, 1]
    assert np.array_equal(protected[0, :2], plain[0, :2])
    assert np.array_equal(protected[0, 3], plain[0, 3])  # warm far subject
    assert np.array_equal(protected[:, :, 2], plain[:, :, 2])
    # Protection must still work when all channels hit the same global cap.
    capped = AttenParams.from_array(np.array([[2.0, 0, 0, 0]] * 3))
    all_cap = recover_scene(direct, depth, capped, bluewater_protect=1.0)
    assert all_cap[0, 2, 0] < direct[0, 2, 0] * 8


def test_recovery_matches_ground_truth_with_controls_disabled() -> None:
    from seathru_studio.core_seathru.attenuation import evaluate_attenuation
    z = np.linspace(1.5, 5, 80, dtype=np.float32).reshape(8, 10)
    params = AttenParams.from_array(np.array([[0.3, -0.1, 0.1, -0.02]] * 3))
    scene = np.full((8, 10, 3), 0.3, dtype=np.float32)
    direct = scene * np.exp(-evaluate_attenuation(z, params) * z[:, :, None])
    restored = recover_scene(direct, z, params, max_gain=100)
    assert np.allclose(restored, scene, atol=1e-6)


def test_far_desaturation_reduces_magenta_variance() -> None:
    import cv2
    rng = np.random.default_rng(12)
    scene = np.full((24, 32, 3), [0.20, 0.12, 0.25], dtype=np.float32)
    scene[:, :, 0] += rng.uniform(-0.10, 0.10, (24, 32))
    depth = np.full((24, 32), 9.0, dtype=np.float32)
    depth[:12] = 1.5
    kwargs = dict(wb_mode="none", black_point_pct=0.0, chroma_denoise_strength=0.0)
    plain = photo_finish(scene, **kwargs)
    protected = photo_finish(scene, depth=depth, far_desat_strength=0.8, **kwargs)
    assert np.array_equal(plain[:12], protected[:12])
    cr_plain = cv2.cvtColor(plain.astype(np.float32) / 255, cv2.COLOR_RGB2YCrCb)[12:, :, 1] - 0.5
    cr_protected = cv2.cvtColor(protected.astype(np.float32) / 255, cv2.COLOR_RGB2YCrCb)[12:, :, 1] - 0.5
    assert cr_protected.var() < cr_plain.var() * 0.2
    assert np.maximum(cr_protected, 0).mean() < np.maximum(cr_plain, 0).mean()
    assert np.array_equal(photo_finish(scene, far_desat_strength=1.0, **kwargs), plain)


def test_contrast_monotone_and_bounded() -> None:
    from seathru_studio.core_seathru.postprocess import _soft_contrast
    x = np.linspace(0, 1, 4096, dtype=np.float32)
    curve = _soft_contrast(x, 1.0)
    assert np.all(np.diff(curve) >= 0)
    assert curve[0] == 0 and curve[-1] == 1
    assert curve[1024] < x[1024] and curve[3072] > x[3072]
    ramp = np.broadcast_to(x[None, :, None], (2, len(x), 3)).copy()
    out = photo_finish(ramp, wb_mode="none", contrast_strength=1.0, chroma_denoise_strength=0)
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() <= 255
    assert np.all(np.diff(out[0, :, 0].astype(int)) >= 0)


def _check_sparse_depth_fit_stability(mode: str) -> None:
    rng = np.random.default_rng(9)
    depth = np.full((16, 20), 2.0, dtype=np.float32)
    if mode == "bimodal":
        depth[8:] = 9.0
    elif mode == "narrow":
        depth += rng.uniform(0, 1e-5, depth.shape).astype(np.float32)
    img = np.clip(rng.normal([0.03, 0.12, 0.20], 0.005, (16, 20, 3)), 0, 1).astype(np.float32)
    img[0, 0] = 0  # isolated dead pixel
    img[0, 1] = np.nan
    dark = sample_dark_pixels(img, depth, n_bins=12)
    assert all(len(z) >= 4 and np.all(np.isfinite(i)) for z, i in dark.values())
    bs = fit_backscatter(dark, n_restarts=1)
    illum = np.nan_to_num(img * 2, nan=0.1)
    illum[:, :, 0] = 1e-9  # poorly measured red illuminant
    at = fit_attenuation(illum, depth, n_restarts=1, max_samples=300)
    assert np.all(np.isfinite(bs.as_array()))
    assert np.all(np.isfinite(at.as_array()))
    assert all(np.isfinite(c.rmse) for c in bs.channels + at.channels)
    rec = recover_scene(illum, depth, at, bluewater_protect=0.35)
    assert np.all(np.isfinite(rec)) and rec.min() >= 0
    assert rec.max() <= illum.max() * 8 + 1e-5


def test_depth_calibration_handles_flat_and_nonfinite() -> None:
    flat = np.full((8, 8), 0.1, dtype=np.float32)
    flat[0, 0] = np.nan
    z = calibrate_range_map(flat, smooth_sigma=0)
    assert np.allclose(z, (1.5 + 9.0) / 2)
    with unittest.TestCase().assertRaises(ValueError):
        calibrate_range_map(np.full((4, 4), np.nan))


def test_z_clip_auto_and_explicit_precedence() -> None:
    depth = np.full((10, 10), 2.0, dtype=np.float32)
    depth[-1, -1] = 30
    direct = np.full((10, 10, 3), 0.1, dtype=np.float32)
    at = AttenParams.from_array(np.array([[0.2, 0, 0, 0]] * 3))
    plain = recover_scene(direct, depth, at)
    auto = recover_scene(direct, depth, at, auto_z_clip=True)
    explicit = recover_scene(direct, depth, at, auto_z_clip=True, z_clip=3.0)
    assert auto[-1, -1, 0] < explicit[-1, -1, 0] < plain[-1, -1, 0]
    with unittest.TestCase().assertRaises(ValueError):
        recover_scene(direct, depth, at, z_clip=-1)


def test_config_control_ranges() -> None:
    from seathru_studio.config import SeaThruConfig
    for field in ("bluewater_protect", "far_desat_strength", "far_desat_start_frac", "contrast_strength"):
        with unittest.TestCase().assertRaises(ValueError):
            SeaThruConfig(**{field: 1.1})


def _check_batch_eval_mock_depth(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "synthetic.png"
    rng = np.random.default_rng(5)
    Image.fromarray(rng.integers(5, 180, (16, 20, 3), dtype=np.uint8)).save(source)
    output = tmp_path / "batch"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root)
    env["CUDA_VISIBLE_DEVICES"] = ""
    completed = subprocess.run(
        [sys.executable, str(root / "scripts/batch_eval.py"), "--inputs", *([str(source)] * 4),
         "--mock-depth", "--debug", "--output-dir", str(output), "--chroma-denoise", "0"],
        cwd=root, env=env, capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert summary["mock_depth"] and summary["config"]["device"] == "cpu"
    assert summary["failures"] == 0 and len(summary["images"]) == 4
    assert summary["images"][0]["total_sec"] > 0
    assert "chroma_rms" in summary["images"][0]["after"]
    for filename in ("batch_montage.jpg", "01_synthetic_restored.jpg", "01_synthetic_comparison.jpg",
                     "01_synthetic_debug/synthetic_curves.png"):
        assert (output / filename).exists()
    assert "BS RMSE R/G/B" in completed.stdout
    with Image.open(output / "batch_montage.jpg") as montage:
        assert montage.size == (1280, 4 * 510)
    assert len(list(output.glob("*_restored.jpg"))) == 4


def test_pipeline_apply_wires_depth_controls() -> None:
    from seathru_studio.config import SeaThruConfig
    from seathru_studio.core_seathru.pipeline import SeaThruPipeline
    depth = np.array([[1.5, 9.0]], dtype=np.float32)
    direct = np.full((1, 2, 3), [0.002, 0.1, 0.2], dtype=np.float32)
    bs = BackscatterParams.from_array(np.zeros((3, 4)))
    at = AttenParams.from_array(np.array([[0.8, 0, 0, 0], [0.4, 0, 0, 0], [0.2, 0, 0, 0]]))
    cfg = SeaThruConfig(device="cpu", bluewater_protect=1.0, far_desat_strength=0.7,
                       contrast_strength=0.4, chroma_denoise_strength=0, wb_mode="none")
    out, _, dc, recovered = SeaThruPipeline(cfg).apply_with_params(direct, depth, bs, at)
    expected_rec = recover_scene(dc, depth, at, bluewater_protect=1.0)
    expected_out = photo_finish(expected_rec, wb_mode="none", depth=depth,
                                far_desat_strength=0.7, contrast_strength=0.4, chroma_denoise_strength=0)
    assert np.array_equal(recovered, expected_rec)
    assert np.array_equal(out, expected_out)



def test_sparse_depth_fit_stability() -> None:
    for mode in ("bimodal", "narrow", "constant"):
        _check_sparse_depth_fit_stability(mode)


def test_batch_eval_mock_depth() -> None:
    with tempfile.TemporaryDirectory() as directory:
        _check_batch_eval_mock_depth(Path(directory))


def load_tests(loader, tests, pattern):
    """Expose the existing function-style tests to stdlib unittest discovery."""
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    )
