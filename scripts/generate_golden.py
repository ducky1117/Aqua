"""Dump golden Python-reference fixtures for the Rust parity harness (Shared Parity Contract).

Runs the frozen ``SeaThruPipeline.process_image_file`` (``v0.1-python-ref``) unchanged and
captures every intermediate stage. The image loaders and the depth estimator are wrapped
(not reimplemented) so ``linear_rgb``/``preview_srgb``/``depth_raw`` are byte-identical to
what the pipeline consumed.

Output layout (``--output-dir``, one directory per input)::

    meta.json              input, width, height, config, timings_sec{..., total},
                           camera_matrix (3x3 | null), backscatter_params[3], atten_params[3],
                           diagnostics{gain_cap_fraction, water_mask_mean}, depth_source, arrays
    linear_rgb.npy         float32 [H, W, 3]   linear camera RGB (stage 1 input)
    preview_srgb.png       uint8   [H, W, 3]   sRGB preview (depth input, post-WB water blend)
    depth_raw.npy          float32 [H, W]      raw relative disparity before calibration (extra)
    depth.npy              float32 [H, W]      calibrated range map z (m)
    backscatter.npy        float32 [H, W, 3]
    direct_signal.npy      float32 [H, W, 3]
    illuminant.npy         float32 [H, W, 3]
    recovered_linear.npy   float32 [H, W, 3]
    final_srgb.png         uint8   [H, W, 3]   lossless final output

All ``.npy`` files are NPY format v1.0, little-endian ``<f4``, C-contiguous, uncompressed.

Config defaults equal the ``python -m seathru_studio image`` CLI (e.g. ``contrast_strength``
0.20); the full serialized config is in ``meta.json`` for the Rust side to replay.

``--mock-depth`` replaces Depth Anything with a deterministic disparity ramp (CPU only)::

    raw_disparity[y, x] = 0.2 + 0.8 * y / (H - 1) + 0.05 * x / (W - 1)

Examples
--------
python scripts/generate_golden.py P5152803.ORF --output-dir tests/parity/golden/P5152803
python scripts/generate_golden.py Test/PB2406*.ORF --output-dir tests/parity/golden   # one subdir per input
python scripts/generate_golden.py synth.png --mock-depth --device cpu --max-dim 256 --output-dir out/g
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seathru_studio.core_seathru import pipeline as pipeline_mod  # noqa: E402
from seathru_studio.core_seathru.backscatter import CHANNEL_NAMES  # noqa: E402
from seathru_studio.core_seathru.pipeline import SeaThruPipeline  # noqa: E402
from seathru_studio.depth_engine import DepthEstimator  # noqa: E402
from seathru_studio.main import _add_common_args, _config_from_args  # noqa: E402

NPY_STAGES = ("linear_rgb", "depth_raw", "depth", "backscatter", "direct_signal",
              "illuminant", "recovered_linear")
PNG_STAGES = ("preview_srgb", "final_srgb")
MOCK_DEPTH_FORMULA = "raw_disparity[y,x] = 0.2 + 0.8*y/(H-1) + 0.05*x/(W-1)"


class MockGradientDepth(DepthEstimator):
    """Deterministic disparity ramp: bottom rows near, top rows far (trivial to port to Rust)."""

    is_disparity = True
    model_id = "mock://gradient"

    def predict(self, rgb_uint8: np.ndarray) -> np.ndarray:
        h, w = rgb_uint8.shape[:2]
        y = np.arange(h, dtype=np.float32)[:, None] / np.float32(max(h - 1, 1))
        x = np.arange(w, dtype=np.float32)[None, :] / np.float32(max(w - 1, 1))
        return (np.float32(0.2) + np.float32(0.8) * y + np.float32(0.05) * x).astype(np.float32)


class CapturingDepth(DepthEstimator):
    """Delegating estimator that records the raw disparity fed to ``calibrate_range_map``."""

    def __init__(self, inner: DepthEstimator) -> None:
        self.inner = inner
        self.is_disparity = inner.is_disparity
        self.raw: np.ndarray | None = None

    def predict(self, rgb_uint8: np.ndarray) -> np.ndarray:
        self.raw = np.asarray(self.inner.predict(rgb_uint8), dtype=np.float32)
        return self.raw


def resize_max_dim(img: np.ndarray, max_dim: int | None) -> np.ndarray:
    """INTER_AREA downscale so max(H, W) <= max_dim (no-op when None or already small)."""
    if max_dim is None:
        return img
    import cv2

    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    s = max_dim / float(max(h, w))
    size = (max(1, int(round(w * s))), max(1, int(round(h * s))))
    out = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return out.astype(img.dtype, copy=False)


def save_npy_v1(path: Path, arr: np.ndarray) -> None:
    """Write an uncompressed NPY v1.0 little-endian float32 C-order array."""
    a = np.ascontiguousarray(arr, dtype="<f4")
    with open(path, "wb") as f:
        np.lib.format.write_array(f, a, version=(1, 0), allow_pickle=False)


def save_png(path: Path, rgb_u8: np.ndarray) -> None:
    from PIL import Image

    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG", compress_level=6)


def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("inputs", nargs="+", help="Input image(s): RAW/JPG/PNG; globs allowed")
    p.add_argument("--output-dir", type=Path, required=True,
                   help="Golden dir (single input) or parent dir with one subdir per input stem")
    p.add_argument("--mock-depth", action="store_true", help="Deterministic gradient depth (no model)")
    p.add_argument("--max-dim", type=int, default=None, help="Downscale tiny test fixtures (default: full res)")
    _add_common_args(p)  # identical defaults to `python -m seathru_studio image`
    return p


def generate_one(input_path: Path, out_dir: Path, args: argparse.Namespace) -> dict:
    cfg = _config_from_args(args)
    inner = MockGradientDepth() if args.mock_depth else None
    pipe = SeaThruPipeline(cfg)
    capture = CapturingDepth(inner if inner is not None else pipe.depth_estimator)
    pipe._depth_estimator = capture

    captured: dict = {}
    orig_linear, orig_preview, orig_matrix = (
        pipeline_mod.load_linear_image, pipeline_mod.load_preview_srgb, pipeline_mod.get_camera_to_srgb_matrix)

    def linear_hook(path, *a, **kw):
        arr = resize_max_dim(orig_linear(path, *a, **kw), args.max_dim).astype(np.float32, copy=False)
        captured["linear_rgb"] = arr
        return arr

    def preview_hook(path, *a, **kw):
        arr = resize_max_dim(orig_preview(path, *a, **kw), args.max_dim)
        captured["preview_srgb"] = arr
        return arr

    def matrix_hook(path, *a, **kw):
        m = orig_matrix(path, *a, **kw)
        captured["camera_matrix"] = m
        return m

    t0 = time.perf_counter()
    with ExitStack() as st:
        st.enter_context(mock.patch.object(pipeline_mod, "load_linear_image", linear_hook))
        st.enter_context(mock.patch.object(pipeline_mod, "load_preview_srgb", preview_hook))
        st.enter_context(mock.patch.object(pipeline_mod, "get_camera_to_srgb_matrix", matrix_hook))
        res = pipe.process_image_file(input_path)
    total = time.perf_counter() - t0

    lin, prev = captured["linear_rgb"], captured["preview_srgb"]
    h, w = lin.shape[:2]
    if prev.shape[:2] != (h, w):
        raise RuntimeError(f"preview {prev.shape[:2]} and linear {(h, w)} sizes differ")

    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "linear_rgb": lin,
        "depth_raw": capture.raw,
        "depth": res.depth,
        "backscatter": res.backscatter_map,
        "direct_signal": res.direct_signal,
        "illuminant": res.illuminant,
        "recovered_linear": res.recovered_linear,
    }
    for name in NPY_STAGES:
        save_npy_v1(out_dir / f"{name}.npy", arrays[name])
    save_png(out_dir / "preview_srgb.png", prev)
    save_png(out_dir / "final_srgb.png", res.output_rgb)

    timings = {k: float(v) for k, v in res.timings_sec.items()}
    timings["total"] = float(total)
    cm = captured.get("camera_matrix")
    meta = {
        "contract_version": 1,
        "reference": "v0.1-python-ref",
        "producer": "python",
        "input": str(input_path),
        "width": int(w),
        "height": int(h),
        "max_dim": args.max_dim,
        "depth_source": MockGradientDepth.model_id if args.mock_depth else cfg.depth_model_id,
        "mock_depth_formula": MOCK_DEPTH_FORMULA if args.mock_depth else None,
        "config": _jsonable(dataclasses.asdict(cfg)),
        "timings_sec": timings,
        "camera_matrix": None if cm is None else np.asarray(cm, np.float64).tolist(),
        "backscatter_params": [
            {"channel": CHANNEL_NAMES[i], "B_inf": float(c.B_inf), "beta_B": float(c.beta_B),
             "J_prime": float(c.J_prime), "beta_D_prime": float(c.beta_D_prime), "rmse": float(c.rmse)}
            for i, c in enumerate(res.backscatter_params.channels)
        ],
        "atten_params": [
            {"channel": CHANNEL_NAMES[i], "a": float(c.a), "b": float(c.b), "c": float(c.c),
             "d": float(c.d), "rmse": float(c.rmse)}
            for i, c in enumerate(res.atten_params.channels)
        ],
        "diagnostics": {
            "gain_cap_fraction": [float(v) for v in res.diagnostics["gain_cap_fraction"]],
            "water_mask_mean": float(res.diagnostics["water_mask_mean"]),
        },
        "arrays": {
            **{n: {"file": f"{n}.npy", "dtype": "<f4", "shape": list(arrays[n].shape)} for n in NPY_STAGES},
            **{n: {"file": f"{n}.png", "dtype": "uint8", "shape": [int(h), int(w), 3]} for n in PNG_STAGES},
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def expand_inputs(items: list[str]) -> list[Path]:
    out: list[Path] = []
    for it in items:
        hits = sorted(glob.glob(it)) if any(ch in it for ch in "*?[") else [it]
        if not hits:
            raise FileNotFoundError(f"No inputs match {it}")
        out.extend(Path(h) for h in hits)
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inputs = expand_inputs(args.inputs)
    multi = len(inputs) > 1
    for inp in inputs:
        out_dir = args.output_dir / inp.stem if multi else args.output_dir
        print(f"[golden] {inp} -> {out_dir}")
        meta = generate_one(inp, out_dir, args)
        t = meta["timings_sec"]
        print(f"  {meta['width']}x{meta['height']}  depth={meta['depth_source']}  total={t['total']:.2f}s  "
              + "  ".join(f"{k}={v:.2f}s" for k, v in t.items() if k != "total"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
