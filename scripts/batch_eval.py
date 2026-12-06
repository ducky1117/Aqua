"""Evaluate Sea-Thru on a batch with one reusable depth estimator.

Run from the repository root: python scripts/batch_eval.py --device cuda --debug
Use --mock-depth for a deterministic CPU run without downloading model weights.
RMSE values describe fit residuals, not reference-image restoration accuracy.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from seathru_studio.config import SeaThruConfig
from seathru_studio.core_seathru.pipeline import SeaThruPipeline
from seathru_studio.depth_engine import DepthEstimator
from seathru_studio.io_layer import load_preview_srgb, save_image


DEFAULT_INPUTS = [
    Path(r"C:\ai_temp\Aqua\P5152803.ORF"),
    Path(r"C:\ai_temp\Aqua\Test\PB240615.ORF"),
    Path(r"C:\ai_temp\Aqua\Test\PB240634.ORF"),
    Path(r"C:\ai_temp\Aqua\Test\PB240667.ORF"),
]


class GradientDepthEstimator(DepthEstimator):
    """Synthetic top-to-bottom relative range; no neural model or GPU used."""

    is_disparity = False

    def predict(self, rgb_uint8: np.ndarray) -> np.ndarray:
        h, w = rgb_uint8.shape[:2]
        return np.broadcast_to(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (h, w)).copy()


def image_stats(rgb: np.ndarray, depth: np.ndarray | None = None) -> dict:
    """Display RGB and YCrCb statistics, normalized to [0, 1]."""
    x = rgb.astype(np.float32) / 255.0
    ycc = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb)
    chroma = ycc[:, :, 1:] - 0.5
    stats = {
        "rgb_mean": x.mean(axis=(0, 1)).tolist(),
        "rgb_std": x.std(axis=(0, 1)).tolist(),
        "chroma_mean": chroma.mean(axis=(0, 1)).tolist(),
        "chroma_std": chroma.std(axis=(0, 1)).tolist(),
        "chroma_rms": float(np.sqrt(np.mean(chroma ** 2))),
        "clipped_fraction": float(np.mean((rgb == 0) | (rgb == 255))),
    }
    if depth is not None:
        far = depth >= float(depth.min()) + 0.65 * float(np.ptp(depth))
        stats["far_rgb_mean"] = x[far].mean(axis=0).tolist()
        stats["far_chroma_std"] = chroma[far].std(axis=0).tolist()
        stats["far_positive_cr_rms"] = float(np.sqrt(np.mean(np.maximum(chroma[far, 0], 0.0) ** 2)))
    return stats


def comparison_row(before: np.ndarray, after: np.ndarray, label: str) -> Image.Image:
    """Fixed-size thumbnails bound montage memory for 12MP input batches."""
    row = Image.new("RGB", (1280, 510), (20, 25, 30))
    draw = ImageDraw.Draw(row)
    draw.text((12, 8), f"{label} | Before (left) / Restored (right)", fill="white")
    for x_offset, arr in ((0, before), (640, after)):
        im = Image.fromarray(arr)
        im.thumbnail((640, 480), Image.Resampling.LANCZOS)
        row.paste(im, (x_offset + (640 - im.width) // 2, 30 + (480 - im.height) // 2))
    return row


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="+", type=Path, default=DEFAULT_INPUTS)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/batch_eval"))
    p.add_argument("--max-gain", type=float, default=8.0)
    p.add_argument("--z-clip", type=float, default=None)
    p.add_argument("--auto-z-clip", action="store_true")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--bluewater-protect", type=float, default=0.35)
    p.add_argument("--far-desat", type=float, default=0.25)
    p.add_argument("--far-desat-start-frac", type=float, default=0.65)
    p.add_argument("--contrast", type=float, default=0.20)
    p.add_argument("--matrix-weight", type=float, default=0.35)
    p.add_argument("--chroma-denoise", type=float, default=6.0)
    p.add_argument("--wb-mode", choices=["gray_world", "percentile", "none"], default="gray_world")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--mock-depth", action="store_true")
    return p


def main() -> int:
    args = build_parser().parse_args()
    cfg = SeaThruConfig(
        max_gain=args.max_gain, z_clip=args.z_clip, auto_z_clip=args.auto_z_clip,
        strength=args.strength, bluewater_protect=args.bluewater_protect,
        far_desat_strength=args.far_desat, far_desat_start_frac=args.far_desat_start_frac,
        contrast_strength=args.contrast, camera_matrix_weight=args.matrix_weight,
        chroma_denoise_strength=args.chroma_denoise, wb_mode=args.wb_mode,
        device="cpu" if args.mock_depth else args.device,
    )
    pipe = SeaThruPipeline(cfg, depth_estimator=GradientDepthEstimator() if args.mock_depth else None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, records = [], []
    failures = 0
    print("| Image | Total s | BS RMSE R/G/B | Atten RMSE R/G/B | RGB mean | Chroma RMS |")
    print("|---|---:|---|---|---|---:|")
    for index, path in enumerate(args.inputs):
        # Numbering avoids collisions between equal stems from different folders.
        stem = f"{index + 1:02d}_{path.stem}"
        started = time.perf_counter()
        try:
            output = args.output_dir / f"{stem}_restored.jpg"
            result = pipe.process_image_file(path, output, args.output_dir / f"{stem}_debug" if args.debug else None)
            before = load_preview_srgb(path)
            row = comparison_row(before, result.output_rgb, path.name)
            row.save(args.output_dir / f"{stem}_comparison.jpg", quality=92)
            rows.append(row)
            bs = [c.rmse for c in result.backscatter_params.channels]
            atten = [c.rmse for c in result.atten_params.channels]
            after_stats = image_stats(result.output_rgb, result.depth)
            elapsed = time.perf_counter() - started
            records.append({
                "input": str(path), "output": str(output), "total_sec": elapsed,
                "timings_sec": result.timings_sec,
                "backscatter_rmse": bs, "attenuation_rmse": atten,
                "before": image_stats(before, result.depth), "after": after_stats,
                "depth_min_max": [float(result.depth.min()), float(result.depth.max())],
            })
            fmt = lambda values: "/".join(f"{v:.4f}" for v in values)
            print(f"| {path.name} | {elapsed:.2f} | {fmt(bs)} | {fmt(atten)} | {fmt(after_stats['rgb_mean'])} | {after_stats['chroma_rms']:.4f} |", flush=True)
            del result, before
        except Exception as exc:
            failures += 1
            records.append({"input": str(path), "error": f"{type(exc).__name__}: {exc}"})
            print(f"| {path.name} | ERROR | {type(exc).__name__}: {exc} | | | |", flush=True)
    if rows:
        montage = Image.new("RGB", (1280, 510 * len(rows)))
        for index, row in enumerate(rows):
            montage.paste(row, (0, 510 * index))
        montage.save(args.output_dir / "batch_montage.jpg", quality=92)
    summary = {"config": asdict(cfg), "mock_depth": args.mock_depth, "images": records, "failures": failures}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
