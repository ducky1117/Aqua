"""Evaluate Sea-Thru on a batch with one reusable depth estimator.

Run from the repository root: python scripts/batch_eval.py --device cuda --debug
Use --mock-depth for a deterministic CPU run without downloading model weights.
RMSE values describe fit residuals, not reference-image restoration accuracy.

Regression metrics (per image, ``before``/``after`` in summary.json):
``rgb_p01``/``rgb_p99`` per-channel percentiles in [0, 255] (milky haze lifts p01 on all
channels; a magenta crush shows as p01 G == 0), ``zero_clip_fraction`` and
``highlight_clip_fraction`` (pixels with any channel at 0 / 255), ``dark_magenta_fraction``
(dark pixels with R-G > 0.05 and B-G > 0.02), and far-field ``far_hue_deg``,
``far_sat_mean`` and ``far_positive_cr_rms``.

``--compare-prev <dir>`` matches ``*_restored.jpg`` from an earlier run and writes
``v2_vs_v3_montage.jpg`` (Original | Previous | New) plus a delta table.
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


DARK_LUMA_FRACTION = 0.20
DARK_MAGENTA_RG = 0.05
DARK_MAGENTA_BG = 0.02
FAR_START_FRAC = 0.65


def circular_mean_hue_deg(hue_deg: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Circular mean of hue angles in [0, 360); saturation weights ignore grey pixels."""
    if hue_deg.size == 0:
        return 0.0
    rad = np.deg2rad(hue_deg.astype(np.float64))
    w = np.ones_like(rad) if weights is None or float(np.sum(weights)) <= 1e-9 else weights.astype(np.float64)
    angle = np.rad2deg(np.arctan2(np.sum(w * np.sin(rad)), np.sum(w * np.cos(rad))))
    return float(angle % 360.0)


def image_stats(rgb: np.ndarray, depth: np.ndarray | None = None) -> dict:
    """Display RGB/YCrCb/HSV statistics; RGB means normalized to [0, 1], percentiles in [0, 255]."""
    x = rgb.astype(np.float32) / 255.0
    ycc = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb)
    chroma = ycc[:, :, 1:] - 0.5
    luma = ycc[:, :, 0]
    dark = luma <= np.quantile(luma, DARK_LUMA_FRACTION)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    magenta = (r - g > DARK_MAGENTA_RG) & (b - g > DARK_MAGENTA_BG)
    stats = {
        "rgb_mean": x.mean(axis=(0, 1)).tolist(),
        "rgb_std": x.std(axis=(0, 1)).tolist(),
        "rgb_p01": np.percentile(rgb.reshape(-1, 3), 1, axis=0).astype(float).tolist(),
        "rgb_p99": np.percentile(rgb.reshape(-1, 3), 99, axis=0).astype(float).tolist(),
        "chroma_mean": chroma.mean(axis=(0, 1)).tolist(),
        "chroma_std": chroma.std(axis=(0, 1)).tolist(),
        "chroma_rms": float(np.sqrt(np.mean(chroma ** 2))),
        "clipped_fraction": float(np.mean((rgb == 0) | (rgb == 255))),
        "zero_clip_fraction": float(np.mean(np.any(rgb == 0, axis=-1))),
        "highlight_clip_fraction": float(np.mean(np.any(rgb == 255, axis=-1))),
        "dark_magenta_fraction": float(np.mean(magenta[dark])) if np.any(dark) else 0.0,
    }
    if depth is not None:
        if depth.shape[:2] != rgb.shape[:2]:
            depth = cv2.resize(depth.astype(np.float32), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        far = depth >= float(depth.min()) + FAR_START_FRAC * float(np.ptp(depth))
        hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)  # float input: H in [0, 360), S in [0, 1]
        far_sat = hsv[..., 1][far]
        stats["far_rgb_mean"] = x[far].mean(axis=0).tolist()
        stats["far_chroma_std"] = chroma[far].std(axis=0).tolist()
        stats["far_positive_cr_rms"] = float(np.sqrt(np.mean(np.maximum(chroma[far, 0], 0.0) ** 2)))
        stats["far_hue_deg"] = circular_mean_hue_deg(hsv[..., 0][far], far_sat)
        stats["far_sat_mean"] = float(far_sat.mean())
    return stats


def jsonable(value):
    """Convert numpy scalars/arrays (e.g. pipeline diagnostics) into JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist()) if value.size <= 64 else {"shape": list(value.shape), "mean": float(np.mean(value))}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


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


COMPARE_COLUMNS = ("Original", "Previous (v2)", "New (v3)")
COMPARE_METRICS = ("rgb_p01", "dark_magenta_fraction", "far_sat_mean", "far_positive_cr_rms", "chroma_rms")


def comparison_row3(images: list[np.ndarray | None], label: str) -> Image.Image:
    """Three fixed-size thumbnails: Original | Previous | New (missing column shown as a note)."""
    row = Image.new("RGB", (640 * len(COMPARE_COLUMNS), 510), (20, 25, 30))
    draw = ImageDraw.Draw(row)
    for col, (title, arr) in enumerate(zip(COMPARE_COLUMNS, images)):
        x_offset = 640 * col
        draw.text((x_offset + 12, 8), f"{label} | {title}" if col == 0 else title, fill="white")
        if arr is None:
            draw.text((x_offset + 260, 260), "(missing)", fill=(200, 120, 120))
            continue
        im = Image.fromarray(arr)
        im.thumbnail((640, 480), Image.Resampling.LANCZOS)
        row.paste(im, (x_offset + (640 - im.width) // 2, 30 + (480 - im.height) // 2))
    return row


def find_previous_output(prev_dir: Path, stem: str, source_stem: str) -> Path | None:
    """Exact numbered match first, then any ``*_<source_stem>_restored.jpg`` in ``prev_dir``."""
    exact = prev_dir / f"{stem}_restored.jpg"
    if exact.is_file():
        return exact
    matches = sorted(prev_dir.glob(f"*{source_stem}_restored.jpg"))
    return matches[0] if matches else None


def load_previous_summary(prev_dir: Path) -> dict[str, dict]:
    """Previous ``after`` stats keyed by restored filename and by input path."""
    path = prev_dir / "summary.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, dict] = {}
    for rec in data.get("images", []):
        after = rec.get("after")
        if not isinstance(after, dict):
            continue
        if rec.get("output"):
            out[Path(rec["output"]).name] = after
        if rec.get("input"):
            out.setdefault(str(rec["input"]), after)
    return out


def merge_previous_stats(summary_after: dict | None, image_after: dict) -> dict:
    """Prefer metrics recorded in the previous summary.json; fill gaps from the previous image."""
    merged = dict(image_after)
    for key, value in (summary_after or {}).items():
        if value is not None:
            merged[key] = value
    return merged


def _fmt_metric(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (list, tuple)):
        return "/".join(f"{v:.0f}" for v in value)
    return f"{value:.4f}"


def _delta(prev, new) -> str:
    if prev is None or new is None:
        return "n/a"
    if isinstance(new, (list, tuple)):
        return "/".join(f"{n - p:+.0f}" for p, n in zip(prev, new))
    return f"{new - prev:+.4f}"


def print_delta_table(deltas: list[dict]) -> None:
    print()
    print("| Image | " + " | ".join(f"{m} prev -> new (delta)" for m in COMPARE_METRICS) + " |")
    print("|---|" + "---|" * len(COMPARE_METRICS))
    for d in deltas:
        cells = []
        for m in COMPARE_METRICS:
            prev, new = d["previous"].get(m), d["new"].get(m)
            cells.append(f"{_fmt_metric(prev)} -> {_fmt_metric(new)} ({_delta(prev, new)})")
        print(f"| {d['image']} | " + " | ".join(cells) + " |", flush=True)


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
    p.add_argument("--compare-prev", type=Path, default=None,
                   help="Earlier output dir (e.g. outputs/gate1_batch_v2) for a 3-column v2-vs-v3 montage")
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
    compare_rows, deltas = [], []
    prev_summary = load_previous_summary(args.compare_prev) if args.compare_prev else {}
    if args.compare_prev and not args.compare_prev.is_dir():
        print(f"warning: --compare-prev directory not found: {args.compare_prev}", flush=True)
    failures = 0
    print("| Image | Total s | BS RMSE R/G/B | Atten RMSE R/G/B | RGB mean | Chroma RMS | p01 R/G/B | Dark magenta |")
    print("|---|---:|---|---|---|---:|---|---:|")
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
            record = {
                "input": str(path), "output": str(output), "total_sec": elapsed,
                "timings_sec": result.timings_sec,
                "backscatter_rmse": bs, "attenuation_rmse": atten,
                "before": image_stats(before, result.depth), "after": after_stats,
                "depth_min_max": [float(result.depth.min()), float(result.depth.max())],
                "diagnostics": jsonable(getattr(result, "diagnostics", None) or {}),
            }
            if args.compare_prev:
                prev_path = find_previous_output(args.compare_prev, stem, path.stem)
                prev_rgb = load_preview_srgb(prev_path) if prev_path is not None else None
                prev_stats = None
                if prev_rgb is not None:
                    recorded = prev_summary.get(prev_path.name) or prev_summary.get(str(path))
                    prev_stats = merge_previous_stats(recorded, image_stats(prev_rgb, result.depth))
                compare_rows.append(comparison_row3([before, prev_rgb, result.output_rgb], path.name))
                deltas.append({"image": path.name, "previous_output": str(prev_path) if prev_path else None,
                               "previous": {m: (prev_stats or {}).get(m) for m in COMPARE_METRICS},
                               "new": {m: after_stats.get(m) for m in COMPARE_METRICS}})
                record["compare_prev"] = deltas[-1]
            records.append(record)
            fmt = lambda values: "/".join(f"{v:.4f}" for v in values)
            p01 = "/".join(f"{v:.0f}" for v in after_stats["rgb_p01"])
            print(f"| {path.name} | {elapsed:.2f} | {fmt(bs)} | {fmt(atten)} | {fmt(after_stats['rgb_mean'])} | "
                  f"{after_stats['chroma_rms']:.4f} | {p01} | {after_stats['dark_magenta_fraction']:.4f} |", flush=True)
            del result, before
        except Exception as exc:
            failures += 1
            records.append({"input": str(path), "error": f"{type(exc).__name__}: {exc}"})
            print(f"| {path.name} | ERROR | {type(exc).__name__}: {exc} | | | | | |", flush=True)
    if rows:
        montage = Image.new("RGB", (1280, 510 * len(rows)))
        for index, row in enumerate(rows):
            montage.paste(row, (0, 510 * index))
        montage.save(args.output_dir / "batch_montage.jpg", quality=92)
    if compare_rows:
        width = compare_rows[0].width
        montage = Image.new("RGB", (width, 510 * len(compare_rows)))
        for index, row in enumerate(compare_rows):
            montage.paste(row, (0, 510 * index))
        montage.save(args.output_dir / "v2_vs_v3_montage.jpg", quality=92)
        print_delta_table(deltas)
    summary = {"config": asdict(cfg), "mock_depth": args.mock_depth, "images": records, "failures": failures}
    if args.compare_prev:
        summary["compare_prev"] = {"dir": str(args.compare_prev), "metrics": list(COMPARE_METRICS), "images": deltas}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
