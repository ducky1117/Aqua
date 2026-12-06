"""Inspect an Olympus .ORF (or other RAW) file in linear RGB space.

Prints per-channel residual signal statistics, saves a dual-view linear histogram
(full log-Y + low-intensity zoom), and outputs a Sea-Thru feasibility verdict.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rawpy


def inspect_raw_linear(
    path: Path,
    output_hist: Path | None = None,
    color_space: str = "raw",
) -> dict:
    """Load RAW in linear 16-bit space without WB/gamma and compute channel stats."""
    cs_map = {
        "raw": rawpy.ColorSpace.raw,
        "srgb": rawpy.ColorSpace.sRGB,
    }
    if color_space not in cs_map:
        raise ValueError(f"Unsupported color_space={color_space!r}; choose 'raw' or 'srgb'.")

    with rawpy.imread(str(path)) as raw:
        rgb16 = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            use_camera_wb=False,
            user_wb=[1.0, 1.0, 1.0, 1.0],
            output_bps=16,
            output_color=cs_map[color_space],
        )

    img = rgb16.astype(np.float32) / 65535.0
    h, w, _ = img.shape
    print(f"File: {path}")
    print(f"Resolution: {w} x {h} (Linear float32, color_space={color_space})\n")

    channels = ["Red", "Green", "Blue"]
    colors = ["red", "green", "blue"]
    stats: dict[str, dict[str, float]] = {}

    header = (
        f"{'Channel':<8} | {'Min':>8} | {'P01':>8} | {'Median':>8} | "
        f"{'Mean':>8} | {'P99':>8} | {'Max':>8} | {'Near-0(<0.005)':>14}"
    )
    print(header)
    print("-" * len(header))

    for i, name in enumerate(channels):
        ch = img[:, :, i]
        p01, med, p99 = [float(v) for v in np.percentile(ch, [1, 50, 99])]
        ch_min = float(ch.min())
        ch_mean = float(ch.mean())
        ch_max = float(ch.max())
        near_zero_pct = float(np.mean(ch < 0.005) * 100.0)
        stats[name] = {
            "min": ch_min,
            "p01": p01,
            "median": med,
            "mean": ch_mean,
            "p99": p99,
            "max": ch_max,
            "near_zero_pct": near_zero_pct,
        }
        print(
            f"{name:<8} | {ch_min:8.5f} | {p01:8.5f} | {med:8.5f} | "
            f"{ch_mean:8.5f} | {p99:8.5f} | {ch_max:8.5f} | {near_zero_pct:13.2f}%"
        )

    red = stats["Red"]
    if red["p99"] < 0.01:
        verdict = "LIMIT (신호 소실): Red P99 < 0.01 — WB 보정 + strength 조절 병행 권장"
    elif red["mean"] >= 0.015 and red["near_zero_pct"] < 20.0:
        verdict = "GOOD (양호): Red 신호 충분 — Sea-Thru 물리 복원 효과 극대화 가능"
    else:
        verdict = "CAUTION (주의): Red 신호 약함 — 원거리 max_gain 제한 + 크로마 디노이징 필수"
    print(f"\n[Verdict] {verdict}")

    if output_hist is not None:
        output_hist.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for i, (name, col) in enumerate(zip(channels, colors)):
            ch = img[:, :, i].ravel()
            axes[0].hist(
                ch, bins=256, range=(0.0, 1.0), color=col, alpha=0.45, label=name, histtype="stepfilled"
            )
            axes[1].hist(
                ch, bins=256, range=(0.0, 0.15), color=col, alpha=0.45, label=name, histtype="stepfilled"
            )

        axes[0].set_title(f"{path.name} — Full Linear Histogram (Log Y, {color_space})")
        axes[0].set_xlabel("Linear Intensity [0.0 - 1.0]")
        axes[0].set_yscale("log")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].set_title(f"{path.name} — Low-Intensity Zoom [0.0 - 0.15]")
        axes[1].set_xlabel("Linear Intensity")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_hist, dpi=150)
        plt.close(fig)
        print(f"Saved histogram: {output_hist}")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect RAW linear RGB residual signal.")
    parser.add_argument("input", type=Path, help="Path to RAW file (e.g. P5152803.ORF)")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Path to save histogram PNG (default: outputs/<stem>_linear_hist.png)",
    )
    parser.add_argument(
        "--color-space",
        choices=["raw", "srgb"],
        default="raw",
        help="rawpy output color space (default: raw)",
    )
    args = parser.parse_args()
    out_path = args.output or (Path("outputs") / f"{args.input.stem}_linear_hist_{args.color_space}.png")
    inspect_raw_linear(args.input, out_path, color_space=args.color_space)


if __name__ == "__main__":
    main()
