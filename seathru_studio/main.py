"""CLI entry point for Aqua (Sea-Thru Studio)."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import SeaThruConfig
from .core_seathru.backscatter import CHANNEL_NAMES
from .core_seathru.pipeline import SeaThruPipeline
from .video_pipeline import VideoSeaThruProcessor


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--z-min", type=float, default=1.5, help="Near distance in meters (default: 1.5)")
    p.add_argument("--z-max", type=float, default=9.0, help="Far distance in meters (default: 9.0)")
    p.add_argument("--n-bins", type=int, default=10, help="Depth bins for dark pixel sampling (default: 10)")
    p.add_argument("--max-gain", type=float, default=8.0, help="Max attenuation gain cap (default: 8.0)")
    p.add_argument("--z-clip", type=float, default=None, help="Optional max distance clamp for gain")
    p.add_argument("--auto-z-clip", action="store_true", help="Cap gain range at 95th depth percentile unless --z-clip is set")
    p.add_argument("--bluewater-protect", type=float, default=0.35)
    p.add_argument("--far-desat", type=float, default=0.25)
    p.add_argument("--far-desat-start-frac", type=float, default=0.65)
    p.add_argument("--contrast", type=float, default=0.20)
    p.add_argument("--strength", type=float, default=1.0, help="Restoration blend strength 0..1 (default: 1.0)")
    p.add_argument("--near-preserve-z", type=float, default=0.0, help="Near strobe protection ramp distance (m)")
    p.add_argument("--wb-mode", choices=["gray_world", "percentile", "none"], default="gray_world")
    p.add_argument("--matrix-weight", type=float, default=0.35, help="Damped camera->sRGB matrix weight 0..1 (default: 0.35)")
    p.add_argument("--chroma-denoise", type=float, default=6.0, help="Chroma denoise strength (0 to disable)")
    p.add_argument("--depth-model", type=str, default="depth-anything/Depth-Anything-V2-Small-hf")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")


def _config_from_args(args: argparse.Namespace) -> SeaThruConfig:
    return SeaThruConfig(
        z_min=args.z_min,
        z_max=args.z_max,
        n_bins=args.n_bins,
        max_gain=args.max_gain,
        z_clip=args.z_clip,
        auto_z_clip=args.auto_z_clip,
        bluewater_protect=args.bluewater_protect,
        far_desat_strength=args.far_desat,
        far_desat_start_frac=args.far_desat_start_frac,
        contrast_strength=args.contrast,
        strength=args.strength,
        near_preserve_z=args.near_preserve_z,
        wb_mode=args.wb_mode,
        camera_matrix_weight=args.matrix_weight,
        chroma_denoise_strength=args.chroma_denoise,
        depth_model_id=args.depth_model,
        device=args.device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="aqua", description="Aqua (Sea-Thru Studio) CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1) inspect
    p_insp = sub.add_parser("inspect", help="Inspect RAW linear RGB residual signal & histogram")
    p_insp.add_argument("input", type=Path, help="Input RAW file (e.g. P5152803.ORF)")
    p_insp.add_argument("-o", "--output", type=Path, default=None, help="Histogram PNG output path")
    p_insp.add_argument("--color-space", choices=["raw", "srgb"], default="raw")

    # 2) image
    p_img = sub.add_parser("image", help="Restore a single underwater photo (RAW/JPG/PNG)")
    p_img.add_argument("input", type=Path, help="Input photo path")
    p_img.add_argument("-o", "--output", type=Path, default=None, help="Output restored image path")
    p_img.add_argument("--debug-dir", type=Path, default=None, help="Save intermediate debug maps & curves")
    _add_common_args(p_img)

    # 3) video
    p_vid = sub.add_parser("video", help="Restore an underwater video via FFmpeg pipe + EMA")
    p_vid.add_argument("input", type=Path, help="Input video path")
    p_vid.add_argument("-o", "--output", type=Path, required=True, help="Output restored video path")
    p_vid.add_argument("--keyframe-interval", type=int, default=12, help="Frames between refits")
    p_vid.add_argument("--ema-alpha", type=float, default=0.08, help="EMA smoothing factor")
    p_vid.add_argument("--max-frames", type=int, default=None, help="Limit frames (for quick test)")
    p_vid.add_argument("--depth-ema", type=float, default=0.25, help="Depth EMA weight (1 disables smoothing)")
    p_vid.add_argument("--tone-ema", type=float, default=0.08, help="Tone-stat EMA weight (1 disables smoothing)")
    p_vid.add_argument("--depth-scale", type=float, default=0.5, help="Depth inference resolution scale")
    p_vid.add_argument("--crf", type=int, default=18, help="H.264 quality, 0..51")
    p_vid.add_argument("--preset", default="medium", choices=["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"])
    p_vid.add_argument("--no-interpolate", action="store_true", help="Hold endpoint parameters between keyframes")
    _add_common_args(p_vid)
    p_vid.set_defaults(max_gain=4.5, bluewater_protect=0.65, chroma_denoise=4.0)

    args = parser.parse_args()

    if args.command == "inspect":
        from scripts.inspect_orf import inspect_raw_linear

        out = args.output or (Path("outputs") / f"{args.input.stem}_linear_hist_{args.color_space}.png")
        inspect_raw_linear(args.input, out, color_space=args.color_space)
        return

    if args.command == "image":
        cfg = _config_from_args(args)
        out = args.output or (Path("outputs") / f"{args.input.stem}_seathru.jpg")
        pipe = SeaThruPipeline(cfg)
        res = pipe.process_image_file(args.input, output_path=out, debug_dir=args.debug_dir)

        print(f"Saved restored image: {out}")
        print("\n[Backscatter Params]")
        for i, cp in enumerate(res.backscatter_params.channels):
            print(
                f"  {CHANNEL_NAMES[i]}: B_inf={cp.B_inf:.4f}, beta_B={cp.beta_B:.4f}, "
                f"J'={cp.J_prime:.4f}, beta_D'={cp.beta_D_prime:.4f} (RMSE={cp.rmse:.5f})"
            )
        print("\n[Attenuation Params]")
        for i, ap in enumerate(res.atten_params.channels):
            print(
                f"  {CHANNEL_NAMES[i]}: a={ap.a:.4f}, b={ap.b:.4f}, c={ap.c:.4f}, d={ap.d:.4f} "
                f"(RMSE={ap.rmse:.5f})"
            )
        print("\n[Timings (sec)]")
        for k, v in res.timings_sec.items():
            print(f"  {k:<18}: {v:.3f}s")
        return

    if args.command == "video":
        cfg = _config_from_args(args)
        cfg.video_keyframe_interval = args.keyframe_interval
        cfg.video_ema_alpha = args.ema_alpha
        cfg.video_depth_ema_alpha = args.depth_ema
        cfg.video_tone_ema_alpha = args.tone_ema
        cfg.video_depth_scale = args.depth_scale
        cfg.video_crf = args.crf
        cfg.video_preset = args.preset
        cfg.video_interpolate = not args.no_interpolate
        cfg.__post_init__()
        proc = VideoSeaThruProcessor(cfg)
        n = proc.process_video(args.input, args.output, max_frames=args.max_frames)
        print(f"Done! Processed {n} frames -> {args.output}")


if __name__ == "__main__":
    main()
