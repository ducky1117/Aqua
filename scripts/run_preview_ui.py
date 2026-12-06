"""Launch the Aqua Sea-Thru local web preview UI.

Examples:
    python scripts/run_preview_ui.py --port 8765
    python scripts/run_preview_ui.py --mock-depth --device cpu          # no GPU / no model download
    python scripts/run_preview_ui.py --media-dir D:/dives --media-dir D:/dives/day2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Aqua Sea-Thru Studio — local web preview UI")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p.add_argument(
        "--media-dir",
        action="append",
        type=Path,
        default=None,
        help="Directory to scan for photos (repeatable). Default: CWD and CWD/Test",
    )
    p.add_argument("--preview-max-dim", type=int, default=1280, help="Longest edge of the interactive preview cache")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Torch device for depth/illuminant")
    p.add_argument("--mock-depth", action="store_true", help="Use a fast synthetic depth estimator (CPU testing)")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: CWD/outputs)")
    p.add_argument("--max-cached", type=int, default=2, help="Number of fitted photos kept in memory (LRU)")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    import uvicorn

    from seathru_studio.ui.preview_app import MockDepthEstimator, create_app, default_media_dirs

    media_dirs = args.media_dir or default_media_dirs()
    app = create_app(
        media_dirs,
        preview_max_dim=args.preview_max_dim,
        device=args.device,
        depth_estimator=MockDepthEstimator() if args.mock_depth else None,
        output_dir=args.output_dir,
        max_cached=args.max_cached,
    )
    engine = app.state.engine
    print(f"[aqua] media dirs : {', '.join(str(d) for d in engine.media_dirs)}")
    print(f"[aqua] photos     : {len(engine.list_photos())}")
    print(f"[aqua] outputs    : {engine.output_dir}")
    print(f"[aqua] depth      : {'mock' if args.mock_depth else 'Depth Anything V2 (' + args.device + ')'}")
    unsupported = engine.capabilities()["unsupported"]
    if unsupported:
        print(f"[aqua] awaiting core support for: {', '.join(unsupported)}")
    print(f"[aqua] open http://{args.host}:{args.port}/")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
