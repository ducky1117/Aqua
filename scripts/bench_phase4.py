"""Gate 4 benchmark harness: Python vs Rust (CPU / DirectML) photo + video speed and QA report.

Subcommands
-----------
``image``  For every provider (``--providers cpu directml``) run ``aqua-rs image`` on each
           input RAW with ``--dump-stages`` into ``<out>/rust_<provider>/<stem>/``, then compare
           against the Python golden dumps (``tests/parity/golden/<stem>/``) exactly like
           ``compare_py_rust.py --batch --align-crop`` (RAW active-area crop alignment), writing
           ``parity_<provider>.json`` and diff panels in ``<out>/diffs_<provider>/``. The report
           holds a per-stage timing table (Python GPU vs each Rust provider, from ``meta.json``
           ``timings_sec``) and a pixel-aligned PSNR / SSIM / MAE table.
``video``  Run ``aqua-rs video`` on each clip (``--provider directml`` or ``cpu``), time it,
           run ``scripts/video_qa.py report`` on the restored clip and compare against the
           Python v2 results (``outputs/gate2_results_v2/<stem>/video_qa_summary.json``):
           speed (fps, seconds, speedup vs Python fps), frame-count match, temporal flicker
           (Delta-E76 mean/p95, |d2 L*| mean, L* pumping std) and colour health (dark magenta,
           blue hue mean / circular std, blue saturation, clipping).

Both write ``<out>/gate4_<image|video>_report.md`` and ``.json`` (``--out-dir``, default
``outputs/gate4_reports``) and print the Markdown.

Testing hooks: ``--aqua-rs`` takes a whole command prefix (e.g. ``--aqua-rs python fake.py``),
``--dry-run`` prints the commands without executing anything and reports from whatever
artifacts already exist, and ``--skip-run`` / ``--skip-qa`` reuse existing dumps / QA summaries.
``run_image_bench`` / ``run_video_bench`` also accept a ``runner`` callable.

Examples
--------
python scripts/bench_phase4.py image --providers cpu directml --model models/depth_anything_v2_small.onnx
python scripts/bench_phase4.py video --provider directml --model models/depth_anything_v2_small.onnx
python scripts/bench_phase4.py image --dry-run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AQUA_RS = REPO_ROOT / "rust_aqua" / "target" / "release" / "aqua-rs.exe"
DEFAULT_MODEL = Path("models") / "depth_anything_v2_small.onnx"
DEFAULT_INPUTS = ("P5152803.ORF", "Test/PB240615.ORF", "Test/PB240634.ORF", "Test/PB240667.ORF")
DEFAULT_CLIPS = ("outputs/gate2_clips/shark_0826_10s.mp4", "outputs/gate2_clips/shark_0828_10s.mp4")
DEFAULT_GOLDEN = Path("tests") / "parity" / "golden"
DEFAULT_PY_VIDEO = Path("outputs") / "gate2_results_v2"
DEFAULT_OUT = Path("outputs") / "gate4_reports"
# Python v2 pipeline throughput measured in Gate 2 (used when the summary has no timing).
PYTHON_VIDEO_FPS = {"shark_0826_10s": 0.84, "shark_0828_10s": 0.88}
TIMING_KEYS = ("load", "depth", "backscatter", "illuminant", "attenuation_fit", "recover_and_post", "total")
PROVIDER_LABEL = {"cpu": "Rust CPU", "directml": "Rust DirectML", "cuda": "Rust CUDA"}

Runner = Callable[[list[str]], subprocess.CompletedProcess]


def _load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def compare_module():
    return _load_module("compare_py_rust", REPO_ROOT / "tests" / "parity" / "compare_py_rust.py")


def subprocess_runner(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def timed_run(cmd: list[str], runner: Runner) -> dict:
    t0 = time.perf_counter()
    proc = runner(cmd)
    elapsed = time.perf_counter() - t0
    out = {"cmd": cmd, "returncode": proc.returncode, "wall_sec": elapsed}
    if proc.returncode != 0:
        tail = ((proc.stderr or "") + (proc.stdout or "")).strip().splitlines()[-15:]
        out["error_tail"] = tail
    reported = _last_json_line(proc.stdout or "")
    if reported is not None:
        out["reported"] = reported
    return out


def _last_json_line(text: str) -> dict | None:
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                v = json.loads(line)
            except json.JSONDecodeError:
                continue
            return v if isinstance(v, dict) else None
    return None


def _num(v):
    """JSON-report numbers: compare_py_rust writes infinities as strings."""
    if isinstance(v, str):
        return {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}.get(v)
    return v


def _f(v, fmt="{:.3f}") -> str:
    v = _num(v)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float) and math.isinf(v):
        return "inf"
    return fmt.format(v)


def _get(d: dict | None, *path):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def write_report(out_dir: Path, stem: str, report: dict, markdown: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md, js = out_dir / f"{stem}.md", out_dir / f"{stem}.json"
    md.write_text(markdown + "\n", encoding="utf-8")
    js.write_text(json.dumps(compare_module()._json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return md, js


# --------------------------------------------------------------------------------------
# Image benchmark
# --------------------------------------------------------------------------------------
def image_command(aqua_rs: Sequence[str], input_path: Path, out_dir: Path, provider: str,
                  model: Path | None, threads: int | None, extra: Sequence[str]) -> tuple[list[str], Path]:
    stem = Path(input_path).stem
    dump = out_dir / f"rust_{provider}" / stem
    cmd = [*aqua_rs, "image", str(input_path), "-o", str(out_dir / f"rust_{provider}" / f"{stem}_rust.jpg")]
    cmd += ["--model", str(model)] if model else ["--mock-depth"]
    cmd += ["--provider", provider, "--dump-stages", str(dump)]
    if threads:
        cmd += ["--threads", str(threads)]
    return cmd + list(extra), dump


def build_image_report(parity: dict[str, dict], runs: dict[str, dict] | None = None) -> dict:
    """Aggregate per-provider ``compare_batch`` reports into timing + parity tables.

    ``parity`` maps provider -> batch report (as returned by ``compare_batch`` or loaded from
    its JSON). ``runs`` maps provider -> {sample: timed_run dict} (optional).
    """
    runs = runs or {}
    providers = list(parity)
    samples = sorted({n for rep in parity.values() for n in rep.get("samples", {})})
    timing: dict[str, dict] = {}
    for n in samples:
        rows = {}
        for k in TIMING_KEYS:
            row = {"python_gpu": None}
            for p in providers:
                t = _get(parity[p], "samples", n, "timings", k) or {}
                if row["python_gpu"] is None and t.get("py_sec") is not None:
                    row["python_gpu"] = t["py_sec"]
                row[p] = t.get("rust_sec")
            for p in providers:
                row[f"speedup_{p}"] = (row["python_gpu"] / row[p]) if (row["python_gpu"] and row[p]) else None
            rows[k] = row
        timing[n] = rows
    mean_timing = {}
    for k in TIMING_KEYS:
        row = {}
        for col in ("python_gpu", *providers):
            vals = [timing[n][k][col] for n in samples if timing[n][k][col] is not None]
            row[col] = sum(vals) / len(vals) if vals else None
        for p in providers:
            row[f"speedup_{p}"] = (row["python_gpu"] / row[p]) if (row["python_gpu"] and row[p]) else None
        mean_timing[k] = row
    quality: dict[str, dict] = {}
    for n in samples:
        quality[n] = {}
        for p in providers:
            s = _get(parity[p], "samples", n)
            run = _get(runs, p, n) or {}
            if s is None:
                quality[n][p] = None
                continue
            f = s.get("final_srgb") or {}
            errors = list(s.get("errors", []))
            if run.get("returncode", 0) != 0:
                errors.insert(0, f"aqua-rs exited {run['returncode']}: " + " / ".join(run.get("error_tail", [])[-3:]))
            quality[n][p] = {
                "psnr_db": _num(f.get("psnr_db")), "ssim": f.get("ssim"), "mae": f.get("mae"),
                "max_abs_err": f.get("max_abs_err"), "crop_alignment": s.get("crop_alignment"),
                "depth_pearson_r": _get(s, "stages", "depth", "pearson_r"),
                "errors": errors, "passed": bool(s.get("passed")) and run.get("returncode", 0) == 0,
                "wall_sec": run.get("wall_sec"),
            }
    return {"kind": "image", "providers": providers, "samples": samples, "timing": timing,
            "mean_timing": mean_timing, "quality": quality,
            "summary": {p: parity[p].get("summary") for p in providers},
            "passed": bool(samples) and all(q is not None and q["passed"]
                                             for n in samples for q in quality[n].values())}


def _timing_table(rows: dict, providers: Sequence[str]) -> list[str]:
    head = ["stage", "Python GPU s"] + [f"{PROVIDER_LABEL.get(p, p)} s" for p in providers] \
        + [f"speedup {PROVIDER_LABEL.get(p, p)}" for p in providers]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for k in TIMING_KEYS:
        r = rows.get(k, {})
        cells = [k, _f(r.get("python_gpu"))] + [_f(r.get(p)) for p in providers] \
            + [_f(r.get(f"speedup_{p}"), "{:.2f}x") for p in providers]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def format_image_markdown(rep: dict) -> str:
    providers = rep["providers"]
    lines = ["# Gate 4 image benchmark: Python vs Rust", "",
             f"Providers: {', '.join(PROVIDER_LABEL.get(p, p) for p in providers)} | samples: {len(rep['samples'])}",
             "", "## Mean per-stage timing (seconds)", ""]
    lines += _timing_table(rep["mean_timing"], providers) + [""]
    lines += ["## Pixel-aligned end-to-end parity (final sRGB)", "",
              "| sample | provider | crop dy,dx | PSNR dB | SSIM | MAE | max err | depth r | wall s | result |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for n in rep["samples"]:
        for p in providers:
            q = rep["quality"][n][p]
            if q is None:
                lines.append(f"| {n} | {PROVIDER_LABEL.get(p, p)} | - | - | - | - | - | - | - | MISSING |")
                continue
            al = q["crop_alignment"]
            crop = f"{al['dy']},{al['dx']}" if al else "-"
            lines.append(f"| {n} | {PROVIDER_LABEL.get(p, p)} | {crop} | {_f(q['psnr_db'], '{:.2f}')} | "
                         f"{_f(q['ssim'], '{:.4f}')} | {_f(q['mae'], '{:.3f}')} | {_f(q['max_abs_err'], '{}')} | "
                         f"{_f(q['depth_pearson_r'], '{:.4f}')} | {_f(q['wall_sec'], '{:.2f}')} | "
                         f"{'PASS' if q['passed'] else 'FAIL'} |")
    lines.append("")
    for n in rep["samples"]:
        lines += [f"### {n} per-stage timing", ""] + _timing_table(rep["timing"][n], providers) + [""]
        for p in providers:
            q = rep["quality"][n][p]
            for e in (q or {}).get("errors", []):
                lines.append(f"ERROR [{p}] {e}")
    lines.append(f"IMAGE BENCH RESULT: {'PASS' if rep['passed'] else 'FAIL'}")
    return "\n".join(lines)


def run_image_bench(args: argparse.Namespace, runner: Runner = subprocess_runner) -> dict:
    cmp = compare_module()
    out_dir = Path(args.out_dir)
    parity, runs = {}, {}
    for p in args.providers:
        runs[p] = {}
        for inp in args.inputs:
            cmd, dump = image_command(args.aqua_rs, Path(inp), out_dir, p, args.model, args.threads, args.rust_arg)
            if args.dry_run:
                print("DRY-RUN:", subprocess.list2cmdline(cmd))
                continue
            if args.skip_run:
                continue
            dump.mkdir(parents=True, exist_ok=True)
            print(f"[image:{p}] {Path(inp).name} ...", file=sys.stderr, flush=True)
            runs[p][Path(inp).stem] = r = timed_run(cmd, runner)
            if r["returncode"] != 0:
                print(f"[image:{p}] {Path(inp).name} failed (rc={r['returncode']})", file=sys.stderr)
        rust_root = out_dir / f"rust_{p}"
        if not rust_root.is_dir() or not Path(args.golden_dir).is_dir():
            parity[p] = {"samples": {}, "summary": None, "passed": False}
            continue
        rep = cmp.compare_batch(Path(args.golden_dir), rust_root, args.min_psnr, args.min_ssim,
                                out_dir / f"diffs_{p}", align_crop=True, align_max_margin=args.align_max_margin)
        wanted = {Path(i).stem for i in args.inputs}
        rep["samples"] = {k: v for k, v in rep["samples"].items() if k in wanted}
        cmp.write_json(rep, out_dir / f"parity_{p}.json")
        parity[p] = rep
    report = build_image_report(parity, runs)
    report["runs"] = runs
    report["golden_dir"] = str(args.golden_dir)
    md = format_image_markdown(report)
    write_report(out_dir, "gate4_image_report", report, md)
    print(md)
    return report


# --------------------------------------------------------------------------------------
# Video benchmark
# --------------------------------------------------------------------------------------
def video_command(aqua_rs: Sequence[str], clip: Path, out_path: Path, provider: str,
                  model: Path | None, threads: int | None, extra: Sequence[str]) -> list[str]:
    cmd = [*aqua_rs, "video", str(clip), "-o", str(out_path)]
    cmd += ["--model", str(model)] if model else ["--mock-depth"]
    cmd += ["--provider", provider]
    if threads:
        cmd += ["--threads", str(threads)]
    return cmd + list(extra)


def qa_metrics(summary: dict | None, track: str = "restored") -> dict | None:
    """Flatten the speed-independent QA fields of a ``video_qa_summary.json`` track."""
    if not summary:
        return None
    m = _get(summary, "metrics", track) or {}
    return {
        "frame_count": _get(summary, track, "frame_count"),
        "delta_e76_mean": _get(m, "delta_e76", "mean"),
        "delta_e76_p95": _get(m, "delta_e76", "p95"),
        "luma_jitter_mean": _get(m, "luma_jitter", "mean"),
        "L_pumping_std": m.get("L_pumping_std"),
        "dark_magenta_fraction": _get(m, "dark_magenta_fraction", "mean"),
        "blue_hue_mean_deg": _get(m, "blue_hue_deg", "mean"),
        "blue_hue_circular_std_deg": m.get("blue_hue_circular_std_deg"),
        "blue_sat_mean": _get(m, "blue_sat_mean", "mean"),
        "zero_clip_fraction": _get(m, "zero_clip_fraction", "mean"),
        "highlight_clip_fraction": _get(m, "highlight_clip_fraction", "mean"),
        "flicker_ratio": summary.get("flicker_ratio") if track == "restored" else None,
        "flag": _get(summary, "flags", "overall") if track == "restored" else None,
    }


def python_fps_from_summary(summary: dict | None) -> float | None:
    for path in (("processing", "fps"), ("pipeline", "fps"), ("timing", "fps"), ("processing_fps",)):
        v = _get(summary, *path)
        if isinstance(v, (int, float)) and v > 0:
            return float(v)
    return None


def build_video_report(clips: dict[str, dict], provider: str) -> dict:
    """``clips`` maps clip stem -> {"python_summary", "rust_summary", "rust_wall_sec",
    "python_fps", "rust_reported"} (any may be None)."""
    rows = {}
    for stem, c in clips.items():
        py_sum, rs_sum = c.get("python_summary"), c.get("rust_summary")
        orig = qa_metrics(py_sum or rs_sum, "original")
        py, rs = qa_metrics(py_sum), qa_metrics(rs_sum)
        n_orig = (orig or {}).get("frame_count")
        py_fps = c.get("python_fps") or python_fps_from_summary(py_sum)
        if py is not None:
            n_py = py["frame_count"] or n_orig
            py["fps"] = py_fps
            py["seconds"] = (n_py / py_fps) if (n_py and py_fps) else None
        if rs is not None:
            n_rs = rs["frame_count"] or _get(c, "rust_reported", "frames")
            wall = c.get("rust_wall_sec")
            rs["seconds"] = wall
            rs["fps"] = (n_rs / wall) if (n_rs and wall) else _get(c, "rust_reported", "fps")
            rs["speedup_vs_python"] = (rs["fps"] / py_fps) if (rs["fps"] and py_fps) else None
            rs["frame_count_match"] = (n_rs == n_orig) if (n_rs is not None and n_orig is not None) else None
        if py is not None:
            py["frame_count_match"] = (py["frame_count"] == n_orig) if (py["frame_count"] is not None
                                                                         and n_orig is not None) else None
        rows[stem] = {"original": orig, "python": py, "rust": rs, "rust_error": c.get("rust_error")}
    ok = [r["rust"] for r in rows.values()]
    return {"kind": "video", "provider": provider, "clips": rows,
            "passed": bool(rows) and all(r is not None and r.get("frame_count_match") is not False
                                         and r.get("flag") != "fail" for r in ok)}


VIDEO_COLUMNS = (
    ("frames", "frame_count", "{}"), ("match", "frame_count_match", None), ("seconds", "seconds", "{:.1f}"),
    ("fps", "fps", "{:.2f}"), ("speedup", "speedup_vs_python", "{:.1f}x"),
    ("dE76 mean", "delta_e76_mean", "{:.3f}"), ("dE76 p95", "delta_e76_p95", "{:.3f}"),
    ("abs d2L* mean", "luma_jitter_mean", "{:.3f}"), ("L* pump std", "L_pumping_std", "{:.3f}"),
    ("dark magenta", "dark_magenta_fraction", "{:.4f}"), ("blue hue deg", "blue_hue_mean_deg", "{:.1f}"),
    ("hue circ std", "blue_hue_circular_std_deg", "{:.2f}"), ("blue sat", "blue_sat_mean", "{:.3f}"),
    ("zero clip", "zero_clip_fraction", "{:.4f}"), ("hi clip", "highlight_clip_fraction", "{:.4f}"),
    ("flicker ratio", "flicker_ratio", "{:.2f}"), ("QA flag", "flag", "{}"),
)


def format_video_markdown(rep: dict) -> str:
    label = PROVIDER_LABEL.get(rep["provider"], rep["provider"])
    head = ["clip", "pipeline"] + [c[0] for c in VIDEO_COLUMNS]
    lines = [f"# Gate 4 video benchmark: Python v2 vs {label}", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for stem, r in rep["clips"].items():
        for name, key in (("Original", "original"), ("Python v2", "python"), (label, "rust")):
            m = r[key]
            if m is None:
                lines.append(f"| {stem} | {name} | " + " | ".join("-" for _ in VIDEO_COLUMNS) + " |")
                continue
            cells = []
            for _, field, fmt in VIDEO_COLUMNS:
                v = m.get(field)
                if fmt is None:
                    cells.append("-" if v is None else ("yes" if v else "NO"))
                else:
                    cells.append(_f(v, fmt))
            lines.append(f"| {stem} | {name} | " + " | ".join(cells) + " |")
    lines.append("")
    for stem, r in rep["clips"].items():
        if r.get("rust_error"):
            lines.append(f"ERROR [{stem}] " + " / ".join(r["rust_error"]))
    lines.append(f"VIDEO BENCH RESULT: {'PASS' if rep['passed'] else 'FAIL'}")
    return "\n".join(lines)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def run_video_bench(args: argparse.Namespace, runner: Runner = subprocess_runner) -> dict:
    out_dir = Path(args.out_dir)
    fps_override = dict(PYTHON_VIDEO_FPS)
    for item in args.python_fps or []:
        k, _, v = item.partition("=")
        fps_override[k] = float(v)
    clips = {}
    for clip in map(Path, args.clips):
        stem = clip.stem
        work = out_dir / f"video_{args.provider}" / stem
        restored = work / f"{stem}_rust_{args.provider}.mp4"
        timing_file = work / "rust_run.json"
        cmd = video_command(args.aqua_rs, clip, restored, args.provider, args.model, args.threads, args.rust_arg)
        qa_cmd = [sys.executable, str(REPO_ROOT / "scripts" / "video_qa.py"), "report", "--original", str(clip),
                  "--restored", str(restored), "--output-dir", str(work)]
        run = _read_json(timing_file)
        if args.dry_run:
            print("DRY-RUN:", subprocess.list2cmdline(cmd))
            print("DRY-RUN:", subprocess.list2cmdline(qa_cmd))
        else:
            if not args.skip_run:
                work.mkdir(parents=True, exist_ok=True)
                print(f"[video:{args.provider}] {clip.name} ...", file=sys.stderr, flush=True)
                run = timed_run(cmd, runner)
                timing_file.write_text(json.dumps(run, indent=2), encoding="utf-8")
            if not args.skip_qa and restored.exists() and (run or {}).get("returncode", 0) == 0:
                qa = runner(qa_cmd)
                if qa.returncode != 0:
                    print(f"[video:{args.provider}] video_qa failed for {clip.name}", file=sys.stderr)
        clips[stem] = {
            "python_summary": _read_json(Path(args.python_results) / stem / "video_qa_summary.json"),
            "rust_summary": _read_json(work / "video_qa_summary.json"),
            "rust_wall_sec": (run or {}).get("wall_sec"),
            "rust_reported": (run or {}).get("reported"),
            "rust_error": (run or {}).get("error_tail"),
            "python_fps": fps_override.get(stem),
        }
    report = build_video_report(clips, args.provider)
    md = format_video_markdown(report)
    write_report(out_dir, f"gate4_video_report_{args.provider}", report, md)
    print(md)
    return report


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--aqua-rs", nargs="+", default=[str(DEFAULT_AQUA_RS)],
                   help="aqua-rs binary or a full command prefix (e.g. --aqua-rs python fake.py)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="depth ONNX model")
    p.add_argument("--mock-depth", action="store_true", help="pass --mock-depth instead of --model")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--rust-arg", action="append", default=[], help="extra argument for aqua-rs (repeatable)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--dry-run", action="store_true", help="print commands only; report existing artifacts")
    p.add_argument("--skip-run", action="store_true", help="do not run aqua-rs; reuse existing outputs")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("image", help="photo benchmark + pixel-aligned parity")
    _common(p)
    p.add_argument("--inputs", nargs="+", default=list(DEFAULT_INPUTS))
    p.add_argument("--providers", nargs="+", default=["cpu", "directml"], choices=("cpu", "directml", "cuda"))
    p.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN)
    p.add_argument("--min-psnr", type=float, default=40.0)
    p.add_argument("--min-ssim", type=float, default=0.99)
    p.add_argument("--align-max-margin", type=int, default=64)
    p = sub.add_parser("video", help="video speed + temporal/colour QA vs Python v2")
    _common(p)
    p.add_argument("--clips", nargs="+", default=list(DEFAULT_CLIPS))
    p.add_argument("--provider", default="directml", choices=("cpu", "directml", "cuda"))
    p.add_argument("--python-results", type=Path, default=DEFAULT_PY_VIDEO)
    p.add_argument("--python-fps", action="append", default=[], metavar="STEM=FPS",
                   help="override Python v2 fps for a clip (defaults: shark_0826_10s=0.84, shark_0828_10s=0.88)")
    p.add_argument("--skip-qa", action="store_true", help="do not run video_qa.py; reuse existing summaries")
    return parser


def main(argv: Sequence[str] | None = None, runner: Runner = subprocess_runner) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    if args.mock_depth:
        args.model = None
    rep = run_image_bench(args, runner) if args.command == "image" else run_video_bench(args, runner)
    return 0 if (rep["passed"] or args.dry_run) else 1


if __name__ == "__main__":
    sys.exit(main())
