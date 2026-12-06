"""Underwater video QA toolkit for Sea-Thru Studio (CPU only, no GPU or model weights).

Subcommands
-----------
``extract``  Cut a 10-15 s representative test clip from a long MP4 by FFmpeg stream copy
             (``--reencode`` for a frame-accurate start). ``--start <sec>`` picks the window
             by hand; ``--auto`` samples a frame every ~2 s and picks the 12 s window with
             the most visual activity (contrast, edges, non-water content, motion), then
             explains the choice. A 4-frame ``<clip_stem>_preview.jpg`` is written beside it.
``analyze``  Stream aligned original/restored frame pairs at a reduced analysis width and
             measure temporal flicker (inter-frame CIE Lab Delta-E76, 2nd-difference
             luminance jitter, L* jumps/pumping) and underwater colour health over time
             (dark-magenta shadows, clipping, open-water blue hue). Writes
             ``flicker_report.png`` and ``video_qa_summary.json``, prints a markdown table.
``compare``  Render a labelled split-screen MP4 (``side-by-side`` 2*half_width wide, or a
             ``split-wipe`` 50 % divider) with original audio and BT.709 tags, plus a
             4-timestamp ``Original | Restored`` contact sheet JPG.
``report``   ``analyze`` + ``compare`` into one output directory.

Windows notes
-------------
All decoding goes through FFmpeg ``rawvideo`` pipes started with list arguments, so
Unicode (e.g. Korean) paths reach FFmpeg intact via CreateProcessW; OpenCV's
``VideoCapture`` is never used for file access. Labels are drawn with PIL (Arial/Malgun
Gothic when present, PIL's built-in font otherwise) into a transparent PNG that FFmpeg
overlays, so nothing depends on fontconfig or ``drawtext``.

Examples
--------
python scripts/video_qa.py extract "Test/2025.08.26 말라파스쿠아 환도상어.mp4" --auto -o clip.mp4
python scripts/video_qa.py analyze --original clip.mp4 --restored clip_restored.mp4 --output-dir qa
python scripts/video_qa.py compare --original clip.mp4 --restored clip_restored.mp4 -o cmp.mp4
python scripts/video_qa.py report --original clip.mp4 --restored clip_restored.mp4 --output-dir qa
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Iterator, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ANALYSIS_WIDTH = 480
AUTO_WINDOW_SEC = 12.0
AUTO_SAMPLE_SEC = 2.0
CONTACT_FRACTIONS = (0.15, 0.40, 0.65, 0.85)
PREVIEW_FRACTIONS = (0.125, 0.375, 0.625, 0.875)

# Pass/warn/fail thresholds (restored video). Ratios compare restored against original.
FLICKER_DE_RATIO = (1.5, 2.5)          # warn, fail
FLICKER_JITTER_RATIO = (1.5, 3.0)
JITTER_ABS_FLOOR = 0.25                # L* units; below this the jitter ratio is ignored
MAGENTA_FRACTION = (0.03, 0.10)        # mean dark-magenta fraction of all pixels
CLIP_FRACTION = (0.01, 0.05)           # mean zero / highlight clip fraction

# FFmpeg 7+ encoders take colour tags from frame side data, so tag the frames explicitly;
# output-level -color_* options alone are dropped once a filter graph is involved.
BT709_PARAMS = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"

FONT_CANDIDATES = (
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\malgunbd.ttf",
    r"C:\Windows\Fonts\malgun.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


# --------------------------------------------------------------------------- FFmpeg helpers


class VideoQAError(RuntimeError):
    """Raised for user-facing failures (missing tools, unreadable inputs, FFmpeg errors)."""


def _tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise VideoQAError(f"'{name}' was not found on PATH")
    return path


def _run(cmd: Sequence[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise VideoQAError(f"command failed ({proc.returncode}): {' '.join(map(str, cmd[:4]))} ...\n{tail}")
    return proc


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    duration: float
    frame_count: int
    has_audio: bool
    codec: str
    color_space: str | None
    color_transfer: str | None
    color_primaries: str | None


def _parse_rate(rate: str | None) -> float:
    if not rate or rate in ("0/0", "N/A"):
        return 0.0
    if "/" in rate:
        num, den = rate.split("/", 1)
        return float(num) / float(den) if float(den) else 0.0
    return float(rate)


def probe(path: Path | str) -> VideoInfo:
    """Return basic stream metadata via ffprobe (Unicode-safe list arguments)."""
    path = Path(path)
    if not path.is_file():
        raise VideoQAError(f"input not found: {path}")
    out = _run([_tool("ffprobe"), "-v", "error", "-print_format", "json", "-show_format",
                "-show_streams", str(path)]).stdout
    data = json.loads(out)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise VideoQAError(f"no video stream in {path}")
    fps = _parse_rate(video.get("avg_frame_rate")) or _parse_rate(video.get("r_frame_rate"))
    duration = float(video.get("duration") or data.get("format", {}).get("duration") or 0.0)
    nb = video.get("nb_frames")
    frame_count = int(nb) if nb and str(nb).isdigit() else int(round(duration * fps))
    return VideoInfo(
        path=path,
        width=int(video["width"]),
        height=int(video["height"]),
        fps=fps,
        duration=duration,
        frame_count=frame_count,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        codec=str(video.get("codec_name")),
        color_space=video.get("color_space"),
        color_transfer=video.get("color_transfer"),
        color_primaries=video.get("color_primaries"),
    )


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


def iter_frames(
    path: Path | str,
    width: int,
    height: int,
    *,
    fps: float | None = None,
    stride: int = 1,
    max_frames: int | None = None,
) -> Iterator[np.ndarray]:
    """Yield RGB uint8 frames (height, width, 3) decoded through an FFmpeg rawvideo pipe."""
    filters = []
    if fps:
        filters.append(f"fps={fps}")
    if stride > 1:
        filters.append(f"select='not(mod(n\\,{stride}))'")
    filters.append(f"scale={width}:{height}:flags=area")
    filters.append("format=rgb24")
    cmd = [_tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(path), "-an", "-sn",
           "-vf", ",".join(filters), "-fps_mode", "passthrough"]
    if max_frames:
        cmd += ["-frames:v", str(int(max_frames))]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    frame_bytes = width * height * 3
    # stderr goes to a temp file so a chatty decoder can never block on a full pipe.
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        exhausted = False
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    exhausted = True
                    break
                yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
        finally:
            proc.stdout.close()
            if not exhausted and proc.poll() is None:
                proc.kill()  # consumer stopped early (e.g. zip() of unequal lengths)
            proc.wait()
        if exhausted and proc.returncode != 0:
            err.seek(0)
            msg = err.read().decode("utf-8", "replace").strip()
            raise VideoQAError(f"ffmpeg decode failed for {path}:\n{msg[-800:]}")


def grab_frame(path: Path | str, t: float, width: int, height: int) -> np.ndarray:
    """Decode a single RGB frame at timestamp ``t`` seconds."""
    cmd = [_tool("ffmpeg"), "-v", "error", "-nostdin", "-ss", f"{max(t, 0.0):.3f}", "-i", str(path),
           "-frames:v", "1", "-an", "-vf", f"scale={width}:{height}:flags=area,format=rgb24",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True)
    need = width * height * 3
    if proc.returncode != 0 or len(proc.stdout) < need:
        # Seeking past the last decodable frame returns nothing; retry a little earlier.
        if t > 0.2:
            return grab_frame(path, t - 0.2, width, height)
        raise VideoQAError(f"could not decode frame at {t:.2f}s from {path}")
    return np.frombuffer(proc.stdout[:need], dtype=np.uint8).reshape(height, width, 3)


# --------------------------------------------------------------------------- drawing helpers


def load_font(size: int) -> ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return right - left, bottom - top


def _draw_centered(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font, fill) -> None:
    w, h = _text_size(draw, text, font)
    x0, y0, x1, y1 = box
    left, top, _, _ = draw.textbbox((0, 0), text, font=font)
    draw.text((x0 + (x1 - x0 - w) // 2 - left, y0 + (y1 - y0 - h) // 2 - top), text, font=font, fill=fill)


def make_label_overlay(width: int, height: int, labels: Sequence[str], bar_height: int) -> Image.Image:
    """Transparent RGBA overlay with a translucent header bar and one centred label per column."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, bar_height], fill=(0, 0, 0, 150))
    font = load_font(max(12, int(bar_height * 0.6)))
    col = width / len(labels)
    for i, label in enumerate(labels):
        _draw_centered(draw, (int(i * col), 0, int((i + 1) * col), bar_height), label, font, (255, 255, 255, 255))
    for i in range(1, len(labels)):
        x = int(i * col)
        draw.line([(x, 0), (x, bar_height)], fill=(255, 255, 255, 200), width=2)
    return img


def save_strip(frames: Sequence[np.ndarray], captions: Sequence[str], out_path: Path) -> Path:
    """Save frames horizontally with a caption bar under each."""
    h, w = frames[0].shape[:2]
    cap_h = max(18, h // 9)
    sheet = Image.new("RGB", (w * len(frames), h + cap_h), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    font = load_font(int(cap_h * 0.6))
    for i, (frame, caption) in enumerate(zip(frames, captions)):
        sheet.paste(Image.fromarray(frame), (i * w, 0))
        _draw_centered(draw, (i * w, h, (i + 1) * w, h + cap_h), caption, font, (235, 235, 235))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_path), quality=90)
    return out_path


# --------------------------------------------------------------------------- extract


def _interest_scores(frames: Sequence[np.ndarray]) -> tuple[np.ndarray, list[dict]]:
    """Score each sampled frame for visual interest; return normalised scores and raw terms."""
    raw = []
    prev_gray = None
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
        lab = cv2.cvtColor(frame.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
        contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))
        edges = float(np.mean(np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F))))
        # "Non-water" pixels: far (in Lab) from the frame's dominant water colour.
        water = np.median(lab.reshape(-1, 3), axis=0)
        subject = float(np.mean(np.linalg.norm(lab - water, axis=2) > 12.0))
        motion = 0.0 if prev_gray is None else float(np.mean(np.abs(gray - prev_gray)))
        prev_gray = gray
        clipped = float(np.mean(np.any(frame >= 250, axis=2)))
        raw.append({"contrast": contrast, "edges": edges, "subject_fraction": subject, "motion": motion,
                    "clipped": clipped})
    terms = {k: np.array([r[k] for r in raw], dtype=np.float64) for k in raw[0]}
    # Some motion is good (a passing shark), but camera handling and slates are not: cap it.
    terms["motion"] = np.minimum(terms["motion"], np.percentile(terms["motion"], 75))
    weights = {"contrast": 0.25, "edges": 0.25, "subject_fraction": 0.35, "motion": 0.15}
    score = np.zeros(len(frames))
    for key, weight in weights.items():
        values = terms[key]
        span = values.max() - values.min()
        score += weight * ((values - values.min()) / span if span > 1e-9 else np.zeros_like(values))
    # Blown highlights (slates, surface glare, strobes) make a poor colour test: penalise them.
    score *= np.clip(1.0 - 5.0 * terms["clipped"], 0.0, 1.0)
    return score, raw


def choose_auto_window(
    path: Path, info: VideoInfo, window: float = AUTO_WINDOW_SEC, sample_every: float = AUTO_SAMPLE_SEC
) -> tuple[float, str]:
    """Pick the start time of the most visually active ``window``-second span."""
    if info.duration <= window:
        return 0.0, f"video is only {info.duration:.1f}s long; using it from the start"
    sw = 320
    sh = _even(sw * info.height / info.width)
    frames = list(iter_frames(path, sw, sh, fps=1.0 / sample_every))
    if len(frames) < 2:
        return 0.0, "too few sampled frames; using the start"
    scores, raw = _interest_scores(frames)
    times = np.arange(len(frames)) * sample_every
    span = max(1, int(round(window / sample_every)))
    best_start, best_score = 0.0, -1.0
    latest_start = info.duration - window
    for i in range(len(frames)):
        start = times[i]
        if start > latest_start + 1e-6:
            break
        sel = (times >= start) & (times < start + window)
        value = float(scores[sel].mean())
        if value > best_score:
            best_start, best_score = float(start), value
    sel = (times >= best_start) & (times < best_start + window)
    idx = np.where(sel)[0]
    mean = lambda key, ids: float(np.mean([raw[j][key] for j in ids]))  # noqa: E731
    everything = np.arange(len(frames))
    reason = (
        f"scanned {len(frames)} frames (every {sample_every:g}s, {span} per window); "
        f"window {best_start:.1f}-{best_start + window:.1f}s scored {best_score:.2f} "
        f"(video mean {scores.mean():.2f}, max window possible 1.00): "
        f"subject/non-water pixels {mean('subject_fraction', idx):.1%} vs {mean('subject_fraction', everything):.1%} overall, "
        f"contrast {mean('contrast', idx):.0f} vs {mean('contrast', everything):.0f}, "
        f"edge energy {mean('edges', idx):.2f} vs {mean('edges', everything):.2f}, "
        f"motion {mean('motion', idx):.2f} vs {mean('motion', everything):.2f}, "
        f"clipped {mean('clipped', idx):.1%} vs {mean('clipped', everything):.1%}"
    )
    return best_start, reason


def write_preview_strip(clip: Path, out_path: Path, width: int = 480) -> Path:
    info = probe(clip)
    height = _even(width * info.height / info.width)
    times = [info.duration * f for f in PREVIEW_FRACTIONS]
    frames = [grab_frame(clip, t, width, height) for t in times]
    return save_strip(frames, [f"t+{t:.1f}s" for t in times], out_path)


def extract_clip(
    input_path: Path,
    output: Path | None = None,
    *,
    start: float | None = None,
    auto: bool = False,
    duration: float = AUTO_WINDOW_SEC,
    reencode: bool = False,
) -> dict:
    input_path = Path(input_path)
    info = probe(input_path)
    reason = "manual --start"
    if auto:
        start, reason = choose_auto_window(input_path, info, window=duration)
    elif start is None:
        start = 0.0
    start = float(max(0.0, min(start, max(0.0, info.duration - 0.5))))
    if output is None:
        output = input_path.with_name(f"{input_path.stem}_clip_{int(start)}s.mp4")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [_tool("ffmpeg"), "-y", "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", str(input_path),
           "-t", f"{duration:.3f}"]
    if reencode:
        cmd += ["-map", "0:v:0", "-map", "0:a?", "-vf", BT709_PARAMS, "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_trc", "bt709",
                "-color_primaries", "bt709", "-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-map", "0:v:0", "-map", "0:a?", "-c", "copy", "-avoid_negative_ts", "make_zero"]
    cmd += ["-movflags", "+faststart", str(output)]
    _run(cmd)
    preview = write_preview_strip(output, output.with_name(f"{output.stem}_preview.jpg"))
    clip_info = probe(output)
    return {
        "input": str(input_path),
        "output": str(output),
        "preview": str(preview),
        "start_sec": round(start, 3),
        "requested_duration_sec": duration,
        "clip_duration_sec": round(clip_info.duration, 3),
        "clip_frames": clip_info.frame_count,
        "mode": "auto" if auto else "manual",
        "reencode": reencode,
        "reason": reason,
    }


# --------------------------------------------------------------------------- analyze


_LUMA709 = np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32)
_SUM3 = np.ones((1, 3), dtype=np.float32)


def frame_metrics(rgb: np.ndarray) -> tuple[dict, np.ndarray]:
    """Per-frame colour statistics and the frame's Lab image (float32).

    Built from OpenCV primitives (about 4x faster than the equivalent NumPy reductions) so
    a 12 s 1080p clip pair analyses in a few seconds at 480 px.
    """
    rgb = np.ascontiguousarray(rgb)
    n = rgb.shape[0] * rgb.shape[1]
    f = rgb.astype(np.float32)
    f *= 1.0 / 255.0
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2Lab)
    r, g, b = cv2.split(rgb)
    # Dark pixels: BT.709 luma at or below its 20th percentile (from a 256-bin histogram).
    luma = cv2.transform(rgb, _LUMA709)
    cdf = np.cumsum(cv2.calcHist([luma], [0], None, [256], [0, 256]).ravel())
    dark_thr = int(np.searchsorted(cdf, 0.2 * n))
    dark = cv2.compare(luma, dark_thr, cv2.CMP_LE)
    # R-G > 0.05 and B-G > 0.02 (of full scale); saturating uint8 subtraction.
    magenta = cv2.bitwise_and(dark, cv2.bitwise_and(cv2.compare(cv2.subtract(r, g), 12.75, cv2.CMP_GT),
                                                    cv2.compare(cv2.subtract(b, g), 5.1, cv2.CMP_GT)))
    lo, hi = cv2.min(cv2.min(r, g), b), cv2.max(cv2.max(r, g), b)
    # Open-water blue: upper half of the frame where blue dominates.
    half = rgb.shape[0] // 2
    top = f[:half]
    tr, tg, tb = cv2.split(top)
    blue = cv2.bitwise_and(cv2.compare(tb, tr, cv2.CMP_GT), cv2.compare(tb, tg * 0.8, cv2.CMP_GE))
    n_blue = cv2.countNonZero(blue)
    if n_blue >= 16:
        hsv = cv2.cvtColor(top, cv2.COLOR_RGB2HSV)  # float input -> H in [0, 360), S in [0, 1]
        hue, sat = hsv[..., 0].copy(), hsv[..., 1].copy()
        cos_h, sin_h = cv2.polarToCart(None, hue, angleInDegrees=True)
        hue_deg = float(math.degrees(math.atan2(cv2.mean(sin_h, blue)[0], cv2.mean(cos_h, blue)[0])) % 360.0)
        sat_mean = float(cv2.mean(sat, blue)[0])
    else:
        hue_deg, sat_mean = float("nan"), float("nan")
    rgb_mean = cv2.mean(rgb)
    lab_mean = cv2.mean(lab)
    metrics = {
        "r_mean": float(rgb_mean[0]),
        "g_mean": float(rgb_mean[1]),
        "b_mean": float(rgb_mean[2]),
        "L_mean": float(lab_mean[0]),
        "a_mean": float(lab_mean[1]),
        "b_lab_mean": float(lab_mean[2]),
        "dark_magenta_fraction": cv2.countNonZero(magenta) / n,
        "zero_clip_fraction": (n - cv2.countNonZero(lo)) / n,
        "highlight_clip_fraction": cv2.countNonZero(cv2.compare(hi, 255, cv2.CMP_EQ)) / n,
        "blue_fraction_top": n_blue / max(1, top.shape[0] * top.shape[1]),
        "blue_hue_deg": hue_deg,
        "blue_sat_mean": sat_mean,
    }
    return metrics, lab


def delta_e76(lab_a: np.ndarray, lab_b: np.ndarray) -> float:
    """Mean per-pixel CIE76 colour difference between two Lab images."""
    diff = cv2.subtract(lab_a, lab_b)
    return float(cv2.mean(cv2.sqrt(cv2.transform(cv2.multiply(diff, diff), _SUM3)))[0])


def _stats(values: Sequence[float]) -> dict:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "std": None, "p95": None, "max": None}
    return {"mean": float(arr.mean()), "std": float(arr.std()), "p95": float(np.percentile(arr, 95)),
            "max": float(arr.max())}


def _circular_std_deg(values: Sequence[float]) -> float | None:
    arr = np.deg2rad([v for v in values if np.isfinite(v)])
    if arr.size == 0:
        return None
    r = math.hypot(np.sin(arr).mean(), np.cos(arr).mean())
    return float(np.rad2deg(math.sqrt(max(0.0, -2.0 * math.log(max(r, 1e-12))))))


def summarize_track(per_frame: list[dict], delta_e: list[float], fps: float) -> dict:
    L = np.array([m["L_mean"] for m in per_frame], dtype=np.float64)
    jitter = np.abs(L[2:] - 2.0 * L[1:-1] + L[:-2]) if L.size >= 3 else np.zeros(0)
    dL = np.abs(np.diff(L)) if L.size >= 2 else np.zeros(0)
    # Sudden jumps: frame-to-frame L* step well above the typical step (e.g. at keyframes).
    jump_thresh = max(2.0, 4.0 * float(np.median(dL))) if dL.size else 0.0
    jumps = [int(i + 1) for i in np.where(dL > jump_thresh)[0]] if dL.size else []
    # Exposure pumping: residual of L* around a ~0.5 s moving average.
    k = max(3, int(round(fps * 0.5)) | 1)
    if L.size > k:
        trend = np.convolve(np.pad(L, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
        pumping = float(np.std(L - trend))
    else:
        pumping = 0.0
    out = {
        "delta_e76": _stats(delta_e),
        "luma_jitter": {k2: v for k2, v in _stats(jitter).items() if k2 in ("mean", "p95", "max")},
        "L_step": _stats(dL),
        "L_jump_count": len(jumps),
        "L_jump_frames": jumps[:50],
        "L_pumping_std": pumping,
        "blue_hue_circular_std_deg": _circular_std_deg([m["blue_hue_deg"] for m in per_frame]),
    }
    for key in ("r_mean", "g_mean", "b_mean", "L_mean", "a_mean", "b_lab_mean", "dark_magenta_fraction",
                "zero_clip_fraction", "highlight_clip_fraction", "blue_hue_deg", "blue_sat_mean"):
        out[key] = _stats([m[key] for m in per_frame])
    return out


def _grade(value: float | None, limits: tuple[float, float]) -> str:
    if value is None or not np.isfinite(value):
        return "pass"
    return "fail" if value > limits[1] else "warn" if value > limits[0] else "pass"


_ORDER = {"pass": 0, "warn": 1, "fail": 2}


def _worst(*grades: str) -> str:
    return max(grades, key=_ORDER.__getitem__)


def compute_flags(orig: dict, rest: dict) -> tuple[dict, dict]:
    de_ratio = rest["delta_e76"]["mean"] / max(orig["delta_e76"]["mean"] or 0.0, 1e-6)
    jit_r, jit_o = rest["luma_jitter"]["mean"] or 0.0, orig["luma_jitter"]["mean"] or 0.0
    jitter_ratio = jit_r / max(jit_o, 1e-6)
    ratios = {"flicker_ratio": float(de_ratio), "luma_jitter_ratio": float(jitter_ratio)}
    jitter_grade = _grade(jitter_ratio, FLICKER_JITTER_RATIO) if jit_r > JITTER_ABS_FLOOR else "pass"
    flags = {
        "flicker": _worst(_grade(de_ratio, FLICKER_DE_RATIO), jitter_grade),
        "magenta": _grade(rest["dark_magenta_fraction"]["mean"], MAGENTA_FRACTION),
        "clipping": _worst(_grade(rest["zero_clip_fraction"]["mean"], CLIP_FRACTION),
                           _grade(rest["highlight_clip_fraction"]["mean"], CLIP_FRACTION)),
    }
    flags["overall"] = _worst(*flags.values())
    return flags, ratios


def _analysis_size(info: VideoInfo, width: int) -> tuple[int, int]:
    width = min(width, info.width) if info.width >= 16 else width
    width = _even(width)
    return width, _even(width * info.height / info.width)


def analyze_videos(
    original: Path,
    restored: Path,
    output_dir: Path,
    *,
    sample_stride: int = 1,
    max_frames: int | None = None,
    analysis_width: int = ANALYSIS_WIDTH,
    quiet: bool = False,
) -> dict:
    t0 = time.perf_counter()
    original, restored, output_dir = Path(original), Path(restored), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    info_o, info_r = probe(original), probe(restored)
    w, h = _analysis_size(info_o, analysis_width)
    stride = max(1, int(sample_stride))
    tracks = {"original": {"frames": [], "de": []}, "restored": {"frames": [], "de": []}}
    prev = {"original": None, "restored": None}

    def step(name: str, frame: np.ndarray) -> None:
        metrics, lab = frame_metrics(frame)
        tracks[name]["frames"].append(metrics)
        if prev[name] is not None:
            tracks[name]["de"].append(delta_e76(lab, prev[name]))
        prev[name] = lab

    gen_o = iter_frames(original, w, h, stride=stride, max_frames=max_frames)
    gen_r = iter_frames(restored, w, h, stride=stride, max_frames=max_frames)
    # One worker per stream: OpenCV releases the GIL, so the two tracks run in parallel.
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            for fo, fr in zip(gen_o, gen_r):
                job = pool.submit(step, "restored", fr)
                step("original", fo)
                job.result()
        finally:
            gen_o.close()
            gen_r.close()
    n = len(tracks["original"]["frames"])
    if n < 3:
        raise VideoQAError(f"need at least 3 aligned frames, decoded {n}")
    eff_fps = (info_o.fps or 30.0) / stride
    summaries = {name: summarize_track(t["frames"], t["de"], eff_fps) for name, t in tracks.items()}
    flags, ratios = compute_flags(summaries["original"], summaries["restored"])
    summary = {
        "tool": "scripts/video_qa.py analyze",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "original": _info_dict(info_o),
        "restored": _info_dict(info_r),
        "analysis": {
            "width": w, "height": h, "sample_stride": stride, "max_frames": max_frames,
            "frames_analyzed": n, "effective_fps": eff_fps,
            "frame_count_mismatch": info_o.frame_count != info_r.frame_count,
            "elapsed_sec": None,
        },
        "metrics": summaries,
        **ratios,
        "flags": flags,
        "thresholds": {
            "flicker_ratio_warn_fail": FLICKER_DE_RATIO,
            "luma_jitter_ratio_warn_fail": FLICKER_JITTER_RATIO,
            "luma_jitter_abs_floor": JITTER_ABS_FLOOR,
            "dark_magenta_fraction_warn_fail": MAGENTA_FRACTION,
            "clip_fraction_warn_fail": CLIP_FRACTION,
        },
        "per_frame": {
            name: {
                "delta_e76": [round(v, 4) for v in t["de"]],
                **{key: [None if not np.isfinite(m[key]) else round(m[key], 5) for m in t["frames"]]
                   for key in t["frames"][0]},
            }
            for name, t in tracks.items()
        },
    }
    chart = plot_flicker_report(summary, output_dir / "flicker_report.png")
    summary["analysis"]["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    summary["artifacts"] = {"flicker_report": str(chart), "summary_json": str(output_dir / "video_qa_summary.json")}
    (output_dir / "video_qa_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    if not quiet:
        print(markdown_summary(summary))
    return summary


def _info_dict(info: VideoInfo) -> dict:
    return {
        "path": str(info.path), "width": info.width, "height": info.height, "fps": round(info.fps, 4),
        "duration_sec": round(info.duration, 3), "frame_count": info.frame_count, "codec": info.codec,
        "has_audio": info.has_audio, "color_space": info.color_space,
        "color_transfer": info.color_transfer, "color_primaries": info.color_primaries,
    }


def plot_flicker_report(summary: dict, out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if Path(r"C:\Windows\Fonts\malgun.ttf").is_file():
        plt.rcParams["font.family"] = ["DejaVu Sans", "Malgun Gothic"]
    pf = summary["per_frame"]
    fps = summary["analysis"]["effective_fps"] or 30.0
    n = summary["analysis"]["frames_analyzed"]
    t = np.arange(n) / fps
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True, constrained_layout=True)

    ax = axes[0]
    for name, color in (("original", "#7f7f7f"), ("restored", "#1f77b4")):
        de = np.array(pf[name]["delta_e76"])
        ax.plot(t[1:1 + de.size], de, color=color, lw=1.2, label=f"{name.title()} (mean {de.mean():.2f})")
        ax.axhline(summary["metrics"][name]["delta_e76"]["p95"], color=color, ls="--", lw=1,
                   label=f"{name.title()} P95 {summary['metrics'][name]['delta_e76']['p95']:.2f}")
    ax.set_ylabel("Inter-frame ΔE76 (CIE Lab)")
    ax.set_title(f"Temporal flicker - flicker ratio {summary['flicker_ratio']:.2f} "
                 f"[{summary['flags']['flicker'].upper()}]")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for key, color in (("r_mean", "#d62728"), ("g_mean", "#2ca02c"), ("b_mean", "#1f77b4")):
        ax.plot(t, pf["original"][key], color=color, ls=":", lw=1, alpha=0.8)
        ax.plot(t, pf["restored"][key], color=color, lw=1.4, label=f"{key[0].upper()} restored")
    ax.set_ylabel("Channel mean (0-255)")
    ax2 = ax.twinx()
    ax2.plot(t, pf["original"]["L_mean"], color="black", ls=":", lw=1, label="L* original")
    ax2.plot(t, pf["restored"]["L_mean"], color="black", lw=1.4, label="L* restored")
    ax2.set_ylabel("L* mean")
    lines = ax.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="upper right", fontsize=8, ncol=5)
    ax.set_title("Per-frame R/G/B means and L* (dotted = original, solid = restored)")
    ax.grid(alpha=0.3)

    ax = axes[2]
    for name, color in (("original", "#7f7f7f"), ("restored", "#ff7f0e")):
        L = np.array(pf[name]["L_mean"], dtype=np.float64)
        jit = np.abs(L[2:] - 2.0 * L[1:-1] + L[:-2])
        ax.plot(t[1:-1], jit, color=color, lw=1.2, label=f"|Δ²L*| {name} (mean {jit.mean():.3f})")
    ax.set_ylabel("|Δ²L*| high-frequency flicker")
    ax.set_xlabel("Time (s)")
    ax3 = ax.twinx()
    ax3.plot(t, pf["original"]["dark_magenta_fraction"], color="#e377c2", ls=":", lw=1, label="dark magenta original")
    ax3.plot(t, pf["restored"]["dark_magenta_fraction"], color="#e377c2", lw=1.4, label="dark magenta restored")
    ax3.set_ylabel("dark_magenta_fraction")
    ax3.set_ylim(bottom=0)
    lines = ax.get_legend_handles_labels()
    lines3 = ax3.get_legend_handles_labels()
    ax.legend(lines[0] + lines3[0], lines[1] + lines3[1], loc="upper right", fontsize=8, ncol=2)
    ax.set_title(f"Luminance jitter ratio {summary['luma_jitter_ratio']:.2f} | magenta "
                 f"[{summary['flags']['magenta'].upper()}] | clipping [{summary['flags']['clipping'].upper()}]")
    ax.grid(alpha=0.3)

    fig.suptitle(f"Video QA: {Path(summary['original']['path']).name}  vs  {Path(summary['restored']['path']).name}",
                 fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=100)
    plt.close(fig)
    return out_path


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def markdown_summary(summary: dict) -> str:
    o, r = summary["metrics"]["original"], summary["metrics"]["restored"]
    rows = [
        ("ΔE76 mean", o["delta_e76"]["mean"], r["delta_e76"]["mean"]),
        ("ΔE76 std", o["delta_e76"]["std"], r["delta_e76"]["std"]),
        ("ΔE76 p95", o["delta_e76"]["p95"], r["delta_e76"]["p95"]),
        ("ΔE76 max", o["delta_e76"]["max"], r["delta_e76"]["max"]),
        ("|Δ²L*| mean", o["luma_jitter"]["mean"], r["luma_jitter"]["mean"]),
        ("|Δ²L*| p95", o["luma_jitter"]["p95"], r["luma_jitter"]["p95"]),
        ("L* jumps", o["L_jump_count"], r["L_jump_count"]),
        ("L* pumping std", o["L_pumping_std"], r["L_pumping_std"]),
        ("L* mean", o["L_mean"]["mean"], r["L_mean"]["mean"]),
        ("dark_magenta_fraction", o["dark_magenta_fraction"]["mean"], r["dark_magenta_fraction"]["mean"]),
        ("zero_clip_fraction", o["zero_clip_fraction"]["mean"], r["zero_clip_fraction"]["mean"]),
        ("highlight_clip_fraction", o["highlight_clip_fraction"]["mean"], r["highlight_clip_fraction"]["mean"]),
        ("blue hue mean (deg)", o["blue_hue_deg"]["mean"], r["blue_hue_deg"]["mean"]),
        ("blue hue circ. std (deg)", o["blue_hue_circular_std_deg"], r["blue_hue_circular_std_deg"]),
        ("blue sat mean", o["blue_sat_mean"]["mean"], r["blue_sat_mean"]["mean"]),
    ]
    a = summary["analysis"]
    lines = [
        f"### Video QA ({a['frames_analyzed']} frames @ {a['width']}x{a['height']}, stride {a['sample_stride']})",
        "",
        "| Metric | Original | Restored |",
        "|---|---:|---:|",
        *[f"| {name} | {_fmt(ov)} | {_fmt(rv)} |" for name, ov, rv in rows],
        "",
        f"flicker_ratio = {summary['flicker_ratio']:.3f}, luma_jitter_ratio = {summary['luma_jitter_ratio']:.3f}",
        "Flags: " + ", ".join(f"{k}={v.upper()}" for k, v in summary["flags"].items()),
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- compare


def render_comparison(
    original: Path,
    restored: Path,
    output: Path,
    *,
    layout: str = "side-by-side",
    half_width: int = 960,
    full_res: bool = False,
    crf: int = 18,
    preset: str = "medium",
    labels: tuple[str, str] = ("Original", "Sea-Thru Restored"),
) -> dict:
    original, restored, output = Path(original), Path(restored), Path(output)
    info_o = probe(original)
    probe(restored)
    if full_res:
        half_width = info_o.width if layout == "side-by-side" else info_o.width // 2
    half_width = _even(half_width)
    if layout == "side-by-side":
        tile_h = _even(half_width * info_o.height / info_o.width)
        out_w, out_h = 2 * half_width, tile_h
        graph = (
            f"[0:v]scale={half_width}:{tile_h}:flags=lanczos,setsar=1[l];"
            f"[1:v]scale={half_width}:{tile_h}:flags=lanczos,setsar=1[r];"
            f"[l][r]hstack=inputs=2[s];"
        )
    elif layout == "split-wipe":
        out_w = 2 * half_width
        out_h = _even(out_w * info_o.height / info_o.width)
        graph = (
            f"[0:v]scale={out_w}:{out_h}:flags=lanczos,setsar=1,crop={half_width}:{out_h}:0:0[l];"
            f"[1:v]scale={out_w}:{out_h}:flags=lanczos,setsar=1,crop={half_width}:{out_h}:{half_width}:0[r];"
            f"[l][r]hstack=inputs=2,drawbox=x={half_width - 1}:y=0:w=3:h=ih:color=white@0.9:t=fill[s];"
        )
    else:
        raise VideoQAError(f"unknown layout: {layout}")
    graph += "[s][2:v]overlay=0:0:format=auto,format=yuv420p," + BT709_PARAMS + "[v]"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="video_qa_") as tmp:
        overlay_path = Path(tmp) / "labels.png"
        bar = _even(max(24, out_h * 0.06))
        make_label_overlay(out_w, out_h, labels, bar).save(str(overlay_path))
        cmd = [
            _tool("ffmpeg"), "-y", "-v", "error", "-nostdin",
            "-i", str(original), "-i", str(restored), "-i", str(overlay_path),
            "-filter_complex", graph, "-map", "[v]", "-map", "0:a?",
            "-c:v", "libx264", "-crf", str(int(crf)), "-preset", preset, "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709", "-color_range", "tv",
            "-c:a", "copy", "-shortest", "-movflags", "+faststart",
        ]
        if info_o.fps:
            cmd += ["-r", f"{info_o.fps:.6f}"]
        cmd.append(str(output))
        _run(cmd)
    return {"output": str(output), "layout": layout, "width": out_w, "height": out_h,
            "audio_copied": info_o.has_audio}


def write_contact_sheet(original: Path, restored: Path, out_path: Path, tile_width: int = 640) -> Path:
    """4 rows of ``Original | Restored`` at 15/40/65/85 % of the clip with timestamp labels."""
    info = probe(original)
    tile_w = _even(tile_width)
    tile_h = _even(tile_w * info.height / info.width)
    header_h = max(28, tile_h // 10)
    label_w = max(90, tile_w // 6)
    gap = 4
    rows = len(CONTACT_FRACTIONS)
    sheet_w = label_w + 2 * tile_w + gap
    sheet_h = header_h + rows * tile_h + (rows - 1) * gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    font = load_font(int(header_h * 0.55))
    _draw_centered(draw, (label_w, 0, label_w + tile_w, header_h), "Original", font, (240, 240, 240))
    _draw_centered(draw, (label_w + tile_w + gap, 0, sheet_w, header_h), "Sea-Thru Restored", font, (240, 240, 240))
    for i, frac in enumerate(CONTACT_FRACTIONS):
        t = info.duration * frac
        y = header_h + i * (tile_h + gap)
        sheet.paste(Image.fromarray(grab_frame(original, t, tile_w, tile_h)), (label_w, y))
        sheet.paste(Image.fromarray(grab_frame(restored, t, tile_w, tile_h)), (label_w + tile_w + gap, y))
        stamp = f"{int(t // 60):d}:{t % 60:05.2f}"
        _draw_centered(draw, (0, y, label_w, y + tile_h // 2), stamp, font, (255, 220, 120))
        _draw_centered(draw, (0, y + tile_h // 2, label_w, y + tile_h), f"{frac:.0%}", font, (180, 180, 180))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_path), quality=90)
    return out_path


# --------------------------------------------------------------------------- CLI


def _add_pair_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--original", required=True, type=Path, help="original (unrestored) video")
    p.add_argument("--restored", required=True, type=Path, help="Sea-Thru restored video (same frames)")


def _add_analyze_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sample-stride", type=int, default=1, help="analyze every Nth frame (default 1)")
    p.add_argument("--max-frames", type=int, default=None, help="stop after N analyzed frames")
    p.add_argument("--analysis-width", type=int, default=ANALYSIS_WIDTH, help="downscaled width (default 480)")


def _add_compare_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--layout", choices=("side-by-side", "split-wipe"), default="side-by-side")
    p.add_argument("--half-width", type=int, default=960, help="width of each half (default 960)")
    p.add_argument("--full-res", action="store_true", help="each half at the original resolution")
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--preset", default="medium", help="libx264 preset (default medium)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="video_qa.py", description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract", help="cut a representative test clip (stream copy)")
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=None)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--start", type=float, default=None, help="clip start in seconds")
    group.add_argument("--auto", action="store_true", help="pick the most visually active window")
    p.add_argument("--duration", type=float, default=AUTO_WINDOW_SEC, help="clip length in seconds (default 12)")
    p.add_argument("--reencode", action="store_true", help="re-encode for a frame-accurate start")

    p = sub.add_parser("analyze", help="temporal flicker and underwater colour QA")
    _add_pair_args(p)
    p.add_argument("--output-dir", type=Path, required=True)
    _add_analyze_args(p)

    p = sub.add_parser("compare", help="split-screen comparison MP4 + contact sheet")
    _add_pair_args(p)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--strip-out", type=Path, default=None,
                   help="contact sheet JPG (default <output dir>/comparison_strip.jpg)")
    _add_compare_args(p)

    p = sub.add_parser("report", help="analyze + compare into one directory")
    _add_pair_args(p)
    p.add_argument("--output-dir", type=Path, required=True)
    _add_analyze_args(p)
    _add_compare_args(p)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    try:
        if args.command == "extract":
            result = extract_clip(args.input, args.output, start=args.start, auto=args.auto,
                                  duration=args.duration, reencode=args.reencode)
            print(f"Clip:    {result['output']}  ({result['clip_duration_sec']:.2f}s, {result['clip_frames']} frames)")
            print(f"Preview: {result['preview']}")
            print(f"Start:   {result['start_sec']:.2f}s ({result['mode']}) - {result['reason']}")
        elif args.command == "analyze":
            analyze_videos(args.original, args.restored, args.output_dir, sample_stride=args.sample_stride,
                           max_frames=args.max_frames, analysis_width=args.analysis_width)
        elif args.command == "compare":
            result = render_comparison(args.original, args.restored, args.output, layout=args.layout,
                                       half_width=args.half_width, full_res=args.full_res, crf=args.crf,
                                       preset=args.preset)
            strip = args.strip_out or Path(args.output).with_name("comparison_strip.jpg")
            write_contact_sheet(args.original, args.restored, strip)
            print(f"Comparison: {result['output']} ({result['width']}x{result['height']}, {result['layout']})")
            print(f"Contact sheet: {strip}")
        elif args.command == "report":
            out = Path(args.output_dir)
            summary = analyze_videos(args.original, args.restored, out, sample_stride=args.sample_stride,
                                     max_frames=args.max_frames, analysis_width=args.analysis_width)
            name = "comparison_side_by_side.mp4" if args.layout == "side-by-side" else "comparison_split_wipe.mp4"
            result = render_comparison(args.original, args.restored, out / name, layout=args.layout,
                                       half_width=args.half_width, full_res=args.full_res, crf=args.crf,
                                       preset=args.preset)
            strip = write_contact_sheet(args.original, args.restored, out / "comparison_strip.jpg")
            print("\nArtifacts:")
            for path in (summary["artifacts"]["flicker_report"], summary["artifacts"]["summary_json"],
                         result["output"], strip):
                print(f"  {path}")
    except VideoQAError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
