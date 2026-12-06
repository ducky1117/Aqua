"""CPU-only tests for scripts/video_qa.py using tiny synthetic FFmpeg videos."""

from __future__ import annotations

import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "video_qa.py"
HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _load_module():
    spec = importlib.util.spec_from_file_location("video_qa", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["video_qa"] = module
    spec.loader.exec_module(module)
    return module


vq = _load_module()

W, H, FPS = 160, 96, 15


def write_video(path: Path, frames, fps: int = FPS, audio: bool = False, gop: int = 5) -> Path:
    """Encode RGB uint8 frames to H.264 MP4 (BT.709 tagged) through an FFmpeg stdin pipe."""
    frames = list(frames)
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "pipe:0"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={len(frames) / fps:.3f}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-g", str(gop), "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709"]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd.append(str(path))
    proc = subprocess.run(cmd, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames),
                          capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace"))
    return path


def water_frame(i: int, w: int = W, h: int = H, subject: bool = True) -> np.ndarray:
    """Blue-green water gradient with an optional textured 'shark' blob drifting slowly."""
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    frame = np.zeros((h, w, 3), np.float32)
    frame[..., 0] = 20 + 10 * y
    frame[..., 1] = 90 + 40 * (1 - y)
    frame[..., 2] = 150 + 50 * (1 - y)
    if subject:
        cx, cy = int(w * 0.3 + i * 0.5) % w, h // 2
        yy, xx = np.mgrid[0:h, 0:w]
        blob = ((xx - cx) / (w * 0.18)) ** 2 + ((yy - cy) / (h * 0.12)) ** 2 < 1
        stripes = (((xx + yy) // 3) % 2).astype(np.float32)
        frame[blob] = (np.array([170, 165, 160], np.float32) * (0.6 + 0.4 * stripes[blob, None]))
    return np.clip(frame, 0, 255).astype(np.uint8)


def smooth_frames(n: int):
    return [water_frame(i) for i in range(n)]


def flicker_frames(n: int, amp: float = 30.0):
    return [np.clip(water_frame(i).astype(np.float32) + (amp if i % 2 else -amp), 0, 255).astype(np.uint8)
            for i in range(n)]


def magenta_frames(n: int):
    """Restored-looking frames whose shadows (bottom 30 % of rows) are crushed dark magenta."""
    out = []
    for i in range(n):
        f = water_frame(i).copy()
        f[int(H * 0.7):] = (45, 18, 48)
        out.append(f)
    return out


def ffprobe_json(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format",
                          str(path)], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return json.loads(out)


def run_main(argv) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = vq.main([str(a) for a in argv])
    return code, buf.getvalue()


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg/ffprobe not on PATH")
class VideoQATestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="video_qa_test_")
        self.tmp = Path(self._tmp.name) / "말라파스쿠아 테스트"
        self.tmp.mkdir()

    def tearDown(self):
        self._tmp.cleanup()


class ExtractTests(VideoQATestBase):
    def test_manual_start_unicode_path(self):
        src = write_video(self.tmp / "환도상어_테스트.mp4", smooth_frames(FPS * 8), audio=True)
        out = self.tmp / "클립" / "환도상어_clip.mp4"
        code, text = run_main(["extract", src, "--start", "2", "--duration", "4", "-o", out])
        self.assertEqual(code, 0, text)
        info = vq.probe(out)
        self.assertAlmostEqual(info.duration, 4.0, delta=0.5)  # stream copy snaps to a keyframe
        self.assertAlmostEqual(info.frame_count, 4 * FPS, delta=8)
        self.assertTrue(info.has_audio)
        preview = out.with_name("환도상어_clip_preview.jpg")
        self.assertTrue(preview.is_file())
        with Image.open(preview) as img:
            self.assertGreater(img.width, img.height * 3)  # 4 frames side by side

    def test_reencode_is_frame_accurate(self):
        src = write_video(self.tmp / "src.mp4", smooth_frames(FPS * 6), gop=60)
        out = self.tmp / "accurate.mp4"
        result = vq.extract_clip(src, out, start=1.3, duration=3.0, reencode=True)
        self.assertAlmostEqual(result["clip_duration_sec"], 3.0, delta=0.1)
        self.assertEqual(ffprobe_json(out)["streams"][0]["color_primaries"], "bt709")

    def test_auto_picks_window_with_subject(self):
        # 30 s video: empty water except a textured subject between 16 s and 28 s.
        fps = 5
        frames = [water_frame(i, subject=16 * fps <= i < 28 * fps) for i in range(30 * fps)]
        src = write_video(self.tmp / "환도상어_auto.mp4", frames, fps=fps, gop=fps)
        out = self.tmp / "auto_clip.mp4"
        code, text = run_main(["extract", src, "--auto", "-o", out])
        self.assertEqual(code, 0, text)
        self.assertIn("subject/non-water", text)
        result_start = float(text.split("Start:")[1].split("s", 1)[0])
        self.assertGreaterEqual(result_start, 12.0)
        self.assertLessEqual(result_start, 18.0)
        self.assertAlmostEqual(vq.probe(out).duration, 12.0, delta=1.0)
        self.assertTrue(out.with_name("auto_clip_preview.jpg").is_file())


class AnalyzeTests(VideoQATestBase):
    N = 45

    def test_detects_flicker(self):
        orig = write_video(self.tmp / "원본.mp4", smooth_frames(self.N))
        smooth = write_video(self.tmp / "smooth.mp4", smooth_frames(self.N))
        flick = write_video(self.tmp / "flicker.mp4", flicker_frames(self.N))
        s_smooth = vq.analyze_videos(orig, smooth, self.tmp / "qa_smooth", quiet=True)
        s_flick = vq.analyze_videos(orig, flick, self.tmp / "qa_flicker", quiet=True)
        m_s, m_f = s_smooth["metrics"]["restored"], s_flick["metrics"]["restored"]
        self.assertGreater(m_f["delta_e76"]["mean"], 5 * m_s["delta_e76"]["mean"] + 1.0)
        self.assertGreater(m_f["luma_jitter"]["mean"], 5 * m_s["luma_jitter"]["mean"] + 1.0)
        self.assertGreater(s_flick["flicker_ratio"], 2.5)
        self.assertEqual(s_flick["flags"]["flicker"], "fail")
        self.assertEqual(s_smooth["flags"]["flicker"], "pass")
        self.assertEqual(s_smooth["analysis"]["frames_analyzed"], self.N)

    def test_detects_dark_magenta_and_writes_artifacts(self):
        orig = write_video(self.tmp / "원본.mp4", smooth_frames(self.N))
        rest = write_video(self.tmp / "복원_magenta.mp4", magenta_frames(self.N))
        out_dir = self.tmp / "qa 결과"
        code, text = run_main(["analyze", "--original", orig, "--restored", rest, "--output-dir", out_dir,
                               "--sample-stride", "2", "--max-frames", "15"])
        self.assertEqual(code, 0, text)
        self.assertIn("| dark_magenta_fraction |", text)
        summary = json.loads((out_dir / "video_qa_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["analysis"]["frames_analyzed"], 15)
        self.assertEqual(summary["analysis"]["sample_stride"], 2)
        orig_mag = summary["metrics"]["original"]["dark_magenta_fraction"]["mean"]
        rest_mag = summary["metrics"]["restored"]["dark_magenta_fraction"]["mean"]
        self.assertLess(orig_mag, 0.01)
        self.assertGreater(rest_mag, 0.10)
        self.assertEqual(summary["flags"]["magenta"], "fail")
        for key in ("flicker", "magenta", "clipping", "overall"):
            self.assertIn(summary["flags"][key], ("pass", "warn", "fail"))
        self.assertEqual(len(summary["per_frame"]["restored"]["dark_magenta_fraction"]), 15)
        self.assertEqual(len(summary["per_frame"]["restored"]["delta_e76"]), 14)
        with Image.open(out_dir / "flicker_report.png") as img:
            self.assertGreater(img.width, 800)
            self.assertGreater(img.height, 800)


class CompareTests(VideoQATestBase):
    def test_side_by_side_with_audio_and_bt709(self):
        orig = write_video(self.tmp / "환도상어_원본.mp4", smooth_frames(FPS * 2), audio=True)
        rest = write_video(self.tmp / "환도상어_복원.mp4", flicker_frames(FPS * 2, amp=10))
        out = self.tmp / "비교.mp4"
        strip = self.tmp / "strip.jpg"
        code, text = run_main(["compare", "--original", orig, "--restored", rest, "-o", out,
                               "--half-width", "160", "--strip-out", strip, "--crf", "28"])
        self.assertEqual(code, 0, text)
        data = ffprobe_json(out)
        video = next(s for s in data["streams"] if s["codec_type"] == "video")
        self.assertEqual(video["width"], 320)
        self.assertEqual(video["height"], 96)
        self.assertEqual(video["color_space"], "bt709")
        self.assertEqual(video["color_transfer"], "bt709")
        self.assertEqual(video["color_primaries"], "bt709")
        self.assertEqual(video["pix_fmt"], "yuv420p")
        self.assertTrue(any(s["codec_type"] == "audio" for s in data["streams"]))
        self.assertAlmostEqual(float(data["format"]["duration"]), 2.0, delta=0.3)
        with Image.open(strip) as img:
            self.assertGreater(img.height, img.width)  # 4 rows of Original | Restored

    def test_split_wipe(self):
        orig = write_video(self.tmp / "o.mp4", smooth_frames(FPS))
        rest = write_video(self.tmp / "r.mp4", magenta_frames(FPS))
        out = self.tmp / "wipe.mp4"
        result = vq.render_comparison(orig, rest, out, layout="split-wipe", half_width=80, preset="ultrafast")
        video = ffprobe_json(out)["streams"][0]
        self.assertEqual((video["width"], video["height"]), (160, 96))
        self.assertEqual(result["layout"], "split-wipe")
        # Left half shows the original (blue water at the bottom), right half the magenta restore.
        frame = vq.grab_frame(out, 0.5, 160, 96).astype(int)
        self.assertGreater(frame[90, 120, 0] - frame[90, 120, 1], 10)
        self.assertGreater(frame[90, 30, 2], frame[90, 30, 0] + 50)

    def test_label_overlay_has_text_pixels(self):
        overlay = np.asarray(vq.make_label_overlay(640, 180, ["Original", "Sea-Thru Restored"], 32))
        self.assertGreater(np.count_nonzero(overlay[:32, :, 0] > 200), 50)
        self.assertEqual(int(overlay[100:, :, 3].max()), 0)  # transparent below the bar


class ReportTests(VideoQATestBase):
    def test_report_end_to_end_cli(self):
        orig = write_video(self.tmp / "환도상어_원본.mp4", smooth_frames(FPS * 2), audio=True)
        rest = write_video(self.tmp / "환도상어_복원.mp4", smooth_frames(FPS * 2))
        out_dir = self.tmp / "리포트"
        proc = subprocess.run([sys.executable, str(SCRIPT), "report", "--original", str(orig), "--restored",
                               str(rest), "--output-dir", str(out_dir), "--half-width", "160",
                               "--preset", "ultrafast"],
                              capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Flags:", proc.stdout)
        for name in ("flicker_report.png", "video_qa_summary.json", "comparison_side_by_side.mp4",
                     "comparison_strip.jpg"):
            path = out_dir / name
            self.assertTrue(path.is_file() and path.stat().st_size > 0, name)
        summary = json.loads((out_dir / "video_qa_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["flags"]["flicker"], "pass")
        self.assertIn("환도상어", summary["original"]["path"])
        self.assertEqual(ffprobe_json(out_dir / "comparison_side_by_side.mp4")["streams"][0]["width"], 320)

    def test_missing_input_reports_error(self):
        code, _ = run_main(["analyze", "--original", self.tmp / "없음.mp4", "--restored",
                            self.tmp / "없음2.mp4", "--output-dir", self.tmp / "x"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
