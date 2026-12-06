"""FFmpeg subprocess-based video decoding and encoding with audio preservation."""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    nb_frames: int
    has_audio: bool
    color_space: str = "unknown"
    color_transfer: str = "unknown"
    color_primaries: str = "unknown"


def probe_video(path: str | Path) -> VideoInfo:
    """Inspect video metadata using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)

    vstream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise RuntimeError(f"No video stream found in {path}")
    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))

    width = int(vstream["width"])
    height = int(vstream["height"])
    rate_str = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "30/1"
    num, den = rate_str.split("/")
    fps = float(num) / float(den) if float(den) != 0 else 30.0

    nb_frames = int(vstream.get("nb_frames") or 0) if str(vstream.get("nb_frames") or "0").isdigit() else 0
    if nb_frames == 0:
        duration = float(data.get("format", {}).get("duration") or 0.0)
        nb_frames = int(round(duration * fps))

    return VideoInfo(width=width, height=height, fps=fps, nb_frames=nb_frames, has_audio=has_audio,
                     color_space=vstream.get("color_space") or "unknown",
                     color_transfer=vstream.get("color_transfer") or "unknown",
                     color_primaries=vstream.get("color_primaries") or "unknown")


class VideoReader:
    """Stream raw RGB24 frames from FFmpeg stdout."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.info = probe_video(self.path)
        self._proc: subprocess.Popen | None = None
        self._stderr = None

    def __enter__(self) -> "VideoReader":
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(self.path),
            "-map", "0:v:0", "-an", "-sn", "-dn",
            "-fps_mode", "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        self._stderr = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self._stderr)
        except BaseException:
            self._stderr.close()
            raise
        return self

    def frames(self) -> Iterator[np.ndarray]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("VideoReader must be used as a context manager.")
        frame_bytes = self.info.width * self.info.height * 3
        while True:
            raw = self._proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                code = self._proc.wait()
                if code:
                    self._stderr.seek(0)
                    raise RuntimeError(f"FFmpeg decoding failed: {self._stderr.read().decode('utf-8', errors='replace')}")
                if raw:
                    raise RuntimeError("FFmpeg returned an incomplete RGB frame")
                break
            yield np.frombuffer(raw, dtype=np.uint8).reshape(
                (self.info.height, self.info.width, 3)
            )

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is not None:
            # Terminate before closing stdout: early-stop decoding can be blocked
            # writing the next frame into a full pipe (especially on Windows).
            if self._proc.poll() is None:
                self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            if self._proc.stdout:
                self._proc.stdout.close()
            self._proc = None
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None


class VideoWriter:
    """Write raw RGB24 frames into FFmpeg stdin, copying audio/metadata from source."""

    def __init__(
        self,
        output_path: str | Path,
        info: VideoInfo,
        source_path: str | Path | None = None,
        crf: int = 18,
        preset: str = "medium",
        color_space: str | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.info = info
        self.source_path = Path(source_path) if source_path else None
        self.crf = crf
        self.preset = preset
        self.color_space = color_space or info.color_space
        self._proc: subprocess.Popen | None = None
        self._stderr = None

    def __enter__(self) -> "VideoWriter":
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.info.width}x{self.info.height}",
            "-r",
            f"{self.info.fps:.6f}",
            "-i",
            "-",
        ]
        if self.source_path is not None and self.info.has_audio:
            cmd += ["-i", str(self.source_path), "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy", "-shortest"]
        filters = []
        frame_tags = []
        if self.color_space not in ("unknown", "unspecified", ""):
            filters.append(f"scale=out_color_matrix={self.color_space}:out_range=tv")
            frame_tags.append(f"colorspace={self.color_space}")
            cmd += ["-colorspace", self.color_space]
        transfer = "bt709" if self.color_space == "bt709" else self.info.color_transfer
        primaries = "bt709" if self.color_space == "bt709" else self.info.color_primaries
        if transfer not in ("unknown", "unspecified", ""):
            cmd += ["-color_trc", transfer]
            frame_tags.append(f"color_trc={transfer}")
        if primaries not in ("unknown", "unspecified", ""):
            cmd += ["-color_primaries", primaries]
            frame_tags.append(f"color_primaries={primaries}")
        # FFmpeg 8 propagates frame-level tags over encoder defaults; set both.
        if frame_tags:
            filters.append("setparams=" + ":".join(frame_tags))
        if filters:
            cmd += ["-vf", ",".join(filters)]
        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            self.preset,
            "-crf",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.output_path),
        ]
        self._stderr = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._stderr)
        except BaseException:
            self._stderr.close()
            raise
        return self

    def write(self, frame_rgb_uint8: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("VideoWriter must be used as a context manager.")
        if frame_rgb_uint8.shape != (self.info.height, self.info.width, 3):
            raise ValueError("frame shape does not match video dimensions")
        self._proc.stdin.write(np.ascontiguousarray(frame_rgb_uint8, dtype=np.uint8).tobytes())

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                code = self._proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
                code = -1
            self._stderr.seek(0)
            stderr = self._stderr.read().decode("utf-8", errors="ignore")
            self._stderr.close()
            self._stderr = None
            self._proc = None
            if code != 0 and exc_type is None:
                raise RuntimeError(f"FFmpeg encoding failed (exit {code}): {stderr}")
