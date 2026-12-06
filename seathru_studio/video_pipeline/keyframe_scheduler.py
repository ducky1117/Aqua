"""Bounded look-ahead keyframe interpolation for temporally stable video."""
from __future__ import annotations

from collections import deque
from itertools import islice
from pathlib import Path
from dataclasses import replace
import time

import cv2
import numpy as np

from ..config import SeaThruConfig
from ..core_seathru.pipeline import SeaThruPipeline
from ..core_seathru.postprocess import ToneStats, estimate_tone_stats
from ..depth_engine import DepthEstimator
from ..io_layer import VideoReader, VideoWriter, srgb_to_linear
from .temporal_filter import TemporalParamFilter, DepthTemporalSmoother, ToneTemporalFilter


class VideoSeaThruProcessor:
    """Fit endpoints, then emit each buffered segment in presentation order.

    At most one keyframe interval of full-resolution RGB/depth is retained.
    process_video keeps its integer return API; last_stats contains diagnostics.
    """

    def __init__(self, config: SeaThruConfig | None = None,
                 depth_estimator: DepthEstimator | None = None) -> None:
        cfg = config or SeaThruConfig()
        self.cfg = replace(cfg, max_gain=min(cfg.max_gain, cfg.video_max_gain))
        self.pipeline = SeaThruPipeline(self.cfg, depth_estimator=depth_estimator)
        self.pipeline.video_mode = True
        self.temporal = TemporalParamFilter(self.cfg.video_ema_alpha, self.cfg.video_scene_cut_threshold)
        self.depth_temporal = DepthTemporalSmoother(self.cfg.video_depth_ema_alpha)
        self.tone_temporal = ToneTemporalFilter(self.cfg.video_tone_ema_alpha)
        self.last_stats: dict[str, float | int] = {}

    def _depth(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        scale = self.cfg.video_depth_scale
        small = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA) if scale < 1 else frame
        depth = self.pipeline.estimate_depth(small)
        return cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR) if depth.shape != (h, w) else depth

    def _fit(self, frame: np.ndarray, depth: np.ndarray, cut: bool):
        h, w = frame.shape[:2]
        scale = min(1.0, self.cfg.video_fit_max_dim / max(h, w))
        if scale < 1.0:
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            depth = cv2.resize(depth, size, interpolation=cv2.INTER_AREA)
        linear = srgb_to_linear(frame.astype(np.float32) / 255.0)
        raw_bs, raw_atten, *_ = self.pipeline.fit_parameters(linear, depth)
        bs, atten = self.temporal.smooth(raw_bs, raw_atten, reset_on_cut=cut)
        # Reuse the exact recovery and subject/water selection used by the photo pipeline.
        _, _, direct, recovered = self.pipeline.apply_with_params(linear, depth, bs, atten, preview_u8=frame)
        mask = self.pipeline._water_mask(linear, direct, depth, frame)
        tone = self.tone_temporal.smooth(estimate_tone_stats(
            recovered, black_point_pct=self.cfg.black_point_pct, water_mask=mask,
            wb_scale_limits=(0.55, 2.2)), reset_on_cut=cut)
        return bs, atten, tone

    def process_video(self, input_path: str | Path, output_path: str | Path,
                      max_frames: int | None = None) -> int:
        """Restore a video, preserve its audio, and publish timings in last_stats."""
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be positive")
        if Path(input_path).resolve() == Path(output_path).resolve():
            raise ValueError("input and output paths must differ")
        self.temporal.reset()
        self.depth_temporal.reset()
        self.tone_temporal.reset()
        started = time.perf_counter()
        processed = fits = cuts = 0
        recent = deque([(0, started)], maxlen=31)
        interval = max(1, self.cfg.video_keyframe_interval)
        pending = []
        endpoint = None
        with VideoReader(input_path) as reader:
            total = min(reader.info.nb_frames, max_frames) if max_frames and reader.info.nb_frames else (max_frames or reader.info.nb_frames)
            with VideoWriter(output_path, reader.info, source_path=input_path,
                             crf=self.cfg.video_crf, preset=self.cfg.video_preset) as writer:
                def flush(end=None):
                    nonlocal processed
                    if not pending:
                        return
                    bs0, at0, tone0 = endpoint
                    for i, (frame, depth) in enumerate(pending):
                        bs, at, tone = bs0, at0, tone0
                        if end is not None and self.cfg.video_interpolate:
                            t = i / len(pending)
                            bs, at = self.temporal.interpolate(bs0, at0, end[0], end[1], t)
                            tone = ToneStats.interpolate(tone0, end[2], t)
                        out = self.pipeline.apply_video_frame(frame, depth, bs, at, tone)
                        writer.write(out)
                        processed += 1
                        now = time.perf_counter()
                        recent.append((processed, now))
                        if processed % 30 == 0:
                            fps = (processed - recent[0][0]) / max(now - recent[0][1], 1e-9)
                            elapsed = now - started
                            progress = f"{processed}/{total} ({100 * processed / total:.1f}%)" if total else f"{processed}/?"
                            eta = f"{(total - processed) / max(fps, 1e-9):.0f}s" if total else "?"
                            print(f"[video] {progress} | {fps:.1f} fps | elapsed {elapsed:.0f}s | ETA {eta}", flush=True)
                    pending.clear()

                frames = reader.frames()
                if max_frames is not None:
                    frames = islice(frames, max_frames)
                for frame in frames:
                    cut = self.temporal.is_scene_cut(frame)
                    if cut:
                        flush()  # Never interpolate across a cut.
                        self.temporal.reset()
                        self.temporal.is_scene_cut(frame)
                        self.depth_temporal.reset()
                        self.tone_temporal.reset()
                        endpoint = None
                        cuts += 1
                    depth = self.depth_temporal.smooth(self._depth(frame), frame, reset_on_cut=cut)
                    if endpoint is None:
                        endpoint = self._fit(frame, depth, cut)
                        fits += 1
                    elif len(pending) >= interval:
                        end = self._fit(frame, depth, False)
                        fits += 1
                        flush(end)
                        endpoint = end
                    pending.append((frame, depth))
                flush()  # EOF/max_frames: hold the last known endpoint, without extrapolation.
        elapsed = time.perf_counter() - started
        self.last_stats = dict(frames_processed=processed, total_sec=elapsed,
                               avg_fps=processed / max(elapsed, 1e-9), keyframe_fits=fits, scene_cuts=cuts)
        print(f"[video] done: {processed} frames | {elapsed:.2f}s | {self.last_stats['avg_fps']:.2f} fps | {fits} fits | {cuts} cuts", flush=True)
        return processed
