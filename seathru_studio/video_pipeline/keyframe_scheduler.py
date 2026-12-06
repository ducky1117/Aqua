"""Keyframe-scheduled Sea-Thru video processor with EMA temporal stabilization."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import SeaThruConfig
from ..core_seathru.pipeline import SeaThruPipeline
from ..io_layer import VideoReader, VideoWriter, srgb_to_linear
from .temporal_filter import TemporalParamFilter


class VideoSeaThruProcessor:
    """Process an underwater video via FFmpeg pipe using keyframe fitting + EMA smoothing."""

    def __init__(self, config: SeaThruConfig | None = None) -> None:
        self.cfg = config or SeaThruConfig()
        self.pipeline = SeaThruPipeline(self.cfg)
        self.temporal = TemporalParamFilter(
            alpha=self.cfg.video_ema_alpha,
            scene_cut_threshold=self.cfg.video_scene_cut_threshold,
        )

    def process_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        max_frames: int | None = None,
    ) -> int:
        """Process video frames and write restored video with original audio preserved."""
        self.temporal.reset()
        bs_params = None
        atten_params = None
        processed = 0

        with VideoReader(input_path) as reader:
            with VideoWriter(output_path, reader.info, source_path=input_path) as writer:
                for idx, frame_u8 in enumerate(reader.frames()):
                    if max_frames is not None and idx >= max_frames:
                        break

                    scene_cut = self.temporal.is_scene_cut(frame_u8)
                    linear = srgb_to_linear(frame_u8.astype(np.float32) / 255.0)
                    depth = self.pipeline.estimate_depth(frame_u8)

                    need_fit = (
                        bs_params is None
                        or atten_params is None
                        or scene_cut
                        or (idx % max(1, self.cfg.video_keyframe_interval) == 0)
                    )
                    if need_fit:
                        raw_bs, raw_atten, *_ = self.pipeline.fit_parameters(linear, depth)
                        bs_params, atten_params = self.temporal.smooth(
                            raw_bs, raw_atten, reset_on_cut=scene_cut
                        )

                    restored_u8, *_ = self.pipeline.apply_with_params(
                        linear, depth, bs_params, atten_params
                    )
                    writer.write(restored_u8)
                    processed += 1

                    if processed % 30 == 0:
                        total = reader.info.nb_frames or "?"
                        print(f"[video] processed {processed}/{total} frames...")

        return processed
