"""Temporal EMA smoothing for optical parameters with scene-cut detection."""

from __future__ import annotations

import numpy as np
import cv2

from ..core_seathru.attenuation import AttenParams
from ..core_seathru.backscatter import BackscatterParams
from ..core_seathru.postprocess import ToneStats


class DepthTemporalSmoother:
    """Depth EMA with a responsive weight in pixels with changing BT.709 luma."""

    def __init__(self, alpha: float = 0.25, motion_threshold: float = 0.08) -> None:
        if not 0.0 < alpha <= 1.0 or motion_threshold <= 0:
            raise ValueError("alpha must be in (0, 1] and motion_threshold positive")
        self.alpha = float(alpha)
        self.motion_threshold = float(motion_threshold)
        self.reset()

    def reset(self) -> None:
        self._depth = None
        self._luma = None

    def smooth(self, depth: np.ndarray, frame_rgb_u8: np.ndarray,
               reset_on_cut: bool = False) -> np.ndarray:
        z = np.asarray(depth, dtype=np.float32)
        if z.shape != frame_rgb_u8.shape[:2]:
            raise ValueError("depth and frame shapes must match")
        luma = frame_rgb_u8.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32) / 255.0
        if reset_on_cut or self._depth is None or self._depth.shape != z.shape:
            self._depth = z.copy()
        else:
            motion = cv2.GaussianBlur(np.abs(luma - self._luma), (5, 5), 0)
            responsive = min(1.0, max(self.alpha * 3.0, 0.85))
            weight = self.alpha + (responsive - self.alpha) * np.clip(motion / self.motion_threshold, 0, 1)
            self._depth += weight * (z - self._depth)
        self._luma = luma
        return self._depth.copy()


class ToneTemporalFilter:
    """EMA of the statistics used for white balance and exposure."""

    def __init__(self, alpha: float = 0.15) -> None:
        self.alpha = float(alpha)
        self.reset()

    def reset(self) -> None:
        self._stats = None

    def smooth(self, stats: ToneStats, reset_on_cut: bool = False) -> ToneStats:
        if self._stats is None or reset_on_cut:
            self._stats = stats
        else:
            self._stats = ToneStats.interpolate(self._stats, stats, self.alpha)
        return self._stats


class TemporalParamFilter:
    """Applies Exponential Moving Average (EMA) to Sea-Thru physical parameters across frames."""

    def __init__(self, alpha: float = 0.15, scene_cut_threshold: float = 0.25) -> None:
        self.alpha = float(np.clip(alpha, 0.01, 1.0))
        self.scene_cut_threshold = float(scene_cut_threshold)
        self._prev_bs: np.ndarray | None = None
        self._prev_atten: np.ndarray | None = None
        self._prev_thumb: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_bs = None
        self._prev_atten = None
        self._prev_thumb = None

    @staticmethod
    def interpolate(bs_start: BackscatterParams, atten_start: AttenParams,
                    bs_end: BackscatterParams, atten_end: AttenParams,
                    t: float) -> tuple[BackscatterParams, AttenParams]:
        t = float(np.clip(t, 0.0, 1.0))
        return (BackscatterParams.from_array((1 - t) * bs_start.as_array() + t * bs_end.as_array()),
                AttenParams.from_array((1 - t) * atten_start.as_array() + t * atten_end.as_array()))

    def is_scene_cut(self, frame_rgb_u8: np.ndarray) -> bool:
        """Detect abrupt scene changes via downsampled L1 frame difference."""
        thumb = frame_rgb_u8[::16, ::16, :].astype(np.float32) / 255.0
        if self._prev_thumb is None or self._prev_thumb.shape != thumb.shape:
            self._prev_thumb = thumb
            return False
        diff = float(np.mean(np.abs(thumb - self._prev_thumb)))
        self._prev_thumb = thumb
        return diff >= self.scene_cut_threshold

    def smooth(
        self,
        bs_params: BackscatterParams,
        atten_params: AttenParams,
        reset_on_cut: bool = False,
    ) -> tuple[BackscatterParams, AttenParams]:
        curr_bs = bs_params.as_array()
        curr_atten = atten_params.as_array()

        if reset_on_cut or self._prev_bs is None or self._prev_atten is None:
            self._prev_bs = curr_bs.copy()
            self._prev_atten = curr_atten.copy()
            return bs_params, atten_params

        a = self.alpha
        self._prev_bs = (1.0 - a) * self._prev_bs + a * curr_bs
        self._prev_atten = (1.0 - a) * self._prev_atten + a * curr_atten
        return BackscatterParams.from_array(self._prev_bs), AttenParams.from_array(self._prev_atten)
