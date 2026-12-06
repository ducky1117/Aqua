"""Temporal EMA smoothing for optical parameters with scene-cut detection."""

from __future__ import annotations

import numpy as np

from ..core_seathru.attenuation import AttenParams
from ..core_seathru.backscatter import BackscatterParams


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
