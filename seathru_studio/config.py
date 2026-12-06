"""Configuration dataclasses for Sea-Thru Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass
class SeaThruConfig:
    """Hyperparameters for the 5-stage Sea-Thru restoration pipeline."""

    # Stage 1: Linearization & Monocular Depth
    raw_color_space: Literal["raw", "srgb"] = "raw"
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    z_min: float = 1.5
    z_max: float = 9.0
    depth_smooth_sigma: float = 1.5
    depth_percentile_low: float = 1.0
    depth_percentile_high: float = 99.0

    # Stage 2: Backscatter estimation & removal
    n_bins: int = 10
    dark_pct: float = 0.01
    backscatter_restarts: int = 12
    min_direct_signal: float = 1e-4

    # Stage 3: Local Illuminant Map estimation
    illuminant_p: float = 0.08
    illuminant_f: float = 2.0
    illuminant_eps: float = 0.05
    illuminant_iters: int = 400
    illuminant_scale: float = 0.25
    guided_filter_radius: int = 16
    guided_filter_eps: float = 1e-3

    # Stage 4: Distance-dependent attenuation & scene recovery
    attenuation_restarts: int = 8
    attenuation_max_samples: int = 40000
    max_gain: float = 8.0
    z_clip: Optional[float] = None
    strength: float = 1.0
    near_preserve_z: float = 0.0
    auto_z_clip: bool = False  # Cap gain range at the 95th depth percentile
    bluewater_protect: float = 0.35

    # Stage 5: Photo finish (post-processing)
    wb_mode: Literal["gray_world", "percentile", "none"] = "gray_world"
    wb_percentile_low: float = 0.5
    wb_percentile_high: float = 99.5
    black_point_pct: float = 0.5
    camera_matrix_weight: float = 0.35
    chroma_denoise_strength: float = 6.0
    highlight_rolloff: float = 0.95
    gamma: float = 2.2
    far_desat_strength: float = 0.25
    far_desat_start_frac: float = 0.65
    contrast_strength: float = 0.35

    # Video pipeline settings
    video_keyframe_interval: int = 12
    video_ema_alpha: float = 0.08
    video_scene_cut_threshold: float = 0.25
    video_depth_ema_alpha: float = 0.25
    video_tone_ema_alpha: float = 0.08
    video_max_gain: float = 4.5
    video_fit_max_dim: int = 640
    video_depth_scale: float = 0.5
    video_interpolate: bool = True
    video_crf: int = 18
    video_preset: str = "medium"

    # Runtime settings
    device: Literal["auto", "cuda", "cpu"] = "auto"
    seed: int = 42
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.video_fit_max_dim < 1 or not 1 <= self.video_max_gain < float("inf"):
            raise ValueError("video fit dimension must be positive and gain finite and at least 1")
        for name in ("video_depth_ema_alpha", "video_tone_ema_alpha", "video_ema_alpha"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if not 0.0 < self.video_depth_scale <= 1.0:
            raise ValueError("video_depth_scale must be in (0, 1]")
        if self.video_keyframe_interval < 1 or not 0 <= self.video_crf <= 51:
            raise ValueError("video interval must be positive and CRF must be in [0, 51]")
        for name in ("bluewater_protect", "far_desat_strength", "far_desat_start_frac", "contrast_strength"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.z_clip is not None and (not 0.0 < self.z_clip < float("inf")):
            raise ValueError("z_clip must be finite and positive")
