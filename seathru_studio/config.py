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
    illuminant_p: float = 0.5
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

    # Stage 5: Photo finish (post-processing)
    wb_mode: Literal["gray_world", "percentile", "none"] = "gray_world"
    wb_percentile_low: float = 0.5
    wb_percentile_high: float = 99.5
    black_point_pct: float = 0.5
    camera_matrix_weight: float = 0.35
    chroma_denoise_strength: float = 6.0
    highlight_rolloff: float = 0.95
    gamma: float = 2.2

    # Video pipeline settings
    video_keyframe_interval: int = 12
    video_ema_alpha: float = 0.15
    video_scene_cut_threshold: float = 0.25

    # Runtime settings
    device: Literal["auto", "cuda", "cpu"] = "auto"
    seed: int = 42
    extra: dict = field(default_factory=dict)
