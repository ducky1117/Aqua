"""Core Sea-Thru physical underwater image restoration modules."""

from .attenuation import AttenChannelParams, AttenParams, compute_open_water_mask, evaluate_attenuation, fit_attenuation, recover_scene
from .backscatter import (
    BackscatterChannelParams,
    BackscatterParams,
    evaluate_backscatter,
    fit_backscatter,
    remove_backscatter,
    sample_dark_pixels,
)
from .illuminant import estimate_illuminant, guided_filter
from .pipeline import SeaThruPipeline, SeaThruResult
from .postprocess import photo_finish

__all__ = [
    "BackscatterChannelParams",
    "BackscatterParams",
    "sample_dark_pixels",
    "fit_backscatter",
    "evaluate_backscatter",
    "remove_backscatter",
    "estimate_illuminant",
    "guided_filter",
    "AttenChannelParams",
    "AttenParams",
    "fit_attenuation",
    "evaluate_attenuation",
    "recover_scene",
    "compute_open_water_mask",
    "photo_finish",
    "SeaThruPipeline",
    "SeaThruResult",
]
