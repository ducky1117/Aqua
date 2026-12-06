"""Image and video I/O layer (linearization, RAW decoding, FFmpeg piping)."""

from .image_io import (
    RAW_EXTENSIONS,
    get_camera_to_srgb_matrix,
    is_raw_file,
    linear_to_srgb,
    load_linear_image,
    load_preview_srgb,
    save_image,
    srgb_to_linear,
)
from .video_io import VideoInfo, VideoReader, VideoWriter, probe_video

__all__ = [
    "RAW_EXTENSIONS",
    "is_raw_file",
    "get_camera_to_srgb_matrix",
    "srgb_to_linear",
    "linear_to_srgb",
    "load_linear_image",
    "load_preview_srgb",
    "save_image",
    "VideoInfo",
    "VideoReader",
    "VideoWriter",
    "probe_video",
]
