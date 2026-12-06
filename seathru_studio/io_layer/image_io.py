"""Image loading, RAW linear demosaicing, and sRGB <-> Linear conversions."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageOps

RAW_EXTENSIONS = frozenset(
    {".orf", ".dng", ".cr2", ".cr3", ".nef", ".arw", ".rw2", ".raf", ".pef", ".srw"}
)


def is_raw_file(path: str | Path) -> bool:
    """Return True if path has a known camera RAW extension."""
    return Path(path).suffix.lower() in RAW_EXTENSIONS


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    """Convert sRGB float image in [0, 1] to linear light intensity (IEC 61966-2-1)."""
    x = np.clip(img.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(
        np.float32
    )


def linear_to_srgb(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """Convert linear float image in [0, 1] to display-referred sRGB float [0, 1]."""
    x = np.clip(img.astype(np.float32, copy=False), 0.0, 1.0)
    if abs(gamma - 2.2) < 1e-3:
        return np.where(
            x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055
        ).astype(np.float32)
    return np.power(np.maximum(x, 0.0), 1.0 / gamma).astype(np.float32)


def load_linear_image(
    path: str | Path,
    raw_color_space: Literal["raw", "srgb"] = "raw",
    use_camera_wb: bool = False,
) -> np.ndarray:
    """Load a RAW or standard image into linear float32 RGB in [0.0, 1.0].

    RAW files are demosaiced linearly via rawpy (gamma=1.0, no auto-bright, 16-bit).
    Standard images (JPG/PNG/TIFF) are converted from sRGB to linear via inverse EOTF.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")

    if is_raw_file(p):
        import rawpy

        cs = rawpy.ColorSpace.sRGB if raw_color_space == "srgb" else rawpy.ColorSpace.raw
        with rawpy.imread(str(p)) as raw:
            kwargs: dict = dict(
                gamma=(1, 1),
                no_auto_bright=True,
                use_camera_wb=use_camera_wb,
                output_bps=16,
                output_color=cs,
            )
            if not use_camera_wb:
                kwargs["user_wb"] = [1.0, 1.0, 1.0, 1.0]
            rgb16 = raw.postprocess(**kwargs)
        return (rgb16.astype(np.float32) / 65535.0).clip(0.0, 1.0)

    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return srgb_to_linear(arr)


def load_preview_srgb(path: str | Path) -> np.ndarray:
    """Load an sRGB uint8 [H, W, 3] preview suitable for monocular depth estimation.

    Monocular depth models (e.g. Depth Anything V2) are trained on display-referred sRGB
    images; feeding them gamma-encoded, contrast-visible RGB yields much cleaner edges
    than dark raw linear data.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")

    if is_raw_file(p):
        import rawpy

        with rawpy.imread(str(p)) as raw:
            rgb8 = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=False,
                output_bps=8,
                output_color=rawpy.ColorSpace.sRGB,
            )
        return rgb8

    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def get_camera_to_srgb_matrix(path: str | Path) -> np.ndarray | None:
    """Compute a row-normalized 3x3 camera-RGB -> linear-sRGB color matrix from RAW metadata.

    Returns None for non-RAW images or if the RAW file has no valid color matrix.
    Because each row sums to 1.0, neutral gray (1, 1, 1) after white balance remains
    neutral gray while restoring true sRGB color primaries and saturation.
    """
    p = Path(path)
    if not is_raw_file(p):
        return None
    try:
        import rawpy

        # Standard D65 XYZ -> linear sRGB matrix
        xyz_to_srgb = np.array(
            [
                [3.2404542, -1.5371385, -0.4985314],
                [-0.9692660, 1.8760108, 0.0415560],
                [0.0556434, -0.2040259, 1.0572252],
            ],
            dtype=np.float64,
        )
        with rawpy.imread(str(p)) as raw:
            # raw.rgb_xyz_matrix is 4x3 mapping XYZ -> camera RGB; top 3x3 is RGB channels
            xyz_to_cam = np.asarray(raw.rgb_xyz_matrix[:3, :3], dtype=np.float64)
        if np.allclose(xyz_to_cam, 0.0) or abs(np.linalg.det(xyz_to_cam)) < 1e-8:
            return None
        cam_to_xyz = np.linalg.inv(xyz_to_cam)
        cam_to_srgb = xyz_to_srgb @ cam_to_xyz
        # Normalize rows so balanced neutral white (1,1,1) maps to (1,1,1)
        row_sums = cam_to_srgb.sum(axis=1, keepdims=True)
        if np.any(np.abs(row_sums) < 1e-6):
            return None
        cam_to_srgb = cam_to_srgb / row_sums
        return cam_to_srgb.astype(np.float32)
    except Exception:
        return None


def save_image(path: str | Path, img_rgb: np.ndarray, quality: int = 95) -> Path:
    """Save an RGB uint8 (or float [0, 1]) image to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if img_rgb.dtype != np.uint8:
        arr = np.clip(img_rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    else:
        arr = img_rgb
    im = Image.fromarray(arr, mode="RGB")
    save_kwargs = {"quality": quality} if out.suffix.lower() in {".jpg", ".jpeg", ".webp"} else {}
    im.save(out, **save_kwargs)
    return out
