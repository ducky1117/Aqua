"""Local web preview UI: photo discovery, per-photo fitting cache, and FastAPI endpoints.

Architecture
------------
``PreviewEngine`` holds all state and heavy computation and is usable without HTTP:

* ``discover_photos`` scans the media directories (non-recursive, ``outputs/`` excluded).
* ``PreviewEngine.load`` runs the expensive stages once per photo — image load, monocular
  depth (``SeaThruPipeline.estimate_depth``), and backscatter/illuminant/attenuation fitting
  (``SeaThruPipeline.fit_parameters``) — then stores a full-resolution copy plus a
  downscaled working copy (longest edge ``<= preview_max_dim``) of everything needed to
  re-render.
* ``PreviewEngine.render`` only runs ``recover_scene`` + ``photo_finish`` on the cached
  preview arrays, so slider changes re-render in tens of milliseconds.

Parameters are forward compatible: every slider is passed to ``recover_scene`` and/or
``photo_finish`` only if that function's signature accepts it (``inspect.signature``),
so new tuning knobs light up automatically once the core functions grow them. Slider
defaults are read from the engine's ``SeaThruConfig`` instance, so core default changes
propagate to the UI without edits here.

Post-WB bluewater wiring is discovered the same way: when the core exposes
``attenuation.compute_open_water_mask`` and ``photo_finish`` accepts ``water_mask`` /
``original_preview_u8``, the engine computes the open-water mask lazily per render tier
(cached on ``(tier, far_desat_start_frac)``) and forwards it together with the tier's
original sRGB preview, so dragging other sliders never recomputes the mask.

``create_app`` wraps the engine in a FastAPI app serving a zero-build single-page UI from
``seathru_studio/ui/static``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import cv2
import numpy as np

from ..config import SeaThruConfig
from ..core_seathru import attenuation as _attenuation_mod
from ..core_seathru import postprocess as _postprocess_mod
from ..core_seathru.attenuation import AttenParams
from ..core_seathru.backscatter import CHANNEL_NAMES, BackscatterParams
from ..core_seathru.pipeline import SeaThruPipeline
from ..depth_engine.base_depth import DepthEstimator
from ..depth_engine.depth_calibrator import render_depth_colormap
from ..io_layer import (
    get_camera_to_srgb_matrix,
    is_raw_file,
    load_linear_image,
    load_preview_srgb,
    save_image,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
PHOTO_EXTENSIONS = frozenset({".orf", ".jpg", ".jpeg", ".png"})
EXCLUDED_DIR_NAMES = frozenset({"outputs"})
WB_MODES = ("gray_world", "percentile", "none")
# "draft" renders at half the preview size while a slider is being dragged; "preview" is the
# settled interactive quality; "full" is the full-resolution export.
RENDER_TIERS = ("draft", "preview")
DRAFT_MIN_DIM = 320

# Arguments supplied structurally by the engine; never treated as user sliders.
_STRUCTURAL_ARGS = frozenset(
    {
        "direct_signal",
        "depth",
        "atten_params",
        "original_linear",
        "recovered_linear",
        "color_matrix",
        "water_mask",
        "original_preview_u8",
        "guide_rgb",
    }
)
# Bounded per-photo water-mask cache (tiers x distinct far_desat_start_frac values).
_WATER_MASK_CACHE_MAX = 8


# ---------------------------------------------------------------------------
# Parameter contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParamSpec:
    """UI slider / control specification."""

    name: str
    label: str
    group: str
    kind: str  # "float" | "optional_float" | "choice"
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple[str, ...] | None = None
    forward: bool = False  # Phase 1A tuning knob; enabled only if the core accepts it
    help: str = ""


GROUP_ATTEN = "Attenuation & Range"
GROUP_FAR = "Bluewater & Far-Field"
GROUP_TONE = "Color & Tone"


def _cfg_default(name: str, fallback: Any, cfg: SeaThruConfig | None = None) -> Any:
    """Default from ``SeaThruConfig`` when the field exists (forward compatible)."""
    try:
        return getattr(cfg if cfg is not None else SeaThruConfig(), name)
    except AttributeError:
        return fallback


def _build_param_specs() -> tuple[ParamSpec, ...]:
    d = _cfg_default
    return (
        ParamSpec("max_gain", "Max gain", GROUP_ATTEN, "float", d("max_gain", 8.0), 1.0, 20.0, 0.5,
                  help="Cap on the distance-dependent attenuation gain exp(beta_D(z)*z)."),
        ParamSpec("z_clip", "Range clip (m)", GROUP_ATTEN, "optional_float", d("z_clip", None), 2.0, 12.0, 0.25,
                  help="Optional max distance used for gain; disabled = no clamp."),
        ParamSpec("strength", "Strength", GROUP_ATTEN, "float", d("strength", 1.0), 0.0, 1.0, 0.02,
                  help="Linear blend between original and restored scene."),
        ParamSpec("near_preserve_z", "Near preserve (m)", GROUP_ATTEN, "float", d("near_preserve_z", 0.0), 0.0, 5.0, 0.1,
                  help="Smooth gain ramp protecting strobe-lit near subjects."),
        ParamSpec("bluewater_protect", "Bluewater protect", GROUP_FAR, "float", d("bluewater_protect", 0.35), 0.0, 1.0, 0.05,
                  forward=True, help="Keep open blue water from turning grey/magenta."),
        ParamSpec("far_desat_strength", "Far desaturation", GROUP_FAR, "float", d("far_desat_strength", 0.25), 0.0, 1.0, 0.05,
                  forward=True, help="Desaturate noisy far-field chroma."),
        ParamSpec("far_desat_start_frac", "Far desat start", GROUP_FAR, "float", d("far_desat_start_frac", 0.65), 0.2, 0.95, 0.05,
                  forward=True, help="Fraction of the range where far desaturation begins."),
        ParamSpec("camera_matrix_weight", "Camera matrix", GROUP_TONE, "float", d("camera_matrix_weight", 0.35), 0.0, 1.0, 0.05,
                  help="Damped camera->sRGB matrix weight (RAW only)."),
        ParamSpec("chroma_denoise_strength", "Chroma denoise", GROUP_TONE, "float", d("chroma_denoise_strength", 6.0), 0.0, 15.0, 0.5,
                  help="Bilateral chroma denoise (0 disables)."),
        ParamSpec("wb_mode", "White balance", GROUP_TONE, "choice", d("wb_mode", "gray_world"), choices=WB_MODES),
        ParamSpec("black_point_pct", "Black point %", GROUP_TONE, "float", d("black_point_pct", 0.5), 0.0, 3.0, 0.1),
        ParamSpec("highlight_rolloff", "Highlight roll-off", GROUP_TONE, "float", d("highlight_rolloff", 0.95), 0.70, 1.0, 0.01),
        ParamSpec("gamma", "Gamma", GROUP_TONE, "float", d("gamma", 2.2), 1.6, 2.8, 0.05),
        ParamSpec("contrast_strength", "Local contrast", GROUP_TONE, "float", d("contrast_strength", 0.20), 0.0, 1.0, 0.05,
                  forward=True, help="Local contrast boost after tone mapping."),
    )


PARAM_SPECS: tuple[ParamSpec, ...] = _build_param_specs()
_SPEC_BY_NAME = {s.name: s for s in PARAM_SPECS}


def default_params(cfg: SeaThruConfig | None = None) -> dict[str, Any]:
    """Slider defaults; with ``cfg`` the values come from that config instance (clamped)."""
    if cfg is None:
        return {s.name: s.default for s in PARAM_SPECS}
    out: dict[str, Any] = {}
    for s in PARAM_SPECS:
        v = _cfg_default(s.name, s.default, cfg)
        if s.kind == "choice":
            v = v if s.choices and v in s.choices else s.default
        elif s.kind == "optional_float" and v is None:
            pass
        else:
            try:
                f = float(v)
                v = float(np.clip(f, s.min, s.max)) if np.isfinite(f) else s.default
            except (TypeError, ValueError):
                v = s.default
        out[s.name] = v
    return out


def sanitize_params(raw: dict[str, Any] | None, defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge user params onto defaults, clamping numerics and rejecting unknown keys."""
    out = dict(defaults) if defaults is not None else default_params()
    if not raw:
        return out
    for name, value in raw.items():
        spec = _SPEC_BY_NAME.get(name)
        if spec is None:
            continue
        if spec.kind == "choice":
            if isinstance(value, str) and spec.choices and value in spec.choices:
                out[name] = value
            continue
        if spec.kind == "optional_float" and (value is None or value is False or value == ""):
            out[name] = None
            continue
        try:
            f = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(f):
            continue
        out[name] = float(np.clip(f, spec.min, spec.max))
    return out


def _accepted_kwargs(fn: Callable) -> set[str]:
    sig = inspect.signature(fn)
    return {
        n
        for n, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


# ---------------------------------------------------------------------------
# Photo discovery
# ---------------------------------------------------------------------------


@dataclass
class PhotoInfo:
    photo_id: str
    name: str
    path: Path
    directory: str
    is_raw: bool
    size_bytes: int

    def to_json(self, cached: bool = False) -> dict[str, Any]:
        return {
            "id": self.photo_id,
            "name": self.name,
            "path": str(self.path),
            "dir": self.directory,
            "kind": "RAW" if self.is_raw else self.path.suffix.lstrip(".").upper(),
            "is_raw": self.is_raw,
            "size_bytes": self.size_bytes,
            "cached": cached,
        }


def _photo_id(path: Path) -> str:
    return hashlib.sha1(str(path).lower().encode("utf-8")).hexdigest()[:12]


def default_media_dirs(base: Path | None = None) -> list[Path]:
    root = Path(base) if base is not None else Path.cwd()
    return [root, root / "Test"]


def discover_photos(media_dirs: Iterable[Path]) -> list[PhotoInfo]:
    """List supported photos (non-recursive) in each media dir, skipping ``outputs/``."""
    found: list[PhotoInfo] = []
    seen: set[Path] = set()
    for d in media_dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        if any(part.lower() in EXCLUDED_DIR_NAMES for part in d.resolve().parts):
            continue
        for p in sorted(d.iterdir(), key=lambda x: x.name.lower()):
            if not p.is_file() or p.suffix.lower() not in PHOTO_EXTENSIONS:
                continue
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            found.append(
                PhotoInfo(
                    photo_id=_photo_id(rp),
                    name=p.name,
                    path=rp,
                    directory=d.name or str(d),
                    is_raw=is_raw_file(p),
                    size_bytes=p.stat().st_size,
                )
            )
    return found


# ---------------------------------------------------------------------------
# Mock depth (CPU tests / --mock-depth)
# ---------------------------------------------------------------------------


class MockDepthEstimator(DepthEstimator):
    """Fast deterministic disparity: bottom rows near, top rows far, plus a luminance hint."""

    is_disparity = True

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, rgb_uint8: np.ndarray) -> np.ndarray:
        self.calls += 1
        h, w = rgb_uint8.shape[:2]
        rows = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
        lum = rgb_uint8.astype(np.float32).mean(axis=2) / 255.0
        return (0.85 * rows + 0.15 * lum).astype(np.float32)


# ---------------------------------------------------------------------------
# Fitting cache
# ---------------------------------------------------------------------------


@dataclass
class CachedPhoto:
    info: PhotoInfo
    full_linear: np.ndarray
    full_depth: np.ndarray
    full_direct: np.ndarray
    preview_linear: np.ndarray
    preview_u8: np.ndarray
    preview_depth: np.ndarray
    preview_direct: np.ndarray
    draft_linear: np.ndarray
    draft_depth: np.ndarray
    draft_direct: np.ndarray
    color_matrix: Optional[np.ndarray]
    bs_params: BackscatterParams
    atten_params: AttenParams
    timings_sec: dict[str, float]
    fit_count: int = 1
    # Original sRGB at full / draft resolution (``preview_u8`` is the preview tier).
    full_u8: Optional[np.ndarray] = None
    draft_u8: Optional[np.ndarray] = None
    _jpeg_cache: dict[str, bytes] = field(default_factory=dict)
    # Open-water masks keyed on (tier, far_desat_start_frac); see PreviewEngine.water_mask_for.
    _water_masks: "OrderedDict[tuple[str, float], np.ndarray]" = field(default_factory=OrderedDict)
    water_mask_computes: int = 0

    @property
    def full_shape(self) -> tuple[int, int]:
        return int(self.full_linear.shape[0]), int(self.full_linear.shape[1])

    @property
    def preview_shape(self) -> tuple[int, int]:
        return int(self.preview_linear.shape[0]), int(self.preview_linear.shape[1])

    @property
    def draft_shape(self) -> tuple[int, int]:
        return int(self.draft_linear.shape[0]), int(self.draft_linear.shape[1])

    def arrays(self, tier: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(linear, depth, direct) for render tier ``full`` | ``preview`` | ``draft``."""
        if tier == "full":
            return self.full_linear, self.full_depth, self.full_direct
        if tier == "draft":
            return self.draft_linear, self.draft_depth, self.draft_direct
        return self.preview_linear, self.preview_depth, self.preview_direct

    def original_u8(self, tier: str) -> np.ndarray:
        """Original (un-restored) sRGB uint8 at the given tier's resolution."""
        if tier == "full":
            return self.full_u8 if self.full_u8 is not None else _resize_to(self.preview_u8, self.full_shape)
        if tier == "draft":
            return self.draft_u8 if self.draft_u8 is not None else _resize_to(self.preview_u8, self.draft_shape)
        return self.preview_u8


def _resize_to(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    if img.shape[0] == h and img.shape[1] == w:
        return img
    shrinking = img.shape[0] >= h and img.shape[1] >= w
    interp = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def _preview_hw(h: int, w: int, max_dim: int) -> tuple[int, int]:
    longest = max(h, w)
    if max_dim <= 0 or longest <= max_dim:
        return h, w
    s = max_dim / float(longest)
    return max(1, int(round(h * s))), max(1, int(round(w * s)))


def encode_jpeg(rgb_u8: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


_PRESET_NAME_RE = re.compile(r"[^A-Za-z0-9_.\- ]+")


def sanitize_preset_name(name: str) -> str:
    cleaned = _PRESET_NAME_RE.sub("_", str(name or "")).strip(" ._")
    cleaned = cleaned.replace(" ", "_")[:64]
    if not cleaned:
        raise ValueError("Preset name is empty after sanitizing")
    return cleaned


class PreviewEngine:
    """Photo discovery + per-photo fitting cache + fast re-rendering."""

    def __init__(
        self,
        media_dirs: Sequence[Path] | None = None,
        *,
        config: SeaThruConfig | None = None,
        depth_estimator: DepthEstimator | None = None,
        preview_max_dim: int = 1280,
        output_dir: Path | None = None,
        max_cached: int = 2,
    ) -> None:
        self.media_dirs = [Path(d) for d in (media_dirs or default_media_dirs())]
        self.cfg = config or SeaThruConfig()
        self.defaults = default_params(self.cfg)
        self.pipeline = SeaThruPipeline(self.cfg, depth_estimator=depth_estimator)
        self.preview_max_dim = int(preview_max_dim)
        self.output_dir = Path(output_dir) if output_dir is not None else Path.cwd() / "outputs"
        self.preset_dir = self.output_dir / "presets"
        self.max_cached = max(1, int(max_cached))

        self._photos: dict[str, PhotoInfo] = {}
        self._cache: "OrderedDict[str, CachedPhoto]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self._load_locks: dict[str, threading.Lock] = {}
        self.refresh_capabilities()
        self.refresh_photos()

    # -- capabilities -------------------------------------------------------

    def refresh_capabilities(self) -> None:
        """Re-inspect core signatures (call after hot-reloading core modules)."""
        self._recover_fn = _attenuation_mod.recover_scene
        self._finish_fn = _postprocess_mod.photo_finish
        self.recover_args = _accepted_kwargs(self._recover_fn)
        self.finish_args = _accepted_kwargs(self._finish_fn)
        self._water_mask_fn = getattr(_attenuation_mod, "compute_open_water_mask", None)
        self.water_mask_args = _accepted_kwargs(self._water_mask_fn) if callable(self._water_mask_fn) else set()
        # Water mask is only worth computing when photo_finish can consume it.
        self.water_mask_enabled = callable(self._water_mask_fn) and "water_mask" in self.finish_args

    def sanitize(self, raw: dict[str, Any] | None) -> dict[str, Any]:
        """``sanitize_params`` using this engine's config-derived defaults."""
        return sanitize_params(raw, self.defaults)

    def param_targets(self, name: str) -> list[str]:
        targets = []
        if name in self.recover_args and name not in _STRUCTURAL_ARGS:
            targets.append("recover_scene")
        if name in self.finish_args and name not in _STRUCTURAL_ARGS:
            targets.append("photo_finish")
        return targets

    def capabilities(self) -> dict[str, Any]:
        params = []
        for s in PARAM_SPECS:
            d = asdict(s)
            d["choices"] = list(s.choices) if s.choices else None
            d["default"] = self.defaults.get(s.name, s.default)
            d["targets"] = self.param_targets(s.name)
            d["supported"] = bool(d["targets"])
            params.append(d)
        groups: list[str] = []
        for s in PARAM_SPECS:
            if s.group not in groups:
                groups.append(s.group)
        return {
            "params": params,
            "groups": groups,
            "defaults": dict(self.defaults),
            "supported": [p["name"] for p in params if p["supported"]],
            "unsupported": [p["name"] for p in params if not p["supported"]],
            "recover_scene_args": sorted(self.recover_args),
            "photo_finish_args": sorted(self.finish_args),
            "photo_finish_accepts_depth": "depth" in self.finish_args,
            "open_water_mask": self.water_mask_enabled,
            "photo_finish_accepts_original_preview": "original_preview_u8" in self.finish_args,
            "wb_modes": list(WB_MODES),
            "preview_max_dim": self.preview_max_dim,
            "render_tiers": list(RENDER_TIERS),
            "media_dirs": [str(d) for d in self.media_dirs],
            "output_dir": str(self.output_dir),
        }

    # -- photos -------------------------------------------------------------

    def refresh_photos(self) -> list[PhotoInfo]:
        photos = discover_photos(self.media_dirs)
        for p in photos:
            self._photos[p.photo_id] = p
        return photos

    def list_photos(self) -> list[dict[str, Any]]:
        return [p.to_json(cached=p.photo_id in self._cache) for p in self.refresh_photos()]

    def get_info(self, photo_id: str) -> PhotoInfo:
        info = self._photos.get(photo_id)
        if info is None:
            self.refresh_photos()
            info = self._photos.get(photo_id)
        if info is None:
            raise KeyError(photo_id)
        return info

    def is_cached(self, photo_id: str) -> bool:
        return photo_id in self._cache

    # -- fitting ------------------------------------------------------------

    def _lock_for(self, photo_id: str) -> threading.Lock:
        with self._cache_lock:
            return self._load_locks.setdefault(photo_id, threading.Lock())

    def load(self, photo_id: str, refit: bool = False) -> tuple[CachedPhoto, bool]:
        """Return (cached entry, cache_hit). Runs depth + fitting on miss or ``refit``."""
        info = self.get_info(photo_id)
        with self._lock_for(photo_id):
            if not refit:
                with self._cache_lock:
                    hit = self._cache.get(photo_id)
                    if hit is not None:
                        self._cache.move_to_end(photo_id)
                        return hit, True
            prev = self._cache.get(photo_id)
            entry = self._fit(info)
            if prev is not None:
                entry.fit_count = prev.fit_count + 1
            with self._cache_lock:
                self._cache[photo_id] = entry
                self._cache.move_to_end(photo_id)
                while len(self._cache) > self.max_cached:
                    self._cache.popitem(last=False)
            return entry, False

    def _fit(self, info: PhotoInfo) -> CachedPhoto:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        linear = load_linear_image(info.path, raw_color_space=self.cfg.raw_color_space)
        preview_u8 = load_preview_srgb(info.path)
        if preview_u8.shape[:2] != linear.shape[:2]:
            preview_u8 = _resize_to(preview_u8, linear.shape[:2])
        color_matrix = get_camera_to_srgb_matrix(info.path) if self.cfg.raw_color_space == "raw" else None
        timings["load"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        depth = self.pipeline.estimate_depth(preview_u8)
        timings["depth"] = time.perf_counter() - t0

        bs_params, atten_params, _dark, _bs_map, direct, _illum, fit_t = self.pipeline.fit_parameters(linear, depth)
        timings.update(fit_t)

        t0 = time.perf_counter()
        hw = _preview_hw(linear.shape[0], linear.shape[1], self.preview_max_dim)
        draft_hw = _preview_hw(hw[0], hw[1], max(DRAFT_MIN_DIM, max(hw) // 2))
        p_linear = _resize_to(linear, hw)
        p_depth = _resize_to(depth.astype(np.float32, copy=False), hw)
        p_direct = _resize_to(direct.astype(np.float32, copy=False), hw)
        p_u8 = _resize_to(preview_u8, hw)
        entry = CachedPhoto(
            info=info,
            full_linear=linear,
            full_depth=depth.astype(np.float32, copy=False),
            full_direct=direct.astype(np.float32, copy=False),
            preview_linear=p_linear,
            preview_u8=p_u8,
            preview_depth=p_depth,
            preview_direct=p_direct,
            draft_linear=_resize_to(p_linear, draft_hw),
            draft_depth=_resize_to(p_depth, draft_hw),
            draft_direct=_resize_to(p_direct, draft_hw),
            color_matrix=color_matrix,
            bs_params=bs_params,
            atten_params=atten_params,
            timings_sec=timings,
            full_u8=preview_u8,
            draft_u8=_resize_to(p_u8, draft_hw),
        )
        timings["downscale"] = time.perf_counter() - t0
        return entry

    def get_entry(self, photo_id: str) -> CachedPhoto:
        """Cached entry, fitting on first use."""
        entry, _ = self.load(photo_id, refit=False)
        return entry

    # -- rendering ----------------------------------------------------------

    def build_kwargs(self, params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        p = self.sanitize(params)
        rk: dict[str, Any] = {}
        fk: dict[str, Any] = {}
        for name, value in p.items():
            if name in _STRUCTURAL_ARGS:
                continue
            if name in self.recover_args:
                rk[name] = value
            if name in self.finish_args:
                fk[name] = value
        for extra in ("wb_percentile_low", "wb_percentile_high"):
            if extra in self.finish_args and hasattr(self.cfg, extra):
                fk[extra] = getattr(self.cfg, extra)
        return rk, fk

    def water_mask_for(self, entry: CachedPhoto, tier: str, far_desat_start_frac: float) -> Optional[np.ndarray]:
        """Open-water mask for ``tier``; cached on ``(tier, far_desat_start_frac)``.

        Returns ``None`` when the core has no ``compute_open_water_mask`` (pre-merge) or
        ``photo_finish`` cannot consume it.
        """
        if not self.water_mask_enabled:
            return None
        key = (tier, round(float(far_desat_start_frac), 4))
        cache = entry._water_masks
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            return hit
        linear, depth, direct = entry.arrays(tier)
        kw: dict[str, Any] = {}
        if "far_desat_start_frac" in self.water_mask_args:
            kw["far_desat_start_frac"] = key[1]
        if "guide_rgb" in self.water_mask_args:
            kw["guide_rgb"] = entry.original_u8(tier)
        mask = np.asarray(self._water_mask_fn(linear, direct, depth, **kw), dtype=np.float32)
        entry.water_mask_computes += 1
        cache[key] = mask
        while len(cache) > _WATER_MASK_CACHE_MAX:
            cache.popitem(last=False)
        return mask

    def render_array(self, entry: CachedPhoto, params: dict[str, Any] | None, tier: str = "preview") -> np.ndarray:
        linear, depth, direct = entry.arrays(tier)
        clean = self.sanitize(params or {})
        rk, fk = self.build_kwargs(clean)
        if "original_linear" in self.recover_args:
            rk["original_linear"] = linear
        recovered = self._recover_fn(direct, depth, entry.atten_params, **rk)
        if "color_matrix" in self.finish_args:
            fk["color_matrix"] = entry.color_matrix
        if "depth" in self.finish_args:
            fk["depth"] = depth
        if "original_preview_u8" in self.finish_args:
            fk["original_preview_u8"] = entry.original_u8(tier)
        if self.water_mask_enabled:
            frac = clean.get("far_desat_start_frac", self.defaults.get("far_desat_start_frac", 0.65))
            fk["water_mask"] = self.water_mask_for(entry, tier, frac)
        return self._finish_fn(recovered, **fk)

    def render_jpeg(
        self, photo_id: str, params: dict[str, Any] | None, quality: int = 90, tier: str = "preview"
    ) -> tuple[bytes, float, CachedPhoto, tuple[int, int]]:
        """Render a cached tier to JPEG. Returns (bytes, ms, entry, (h, w))."""
        if tier not in RENDER_TIERS:
            tier = "preview"
        entry = self.get_entry(photo_id)
        t0 = time.perf_counter()
        out = self.render_array(entry, params, tier=tier)
        data = encode_jpeg(out, quality=quality)
        return data, (time.perf_counter() - t0) * 1000.0, entry, (int(out.shape[0]), int(out.shape[1]))

    def original_jpeg(self, photo_id: str) -> bytes:
        entry = self.get_entry(photo_id)
        if "original" not in entry._jpeg_cache:
            entry._jpeg_cache["original"] = encode_jpeg(entry.preview_u8, quality=90)
        return entry._jpeg_cache["original"]

    def depth_jpeg(self, photo_id: str) -> bytes:
        entry = self.get_entry(photo_id)
        if "depth" not in entry._jpeg_cache:
            entry._jpeg_cache["depth"] = encode_jpeg(render_depth_colormap(entry.preview_depth), quality=90)
        return entry._jpeg_cache["depth"]

    def save_full_res(self, photo_id: str, params: dict[str, Any] | None) -> dict[str, Any]:
        entry = self.get_entry(photo_id)
        t0 = time.perf_counter()
        clean = self.sanitize(params)
        out = self.render_array(entry, clean, tier="full")
        out_path = self.output_dir / f"{entry.info.path.stem}_preview_tuned.jpg"
        save_image(out_path, out, quality=95)
        sidecar = out_path.with_suffix(".json")
        sidecar.write_text(
            json.dumps(
                {"source": str(entry.info.path), "params": clean, "saved_at": _now_iso()},
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "path": str(out_path),
            "params_path": str(sidecar),
            "width": int(out.shape[1]),
            "height": int(out.shape[0]),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    # -- telemetry ----------------------------------------------------------

    def telemetry(self, entry: CachedPhoto, cache_hit: bool) -> dict[str, Any]:
        bs = [
            {
                "channel": CHANNEL_NAMES[i],
                "B_inf": cp.B_inf,
                "beta_B": cp.beta_B,
                "J_prime": cp.J_prime,
                "beta_D_prime": cp.beta_D_prime,
                "rmse": cp.rmse,
            }
            for i, cp in enumerate(entry.bs_params.channels)
        ]
        at = [
            {"channel": CHANNEL_NAMES[i], "a": ap.a, "b": ap.b, "c": ap.c, "d": ap.d, "rmse": ap.rmse}
            for i, ap in enumerate(entry.atten_params.channels)
        ]
        fh, fw = entry.full_shape
        ph, pw = entry.preview_shape
        return {
            "photo": entry.info.to_json(cached=True),
            "cache_hit": cache_hit,
            "fit_count": entry.fit_count,
            "width": fw,
            "height": fh,
            "preview_width": pw,
            "preview_height": ph,
            "draft_width": entry.draft_shape[1],
            "draft_height": entry.draft_shape[0],
            "has_color_matrix": entry.color_matrix is not None,
            "depth_range": [float(entry.full_depth.min()), float(entry.full_depth.max())],
            "backscatter": bs,
            "attenuation": at,
            "atten_rmse_mean": float(np.mean([a["rmse"] for a in at])),
            "timings_sec": {k: round(v, 4) for k, v in entry.timings_sec.items()},
        }

    # -- presets ------------------------------------------------------------

    def list_presets(self) -> list[str]:
        if not self.preset_dir.is_dir():
            return []
        return sorted(p.stem for p in self.preset_dir.glob("*.json"))

    def save_preset(self, name: str, params: dict[str, Any] | None) -> dict[str, Any]:
        safe = sanitize_preset_name(name)
        clean = self.sanitize(params)
        doc = {"app": "aqua-preview", "version": 1, "name": safe, "saved_at": _now_iso(), "params": clean}
        self.preset_dir.mkdir(parents=True, exist_ok=True)
        path = self.preset_dir / f"{safe}.json"
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        return {"name": safe, "path": str(path), "params": clean}

    def load_preset(self, name: str) -> dict[str, Any]:
        safe = sanitize_preset_name(name)
        path = self.preset_dir / f"{safe}.json"
        if not path.is_file():
            raise KeyError(safe)
        doc = json.loads(path.read_text(encoding="utf-8"))
        raw = doc.get("params", doc) if isinstance(doc, dict) else {}
        return {"name": safe, "path": str(path), "params": self.sanitize(raw)}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


def create_app(
    media_dirs: Sequence[Path] | None = None,
    *,
    preview_max_dim: int = 1280,
    device: str | None = None,
    depth_estimator: DepthEstimator | None = None,
    config: SeaThruConfig | None = None,
    output_dir: Path | None = None,
    max_cached: int = 2,
):
    """Build the FastAPI preview app. Inject ``depth_estimator`` for tests/mock runs."""
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import FileResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles

    cfg = config or SeaThruConfig()
    if device is not None:
        cfg.device = device  # type: ignore[assignment]

    engine = PreviewEngine(
        media_dirs,
        config=cfg,
        depth_estimator=depth_estimator,
        preview_max_dim=preview_max_dim,
        output_dir=output_dir,
        max_cached=max_cached,
    )

    app = FastAPI(title="Aqua Sea-Thru Preview", version="0.1.0")
    app.state.engine = engine
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _photo_or_404(photo_id: str) -> PhotoInfo:
        try:
            return engine.get_info(photo_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Unknown photo id: {photo_id}")

    def _img(data: bytes, extra: dict[str, str] | None = None) -> Response:
        headers = {"Cache-Control": "no-store"}
        headers.update(extra or {})
        return Response(content=data, media_type="image/jpeg", headers=headers)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/api/photos")
    def photos() -> dict[str, Any]:
        return {"photos": engine.list_photos(), "media_dirs": [str(d) for d in engine.media_dirs]}

    @app.get("/api/capabilities")
    def capabilities() -> dict[str, Any]:
        return engine.capabilities()

    @app.post("/api/load")
    def load(body: dict = Body(...)) -> dict[str, Any]:
        photo_id = str(body.get("photo_id", ""))
        _photo_or_404(photo_id)
        try:
            entry, hit = engine.load(photo_id, refit=bool(body.get("refit", False)))
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return engine.telemetry(entry, cache_hit=hit)

    @app.post("/api/render")
    def render(body: dict = Body(...)) -> Response:
        photo_id = str(body.get("photo_id", ""))
        _photo_or_404(photo_id)
        params = body.get("params") or {}
        if not isinstance(params, dict):
            raise HTTPException(status_code=422, detail="params must be an object")
        tier = str(body.get("tier", "preview"))
        if tier not in RENDER_TIERS:
            raise HTTPException(status_code=422, detail=f"tier must be one of {RENDER_TIERS}")
        quality = int(np.clip(int(body.get("quality", 85 if tier == "draft" else 90)), 50, 98))
        data, ms, _entry, (h, w) = engine.render_jpeg(photo_id, params, quality=quality, tier=tier)
        return _img(data, {"X-Render-Ms": f"{ms:.1f}", "X-Image-Size": f"{w}x{h}", "X-Render-Tier": tier})

    @app.get("/api/photos/{photo_id}/original.jpg")
    def original(photo_id: str) -> Response:
        _photo_or_404(photo_id)
        return _img(engine.original_jpeg(photo_id))

    @app.get("/api/photos/{photo_id}/depth.jpg")
    def depth(photo_id: str) -> Response:
        _photo_or_404(photo_id)
        return _img(engine.depth_jpeg(photo_id))

    @app.post("/api/save_full")
    def save_full(body: dict = Body(...)) -> dict[str, Any]:
        photo_id = str(body.get("photo_id", ""))
        _photo_or_404(photo_id)
        return engine.save_full_res(photo_id, body.get("params") or {})

    @app.get("/api/presets")
    def presets() -> dict[str, Any]:
        return {"presets": engine.list_presets(), "dir": str(engine.preset_dir)}

    @app.post("/api/presets")
    def save_preset(body: dict = Body(...)) -> dict[str, Any]:
        try:
            return engine.save_preset(str(body.get("name", "")), body.get("params") or {})
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    @app.get("/api/presets/{name}")
    def get_preset(name: str) -> dict[str, Any]:
        try:
            return engine.load_preset(name)
        except (KeyError, ValueError):
            raise HTTPException(status_code=404, detail=f"Preset not found: {name}")

    @app.post("/api/params/sanitize")
    def sanitize(body: dict = Body(...)) -> dict[str, Any]:
        raw = body.get("params", body) if isinstance(body, dict) else {}
        return {"params": engine.sanitize(raw if isinstance(raw, dict) else {})}

    @app.exception_handler(KeyError)
    def _key_error(_request, exc: KeyError):  # pragma: no cover - defensive
        return JSONResponse(status_code=404, content={"detail": f"Not found: {exc}"})

    return app
