"""Unified single-frame Sea-Thru pipeline with optional diagnostic artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import SeaThruConfig
from ..depth_engine import DepthAnythingV2Estimator, DepthEstimator, calibrate_range_map, render_depth_colormap
from ..io_layer import (
    get_camera_to_srgb_matrix,
    linear_to_srgb,
    load_linear_image,
    load_preview_srgb,
    save_image,
)
from .attenuation import AttenParams, compute_open_water_mask, evaluate_attenuation, fit_attenuation, recover_scene
from .backscatter import (
    CHANNEL_NAMES,
    BackscatterParams,
    _backscatter_fit_model,
    fit_backscatter,
    remove_backscatter,
    sample_dark_pixels,
)
from .illuminant import estimate_illuminant
from .postprocess import photo_finish, ToneStats


@dataclass
class SeaThruResult:
    """Outputs and diagnostics from a single Sea-Thru run."""

    output_rgb: np.ndarray  # uint8 [H, W, 3]
    depth: np.ndarray  # float32 [H, W]
    backscatter_map: np.ndarray  # float32 [H, W, 3]
    direct_signal: np.ndarray  # float32 [H, W, 3]
    illuminant: np.ndarray  # float32 [H, W, 3]
    recovered_linear: np.ndarray  # float32 [H, W, 3]
    backscatter_params: BackscatterParams
    atten_params: AttenParams
    dark_pts: dict[int, tuple[np.ndarray, np.ndarray]]
    timings_sec: dict[str, float]
    diagnostics: dict[str, object] = field(default_factory=dict)


class SeaThruPipeline:
    """Orchestrates Stages 1-5 for single images or individual video frames."""

    def __init__(
        self,
        config: SeaThruConfig | None = None,
        depth_estimator: DepthEstimator | None = None,
    ) -> None:
        self.cfg = config or SeaThruConfig()
        self._depth_estimator = depth_estimator

    @property
    def depth_estimator(self) -> DepthEstimator:
        if self._depth_estimator is None:
            self._depth_estimator = DepthAnythingV2Estimator(
                model_id=self.cfg.depth_model_id,
                device=self.cfg.device,
            )
        return self._depth_estimator

    def estimate_depth(self, preview_rgb_uint8: np.ndarray) -> np.ndarray:
        raw_depth = self.depth_estimator.predict(preview_rgb_uint8)
        return calibrate_range_map(
            raw_depth,
            z_min=self.cfg.z_min,
            z_max=self.cfg.z_max,
            is_disparity=self.depth_estimator.is_disparity,
            p_low=self.cfg.depth_percentile_low,
            p_high=self.cfg.depth_percentile_high,
            smooth_sigma=self.cfg.depth_smooth_sigma,
        )

    def fit_parameters(
        self,
        linear_img: np.ndarray,
        depth: np.ndarray,
    ) -> tuple[BackscatterParams, AttenParams, dict, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        """Run Stages 2-4 fitting on a linear image and calibrated depth map."""
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        dark_pts = sample_dark_pixels(
            linear_img,
            depth,
            n_bins=self.cfg.n_bins,
            pct=self.cfg.dark_pct,
            seed=self.cfg.seed,
        )
        bs_params = fit_backscatter(
            dark_pts, n_restarts=self.cfg.backscatter_restarts, seed=self.cfg.seed
        )
        direct_signal, bs_map = remove_backscatter(
            linear_img, depth, bs_params, min_direct=self.cfg.min_direct_signal
        )
        timings["backscatter"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        illum = estimate_illuminant(
            direct_signal,
            depth,
            p=self.cfg.illuminant_p,
            f=self.cfg.illuminant_f,
            eps=self.cfg.illuminant_eps,
            iters=self.cfg.illuminant_iters,
            scale=self.cfg.illuminant_scale,
            guided_radius=self.cfg.guided_filter_radius,
            guided_eps=self.cfg.guided_filter_eps,
            device=self.cfg.device,
        )
        timings["illuminant"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        atten_params = fit_attenuation(
            illum,
            depth,
            max_samples=self.cfg.attenuation_max_samples,
            n_restarts=self.cfg.attenuation_restarts,
            seed=self.cfg.seed,
        )
        timings["attenuation_fit"] = time.perf_counter() - t0

        return bs_params, atten_params, dark_pts, bs_map, direct_signal, illum, timings

    def apply_with_params(
        self,
        linear_img: np.ndarray,
        depth: np.ndarray,
        bs_params: BackscatterParams,
        atten_params: AttenParams,
        preview_u8: np.ndarray | None = None,
        tone_stats: ToneStats | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Apply pre-fitted (or interpolated) Sea-Thru params without re-fitting."""
        direct_signal, bs_map = remove_backscatter(
            linear_img, depth, bs_params, min_direct=self.cfg.min_direct_signal
        )
        recovered = recover_scene(
            direct_signal,
            depth,
            atten_params,
            max_gain=self.cfg.max_gain,
            z_clip=self.cfg.z_clip,
            auto_z_clip=self.cfg.auto_z_clip,
            bluewater_protect=self.cfg.bluewater_protect,
            far_desat_start_frac=self.cfg.far_desat_start_frac,
            strength=self.cfg.strength,
            near_preserve_z=self.cfg.near_preserve_z,
            original_linear=linear_img,
        )
        water_mask = self._water_mask(linear_img, direct_signal, depth, preview_u8)
        out_u8 = photo_finish(
            recovered,
            wb_mode=self.cfg.wb_mode,
            wb_percentile_low=self.cfg.wb_percentile_low,
            wb_percentile_high=self.cfg.wb_percentile_high,
            black_point_pct=self.cfg.black_point_pct,
            highlight_rolloff=self.cfg.highlight_rolloff,
            chroma_denoise_strength=self.cfg.chroma_denoise_strength,
            gamma=self.cfg.gamma,
            depth=depth,
            far_desat_strength=self.cfg.far_desat_strength,
            far_desat_start_frac=self.cfg.far_desat_start_frac,
            contrast_strength=self.cfg.contrast_strength,
            water_mask=water_mask,
            original_preview_u8=preview_u8,
            bluewater_protect=self.cfg.bluewater_protect,
            tone_stats=tone_stats,
        )
        return out_u8, bs_map, direct_signal, recovered

    def _water_mask(
        self, linear_img: np.ndarray, direct_signal: np.ndarray,
        depth: np.ndarray, preview_u8: np.ndarray | None,
    ) -> np.ndarray | None:
        if self.cfg.bluewater_protect <= 0.0:
            return None
        return compute_open_water_mask(
            linear_img, direct_signal, depth,
            far_desat_start_frac=self.cfg.far_desat_start_frac, guide_rgb=preview_u8,
        )

    def process_image_file(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
        debug_dir: str | Path | None = None,
    ) -> SeaThruResult:
        """Load an image (RAW or JPG/PNG), run full Sea-Thru, and optionally save outputs."""
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        linear_img = load_linear_image(input_path, raw_color_space=self.cfg.raw_color_space)
        preview_u8 = load_preview_srgb(input_path)
        color_matrix = (
            get_camera_to_srgb_matrix(input_path)
            if (self.cfg.camera_matrix_weight > 0.0 and self.cfg.raw_color_space == "raw")
            else None
        )
        timings["load"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        depth = self.estimate_depth(preview_u8)
        timings["depth"] = time.perf_counter() - t0

        bs_params, atten_params, dark_pts, bs_map, direct_signal, illum, fit_timings = (
            self.fit_parameters(linear_img, depth)
        )
        timings.update(fit_timings)

        t0 = time.perf_counter()
        recovered = recover_scene(
            direct_signal,
            depth,
            atten_params,
            max_gain=self.cfg.max_gain,
            z_clip=self.cfg.z_clip,
            auto_z_clip=self.cfg.auto_z_clip,
            bluewater_protect=self.cfg.bluewater_protect,
            far_desat_start_frac=self.cfg.far_desat_start_frac,
            strength=self.cfg.strength,
            near_preserve_z=self.cfg.near_preserve_z,
            original_linear=linear_img,
        )
        water_mask = self._water_mask(linear_img, direct_signal, depth, preview_u8)
        out_u8 = photo_finish(
            recovered,
            wb_mode=self.cfg.wb_mode,
            wb_percentile_low=self.cfg.wb_percentile_low,
            wb_percentile_high=self.cfg.wb_percentile_high,
            black_point_pct=self.cfg.black_point_pct,
            color_matrix=color_matrix,
            camera_matrix_weight=self.cfg.camera_matrix_weight,
            highlight_rolloff=self.cfg.highlight_rolloff,
            chroma_denoise_strength=self.cfg.chroma_denoise_strength,
            gamma=self.cfg.gamma,
            depth=depth,
            far_desat_strength=self.cfg.far_desat_strength,
            far_desat_start_frac=self.cfg.far_desat_start_frac,
            contrast_strength=self.cfg.contrast_strength,
            water_mask=water_mask,
            original_preview_u8=preview_u8,
            bluewater_protect=self.cfg.bluewater_protect,
        )
        timings["recover_and_post"] = time.perf_counter() - t0

        z_cap = self.cfg.z_clip
        if z_cap is None and self.cfg.auto_z_clip:
            z_cap = float(np.percentile(depth, 95.0))
        z_eff = depth if z_cap is None else np.minimum(depth, z_cap)
        raw_gain = np.exp(np.clip(evaluate_attenuation(z_eff, atten_params) * z_eff[:, :, None], 0.0, 15.0))
        result = SeaThruResult(
            output_rgb=out_u8,
            depth=depth,
            backscatter_map=bs_map,
            direct_signal=direct_signal,
            illuminant=illum,
            recovered_linear=recovered,
            backscatter_params=bs_params,
            atten_params=atten_params,
            dark_pts=dark_pts,
            timings_sec=timings,
            diagnostics={
                "gain_cap_fraction": (raw_gain > 0.95 * self.cfg.max_gain).mean(axis=(0, 1)).tolist(),
                "water_mask_mean": float(water_mask.mean()) if water_mask is not None else 0.0,
            },
        )

        if output_path is not None:
            save_image(output_path, out_u8)

        if debug_dir is not None:
            self._save_debug_artifacts(Path(debug_dir), Path(input_path).stem, preview_u8, result)

        return result

    def _save_debug_artifacts(
        self,
        debug_dir: Path,
        stem: str,
        preview_u8: np.ndarray,
        res: SeaThruResult,
    ) -> None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        save_image(debug_dir / f"{stem}_01_depth.png", render_depth_colormap(res.depth))

        def _vis_linear(arr: np.ndarray) -> np.ndarray:
            p99 = max(float(np.percentile(arr, 99.5)), 1e-5)
            return np.clip(linear_to_srgb(arr / p99) * 255.0, 0, 255).astype(np.uint8)

        save_image(debug_dir / f"{stem}_02_backscatter.png", _vis_linear(res.backscatter_map))
        save_image(debug_dir / f"{stem}_03_direct.png", _vis_linear(res.direct_signal))
        save_image(debug_dir / f"{stem}_04_illuminant.png", _vis_linear(res.illuminant))
        save_image(debug_dir / f"{stem}_05_restored.png", res.output_rgb)

        # Side-by-side comparison
        comp = np.concatenate([preview_u8, res.output_rgb], axis=1)
        save_image(debug_dir / f"{stem}_comparison.jpg", comp, quality=92)

        # Diagnostic plot: Backscatter & Attenuation fits
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        z_line = np.linspace(float(res.depth.min()), float(res.depth.max()), 200)
        colors = ["red", "green", "blue"]

        for c, col in enumerate(colors):
            z_pts, i_pts = res.dark_pts[c]
            cp = res.backscatter_params.channels[c]
            axes[0].scatter(z_pts, i_pts, s=4, alpha=0.15, color=col)
            y_pure = cp.B_inf * (1.0 - np.exp(-cp.beta_B * z_line))
            y_full = _backscatter_fit_model(z_line, cp.B_inf, cp.beta_B, cp.J_prime, cp.beta_D_prime)
            axes[0].plot(z_line, y_pure, color=col, lw=2, label=f"{CHANNEL_NAMES[c]} B(z) (B∞={cp.B_inf:.3f}, βB={cp.beta_B:.2f})")
            axes[0].plot(z_line, y_full, color=col, lw=1, ls="--", alpha=0.7)

            ap = res.atten_params.channels[c]
            beta_line = ap.a * np.exp(ap.b * z_line) + ap.c * np.exp(ap.d * z_line)
            axes[1].plot(z_line, beta_line, color=col, lw=2, label=f"{CHANNEL_NAMES[c]} βD(z) (RMSE={ap.rmse:.3f})")

        axes[0].set_title("Backscatter Fit (Dark 1% Pixels)")
        axes[0].set_xlabel("Estimated Range z (m)")
        axes[0].set_ylabel("Linear Intensity")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)

        axes[1].set_title("Distance-Dependent Attenuation βD(z)")
        axes[1].set_xlabel("Estimated Range z (m)")
        axes[1].set_ylabel("Attenuation Coefficient βD (1/m)")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(debug_dir / f"{stem}_curves.png", dpi=150)
        plt.close(fig)
