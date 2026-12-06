"""Tests for the local web preview UI (FastAPI TestClient + mock depth, CPU only)."""

from __future__ import annotations

import inspect
import io
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from fastapi.testclient import TestClient

from seathru_studio.config import SeaThruConfig
from seathru_studio.core_seathru import postprocess as postprocess_mod
from seathru_studio.depth_engine.base_depth import DepthEstimator
from seathru_studio.ui import preview_app
from seathru_studio.ui.preview_app import create_app, discover_photos, sanitize_params


class CountingDepth(DepthEstimator):
    is_disparity = True

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, rgb_uint8: np.ndarray) -> np.ndarray:
        self.calls += 1
        h, w = rgb_uint8.shape[:2]
        return (np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32))


def make_underwater_png(path: Path, h: int = 120, w: int = 160, seed: int = 0) -> Path:
    """Synthetic underwater formation: far rows (top) are hazy blue-green, dark stripes everywhere."""
    rng = np.random.default_rng(seed)
    z = np.linspace(9.0, 1.5, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    scene = 0.25 + 0.5 * rng.random((h, w, 3), dtype=np.float32)
    scene[:, ::9, :] = 0.003
    beta_d = np.array([0.45, 0.12, 0.09], np.float32)
    b_inf = np.array([0.04, 0.16, 0.22], np.float32)
    beta_b = np.array([0.35, 0.28, 0.25], np.float32)
    img = scene * np.exp(-beta_d * z[..., None]) + b_inf * (1.0 - np.exp(-beta_b * z[..., None]))
    srgb = np.where(img <= 0.0031308, 12.92 * img, 1.055 * np.power(np.maximum(img, 1e-8), 1 / 2.4) - 0.055)
    Image.fromarray(np.clip(srgb * 255 + 0.5, 0, 255).astype(np.uint8)).save(path)
    return path


def fast_config() -> SeaThruConfig:
    return SeaThruConfig(
        device="cpu",
        illuminant_iters=40,
        backscatter_restarts=3,
        attenuation_restarts=2,
        attenuation_max_samples=4000,
    )


def decode_jpeg(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        assert im.format == "JPEG"
        return np.asarray(im.convert("RGB"))


class PreviewAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="aqua_ui_"))
        self.media = self.tmp / "media"
        (self.media / "Test").mkdir(parents=True)
        (self.media / "outputs").mkdir()
        make_underwater_png(self.media / "dive_a.png")
        make_underwater_png(self.media / "Test" / "dive_b.PNG", seed=1)
        make_underwater_png(self.media / "outputs" / "should_skip.png")
        (self.media / "notes.txt").write_text("not a photo")
        self.out = self.tmp / "out"
        self.depth = CountingDepth()
        self.app = create_app(
            [self.media, self.media / "Test", self.media / "outputs"],
            preview_max_dim=96,
            depth_estimator=self.depth,
            config=fast_config(),
            output_dir=self.out,
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.client.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _photo_id(self, name: str = "dive_a.png") -> str:
        photos = self.client.get("/api/photos").json()["photos"]
        return next(p["id"] for p in photos if p["name"] == name)

    # -- static / discovery ---------------------------------------------------

    def test_index_serves_curtain_and_controls(self) -> None:
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/html", r.headers["content-type"])
        for marker in ('id="viewport"', 'id="divider"', 'id="beforeImg"', 'id="afterImg"',
                       'id="photoSelect"', 'id="saveFullBtn"', 'id="depthToggle"', 'id="sliderGroups"',
                       'id="resetBtn"', "Original", "Sea-Thru"):
            self.assertIn(marker, r.text)
        js = self.client.get("/static/app.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("AbortController", js.text)
        self.assertEqual(self.client.get("/static/app.css").status_code, 200)

    def test_photos_lists_discovered_and_skips_outputs(self) -> None:
        data = self.client.get("/api/photos").json()
        names = sorted(p["name"] for p in data["photos"])
        self.assertEqual(names, ["dive_a.png", "dive_b.PNG"])
        self.assertTrue(all(not p["cached"] for p in data["photos"]))

    def test_discover_photos_case_insensitive_extensions(self) -> None:
        for n in ("A.ORF", "b.jpeg", "C.JPG"):
            (self.media / n).write_bytes(b"x")
        names = {p.name for p in discover_photos([self.media])}
        self.assertEqual(names, {"A.ORF", "b.jpeg", "C.JPG", "dive_a.png"})
        raw = next(p for p in discover_photos([self.media]) if p.name == "A.ORF")
        self.assertTrue(raw.is_raw)

    # -- capabilities ---------------------------------------------------------

    def test_capabilities_reports_supported_params(self) -> None:
        caps = self.client.get("/api/capabilities").json()
        names = {p["name"] for p in caps["params"]}
        core = {"max_gain", "z_clip", "strength", "near_preserve_z", "camera_matrix_weight",
                "chroma_denoise_strength", "wb_mode", "black_point_pct", "highlight_rolloff", "gamma"}
        forward = {"bluewater_protect", "far_desat_strength", "far_desat_start_frac", "contrast_strength"}
        self.assertTrue(core | forward <= names)
        self.assertTrue(core <= set(caps["supported"]))
        for name in forward:  # supported iff the core signature actually accepts it
            spec = next(p for p in caps["params"] if p["name"] == name)
            self.assertTrue(spec["forward"])
            accepted = name in caps["recover_scene_args"] or name in caps["photo_finish_args"]
            self.assertEqual(spec["supported"], accepted)
        self.assertEqual(caps["defaults"]["max_gain"], 8.0)
        self.assertIsNone(caps["defaults"]["z_clip"])
        self.assertEqual(caps["wb_modes"], ["gray_world", "percentile", "none"])

    def test_forward_params_light_up_when_core_accepts_them(self) -> None:
        seen: dict = {}
        original = postprocess_mod.photo_finish

        def photo_finish_v2(recovered_linear, depth=None, contrast_strength=0.2, bluewater_protect=0.35, **kw):
            seen.update(depth=depth, contrast_strength=contrast_strength, bluewater_protect=bluewater_protect)
            return original(recovered_linear, **kw)

        engine = self.app.state.engine
        with mock.patch.object(postprocess_mod, "photo_finish", photo_finish_v2):
            engine.refresh_capabilities()
            caps = self.client.get("/api/capabilities").json()
            self.assertIn("contrast_strength", caps["supported"])
            self.assertIn("bluewater_protect", caps["supported"])
            self.assertTrue(caps["photo_finish_accepts_depth"])
            pid = self._photo_id()
            r = self.client.post("/api/render", json={"photo_id": pid, "params": {"contrast_strength": 0.6}})
            self.assertEqual(r.status_code, 200)
            self.assertAlmostEqual(seen["contrast_strength"], 0.6)
            self.assertAlmostEqual(seen["bluewater_protect"], 0.35)
            self.assertIsInstance(seen["depth"], np.ndarray)
        engine.refresh_capabilities()
        self.assertEqual("depth" in engine.finish_args, "depth" in inspect.signature(original).parameters)

    def test_sanitize_params_clamps_and_ignores_unknown(self) -> None:
        p = sanitize_params({"max_gain": 99, "strength": -1, "wb_mode": "bogus", "z_clip": 5, "evil": 1})
        self.assertEqual(p["max_gain"], 20.0)
        self.assertEqual(p["strength"], 0.0)
        self.assertEqual(p["wb_mode"], "gray_world")
        self.assertEqual(p["z_clip"], 5.0)
        self.assertNotIn("evil", p)
        self.assertIsNone(sanitize_params({"z_clip": None})["z_clip"])

    # -- load / render --------------------------------------------------------

    def test_load_caches_fitting_once_and_returns_telemetry(self) -> None:
        pid = self._photo_id()
        r1 = self.client.post("/api/load", json={"photo_id": pid})
        self.assertEqual(r1.status_code, 200)
        t = r1.json()
        self.assertFalse(t["cache_hit"])
        self.assertEqual(self.depth.calls, 1)
        self.assertEqual(len(t["backscatter"]), 3)
        self.assertEqual([b["channel"] for b in t["backscatter"]], ["R", "G", "B"])
        for key in ("B_inf", "beta_B", "rmse"):
            self.assertIn(key, t["backscatter"][0])
        self.assertIn("atten_rmse_mean", t)
        self.assertEqual((t["width"], t["height"]), (160, 120))
        self.assertEqual(max(t["preview_width"], t["preview_height"]), 96)
        self.assertIn("depth", t["timings_sec"])

        t2 = self.client.post("/api/load", json={"photo_id": pid}).json()
        self.assertTrue(t2["cache_hit"])
        self.assertEqual(self.depth.calls, 1)

        t3 = self.client.post("/api/load", json={"photo_id": pid, "refit": True}).json()
        self.assertFalse(t3["cache_hit"])
        self.assertEqual(t3["fit_count"], 2)
        self.assertEqual(self.depth.calls, 2)

        photos = self.client.get("/api/photos").json()["photos"]
        self.assertTrue(next(p for p in photos if p["id"] == pid)["cached"])

    def test_unknown_photo_is_404(self) -> None:
        self.assertEqual(self.client.post("/api/load", json={"photo_id": "nope"}).status_code, 404)
        self.assertEqual(self.client.post("/api/render", json={"photo_id": "nope"}).status_code, 404)

    def test_render_returns_jpeg_fast_and_reacts_to_params(self) -> None:
        pid = self._photo_id()
        self.client.post("/api/load", json={"photo_id": pid})
        calls_after_load = self.depth.calls

        def render(params: dict) -> np.ndarray:
            t0 = time.perf_counter()
            r = self.client.post("/api/render", json={"photo_id": pid, "params": params})
            elapsed = time.perf_counter() - t0
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers["content-type"], "image/jpeg")
            self.assertLess(elapsed, 0.5)
            self.assertIn("x-render-ms", r.headers)
            self.assertTrue(r.content.startswith(b"\xff\xd8"))
            return decode_jpeg(r.content).astype(np.int16)

        base = render({})
        self.assertEqual(max(base.shape[:2]), 96)
        for variant in ({"strength": 0.2}, {"max_gain": 1.0}, {"wb_mode": "none"}):
            diff = np.abs(render(variant) - base).mean()
            self.assertGreater(diff, 0.5, f"output unchanged for {variant}")
        self.assertEqual(self.depth.calls, calls_after_load, "re-render must not re-run depth")

        self.assertEqual(self.client.get(f"/api/photos/{pid}/original.jpg").status_code, 200)
        depth_img = decode_jpeg(self.client.get(f"/api/photos/{pid}/depth.jpg").content)
        self.assertEqual(depth_img.shape, tuple(base.shape))
        self.assertEqual(self.depth.calls, calls_after_load)

    def test_draft_tier_renders_half_size(self) -> None:
        pid = self._photo_id()
        r = self.client.post("/api/render", json={"photo_id": pid, "tier": "draft"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["x-render-tier"], "draft")
        draft = decode_jpeg(r.content)
        prev = decode_jpeg(self.client.post("/api/render", json={"photo_id": pid}).content)
        self.assertLessEqual(max(draft.shape[:2]), max(prev.shape[:2]))
        self.assertEqual(self.client.post("/api/render", json={"photo_id": pid, "tier": "full"}).status_code, 422)
        self.assertEqual(self.depth.calls, 1)

    def test_render_without_explicit_load_fits_once(self) -> None:
        pid = self._photo_id("dive_b.PNG")
        for _ in range(3):
            self.assertEqual(self.client.post("/api/render", json={"photo_id": pid}).status_code, 200)
        self.assertEqual(self.depth.calls, 1)

    # -- presets / full-res ---------------------------------------------------

    def test_preset_save_load_roundtrip(self) -> None:
        params = {"max_gain": 5.5, "z_clip": 7.25, "wb_mode": "percentile", "gamma": 2.4, "junk": 3}
        r = self.client.post("/api/presets", json={"name": "Reef Day/1", "params": params})
        self.assertEqual(r.status_code, 200)
        saved = r.json()
        self.assertEqual(saved["name"], "Reef_Day_1")
        path = Path(saved["path"])
        self.assertEqual(path.parent, self.out / "presets")
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["params"]["max_gain"], 5.5)

        self.assertIn("Reef_Day_1", self.client.get("/api/presets").json()["presets"])
        loaded = self.client.get("/api/presets/Reef_Day_1").json()
        self.assertEqual(loaded["params"], saved["params"])
        self.assertEqual(loaded["params"]["z_clip"], 7.25)
        self.assertEqual(loaded["params"]["wb_mode"], "percentile")
        self.assertNotIn("junk", loaded["params"])
        self.assertEqual(self.client.get("/api/presets/missing").status_code, 404)
        self.assertEqual(self.client.post("/api/presets", json={"name": "///", "params": {}}).status_code, 422)

        san = self.client.post("/api/params/sanitize", json={"params": {"strength": 4}}).json()
        self.assertEqual(san["params"]["strength"], 1.0)

    def test_save_full_res_writes_output(self) -> None:
        pid = self._photo_id()
        r = self.client.post("/api/save_full", json={"photo_id": pid, "params": {"strength": 0.8}})
        self.assertEqual(r.status_code, 200)
        info = r.json()
        out = Path(info["path"])
        self.assertEqual(out, self.out / "dive_a_preview_tuned.jpg")
        self.assertTrue(out.is_file())
        with Image.open(out) as im:
            self.assertEqual(im.format, "JPEG")
            self.assertEqual(im.size, (160, 120))
        self.assertEqual(json.loads(Path(info["params_path"]).read_text())["params"]["strength"], 0.8)
        self.assertEqual(self.depth.calls, 1)


class PreviewPerformanceTests(unittest.TestCase):
    """Cached re-render latency at the default 1280px preview size (draft + preview tiers)."""

    def test_cached_render_latency_at_1280(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="aqua_ui_perf_"))
        try:
            make_underwater_png(tmp / "big.png", h=960, w=1280)
            depth = CountingDepth()
            app = create_app([tmp], preview_max_dim=1280, depth_estimator=depth,
                             config=fast_config(), output_dir=tmp / "out")
            with TestClient(app) as client:
                pid = client.get("/api/photos").json()["photos"][0]["id"]
                client.post("/api/load", json={"photo_id": pid})
                client.post("/api/render", json={"photo_id": pid})  # warm-up
                ms: dict[str, list[float]] = {"draft": [], "preview": []}
                for tier in ms:
                    for g in (1.0, 4.0, 12.0):
                        r = client.post("/api/render", json={"photo_id": pid, "tier": tier, "params": {"max_gain": g}})
                        self.assertEqual(r.status_code, 200)
                        self.assertEqual(r.headers["x-image-size"], "1280x960" if tier == "preview" else "640x480")
                        ms[tier].append(float(r.headers["x-render-ms"]))
                self.assertEqual(depth.calls, 1)
                # Drag interactions hit the draft tier (well under 0.3 s); the settled full-preview
                # render is dominated by core photo_finish (~200 ms at 1.2 MP on CPU).
                self.assertLess(float(np.median(ms["draft"])), 150.0, f"render ms: {ms}")
                self.assertLess(float(np.median(ms["preview"])), 500.0, f"render ms: {ms}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class MockDepthTests(unittest.TestCase):
    def test_mock_depth_estimator_shape_and_counter(self) -> None:
        est = preview_app.MockDepthEstimator()
        out = est.predict(np.zeros((10, 14, 3), np.uint8))
        self.assertEqual(out.shape, (10, 14))
        self.assertEqual(est.calls, 1)


if __name__ == "__main__":
    unittest.main()
