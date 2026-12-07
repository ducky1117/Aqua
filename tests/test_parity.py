"""CPU-only tests for the parity tooling (ONNX export, golden dump, Python-vs-Rust compare, Gate 4 bench)."""

from __future__ import annotations

import importlib.util
import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


exporter = _load("export_depth_onnx", REPO_ROOT / "scripts" / "export_depth_onnx.py")
golden = _load("generate_golden", REPO_ROOT / "scripts" / "generate_golden.py")
cmp = _load("compare_py_rust", REPO_ROOT / "tests" / "parity" / "compare_py_rust.py")
bench = _load("bench_phase4", REPO_ROOT / "scripts" / "bench_phase4.py")


def _quiet(fn, *a, **kw):
    buf = io.StringIO()
    with redirect_stdout(buf):
        out = fn(*a, **kw)
    return out, buf.getvalue()


def _npy_header_version(path: Path) -> tuple[int, int]:
    with open(path, "rb") as f:
        return np.lib.format.read_magic(f)


# --------------------------------------------------------------------------------------
# Synthetic golden directories for comparator tests
# --------------------------------------------------------------------------------------
H, W = 48, 64


def make_fake_dump(d: Path, seed: int = 0, timings: dict | None = None) -> dict:
    """Write a contract-shaped dump with smooth textured content in [20, 230] codes."""
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.stack([
        125 + 80 * np.sin(xx / 6.0) * np.cos(yy / 9.0),
        125 + 70 * np.cos(xx / 11.0 + yy / 7.0),
        125 + 60 * np.sin((xx + yy) / 8.0),
    ], axis=-1)
    final = np.clip(base + rng.normal(0, 3, base.shape), 20, 230).astype(np.uint8)
    Image.fromarray(final).save(d / "final_srgb.png")
    Image.fromarray(np.clip(base * 0.8, 0, 255).astype(np.uint8)).save(d / "preview_srgb.png")
    arrays = {
        "linear_rgb": (base / 255.0) ** 2.2,
        "depth": 1.5 + 7.5 * yy / (H - 1),
        "backscatter": np.full((H, W, 3), 0.05, np.float32) * (1 + yy[..., None] / H),
        "direct_signal": (base / 255.0) ** 2.2 * 0.8,
        "illuminant": (base / 255.0) * 0.5 + 0.1,
        "recovered_linear": (base / 255.0) ** 2.0,
    }
    for k, v in arrays.items():
        golden.save_npy_v1(d / f"{k}.npy", v)
    meta = {
        "input": "synthetic", "width": W, "height": H,
        "timings_sec": timings or {"load": 0.5, "depth": 2.0, "backscatter": 1.0, "total": 4.0},
        "backscatter_params": [{"channel": c, "B_inf": 0.1 + i * 0.05, "beta_B": 0.6, "J_prime": 0.2,
                                "beta_D_prime": 0.3, "rmse": 0.01} for i, c in enumerate("RGB")],
        "atten_params": [{"channel": c, "a": 0.3, "b": -0.1, "c": 0.2, "d": -0.01, "rmse": 0.02}
                         for c in "RGB"],
    }
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return {"final": final, **arrays, "meta": meta}


class OnnxExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="parity_onnx_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_mock_export_single_file_meta_and_ort_parity(self) -> None:
        import onnx
        import torch

        out = self.tmp / "sub" / "mock_depth.onnx"
        report = self.tmp / "verify.json"
        rc, text = _quiet(exporter.main, ["--mock-model", "--output", str(out), "--device", "cpu",
                                          "--report-json", str(report)])
        self.assertEqual(rc, 0, text)
        self.assertIn("VERIFY: PASSED", text)

        # Single self-contained file: no external-data side files, inline initializers.
        files = sorted(p.name for p in out.parent.iterdir())
        self.assertEqual(files, ["mock_depth.meta.json", "mock_depth.onnx"])
        model = onnx.load(str(out), load_external_data=False)
        self.assertFalse(exporter.uses_external_data(model))
        onnx.checker.check_model(model)

        meta = json.loads((out.parent / "mock_depth.meta.json").read_text(encoding="utf-8"))
        for key in ("input_name", "output_name", "input_height", "input_width", "mean", "std",
                    "is_disparity", "model_id", "opset"):
            self.assertIn(key, meta)
        self.assertEqual(meta["input_name"], "pixel_values")
        self.assertEqual(meta["output_name"], "predicted_depth")
        self.assertEqual((meta["input_height"], meta["input_width"]), (518, 518))
        self.assertTrue(meta["is_disparity"])
        self.assertEqual(meta["opset"], 17)
        np.testing.assert_allclose(meta["mean"], [0.485, 0.456, 0.406])
        np.testing.assert_allclose(meta["std"], [0.229, 0.224, 0.225])

        # I/O contract in the graph itself.
        ins = [i for i in model.graph.input if i.name not in {t.name for t in model.graph.initializer}]
        self.assertEqual([i.name for i in ins], ["pixel_values"])
        self.assertEqual([d.dim_value for d in ins[0].type.tensor_type.shape.dim], [1, 3, 518, 518])
        self.assertEqual([o.name for o in model.graph.output], ["predicted_depth"])
        self.assertEqual([d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim], [1, 518, 518])

        # Independent ORT vs PyTorch check on a random input within 1e-5.
        torch_model = exporter.build_wrapper(exporter.build_mock_model())
        x = np.random.default_rng(3).normal(0, 1, (1, 3, 518, 518)).astype(np.float32)
        with torch.no_grad():
            ref = torch_model(torch.from_numpy(x)).numpy()
        got = exporter.make_session(out).run(["predicted_depth"], {"pixel_values": x})[0]
        self.assertEqual(got.shape, (1, 518, 518))
        self.assertEqual(got.dtype, np.float32)
        self.assertLessEqual(float(np.abs(ref - got).max()), 1e-5)

        rep = json.loads(report.read_text(encoding="utf-8"))
        self.assertTrue(rep["passed"])
        self.assertLessEqual(rep["model_level"]["max_abs_err"], 1e-5)
        self.assertGreaterEqual(rep["pipeline_level"]["raw_disparity"]["pearson_r"], 0.999)
        self.assertLess(rep["pipeline_level"]["range_map_m"]["mae"], 1e-3)

    def test_mock_export_fp16_keeps_fp32_io(self) -> None:
        import onnx

        out = self.tmp / "mock_fp16.onnx"
        rc, text = _quiet(exporter.main, ["--mock-model", "--fp16", "--output", str(out)])
        self.assertEqual(rc, 0, text)
        model = onnx.load(str(out))
        onnx.checker.check_model(model)
        self.assertEqual(model.graph.input[0].type.tensor_type.elem_type, onnx.TensorProto.FLOAT)
        self.assertEqual(model.graph.output[0].type.tensor_type.elem_type, onnx.TensorProto.FLOAT)
        meta = json.loads((self.tmp / "mock_fp16.meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["precision"], "fp16")


class GoldenGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="parity_golden_"))
        cls.png = cls.tmp / "synth.png"
        Image.fromarray(exporter.synthetic_image(72, 96)).save(cls.png)
        cls.out = cls.tmp / "golden" / "synth"
        cls.rc, cls.text = _quiet(golden.main, [str(cls.png), "--mock-depth", "--device", "cpu",
                                                "--output-dir", str(cls.out)])

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_writes_contract_files_with_exact_dtypes_and_shapes(self) -> None:
        self.assertEqual(self.rc, 0, self.text)
        expected3 = {"linear_rgb", "backscatter", "direct_signal", "illuminant", "recovered_linear"}
        for name in golden.NPY_STAGES:
            p = self.out / f"{name}.npy"
            self.assertTrue(p.exists(), name)
            self.assertEqual(_npy_header_version(p), (1, 0))
            a = np.load(p, allow_pickle=False)
            self.assertEqual(a.dtype, np.dtype("<f4"), name)
            self.assertTrue(a.flags["C_CONTIGUOUS"])
            self.assertEqual(a.shape, (72, 96, 3) if name in expected3 else (72, 96), name)
            self.assertTrue(np.isfinite(a).all(), name)
        for name in ("preview_srgb.png", "final_srgb.png"):
            with Image.open(self.out / name) as im:
                self.assertEqual(im.format, "PNG")
                self.assertEqual(im.mode, "RGB")
                self.assertEqual(im.size, (96, 72))

        depth = np.load(self.out / "depth.npy")
        self.assertGreaterEqual(float(depth.min()), 1.5 - 1e-6)
        self.assertLessEqual(float(depth.max()), 9.0 + 1e-6)
        raw = np.load(self.out / "depth_raw.npy")
        np.testing.assert_allclose(raw[0, 0], 0.2, atol=1e-6)
        np.testing.assert_allclose(raw[-1, -1], 1.05, atol=1e-6)

        # linear_rgb is exactly what load_linear_image produced for this PNG
        from seathru_studio.io_layer import load_linear_image, load_preview_srgb

        np.testing.assert_array_equal(np.load(self.out / "linear_rgb.npy"), load_linear_image(self.png))
        with Image.open(self.out / "preview_srgb.png") as im:
            np.testing.assert_array_equal(np.asarray(im), load_preview_srgb(self.png))

    def test_meta_json_schema(self) -> None:
        self.assertEqual(self.rc, 0, self.text)
        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        for key in ("input", "width", "height", "config", "timings_sec", "camera_matrix",
                    "backscatter_params", "atten_params", "diagnostics"):
            self.assertIn(key, meta)
        self.assertEqual((meta["width"], meta["height"]), (96, 72))
        self.assertIsNone(meta["camera_matrix"])  # PNG input: no RAW colour matrix
        self.assertEqual(meta["depth_source"], "mock://gradient")
        self.assertEqual(meta["config"]["device"], "cpu")
        self.assertAlmostEqual(meta["config"]["contrast_strength"], 0.20)  # `aqua image` CLI default
        for k in ("load", "depth", "backscatter", "illuminant", "attenuation_fit", "recover_and_post", "total"):
            self.assertIn(k, meta["timings_sec"])
            self.assertGreaterEqual(meta["timings_sec"][k], 0.0)
        self.assertEqual([p["channel"] for p in meta["backscatter_params"]], ["R", "G", "B"])
        self.assertEqual(set(meta["backscatter_params"][0]),
                         {"channel", "B_inf", "beta_B", "J_prime", "beta_D_prime", "rmse"})
        self.assertEqual(set(meta["atten_params"][0]), {"channel", "a", "b", "c", "d", "rmse"})
        self.assertEqual(len(meta["diagnostics"]["gain_cap_fraction"]), 3)
        self.assertIsInstance(meta["diagnostics"]["water_mask_mean"], float)

    def test_golden_self_compare_is_identical(self) -> None:
        self.assertEqual(self.rc, 0, self.text)
        rep = cmp.compare_dirs(self.out, self.out, min_psnr=40, min_ssim=0.99)
        self.assertTrue(rep["passed"])
        self.assertTrue(math.isinf(rep["final_srgb"]["psnr_db"]))
        self.assertEqual(set(rep["stages"]), {"preview_srgb", *golden.NPY_STAGES})
        self.assertEqual(rep["missing"], [])

    def test_max_dim_and_overrides(self) -> None:
        out = self.tmp / "small"
        rc, text = _quiet(golden.main, [str(self.png), "--mock-depth", "--device", "cpu", "--max-dim", "48",
                                        "--bluewater-protect", "0", "--contrast", "0.1", "--max-gain", "4",
                                        "--output-dir", str(out)])
        self.assertEqual(rc, 0, text)
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["width"], meta["height"]), (48, 36))
        self.assertEqual(meta["config"]["bluewater_protect"], 0.0)
        self.assertEqual(meta["config"]["max_gain"], 4.0)
        self.assertEqual(meta["diagnostics"]["water_mask_mean"], 0.0)
        self.assertEqual(np.load(out / "recovered_linear.npy").shape, (36, 48, 3))


class CompareTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="parity_cmp_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_identical_dirs(self) -> None:
        py = self.tmp / "py"
        make_fake_dump(py)
        rs = self.tmp / "rust"
        shutil.copytree(py, rs)
        rep = cmp.compare_dirs(py, rs, min_psnr=40, min_ssim=0.99)
        f = rep["final_srgb"]
        self.assertGreaterEqual(f["psnr_db"], 100.0)
        self.assertEqual(f"{f['ssim']:.4f}", "1.0000")
        self.assertEqual(f["mae"], 0.0)
        self.assertEqual(f["max_abs_err"], 0)
        for s in rep["stages"].values():
            self.assertEqual(s["mae"], 0.0)
            self.assertAlmostEqual(s["pearson_r"], 1.0, places=12)
        self.assertAlmostEqual(rep["speedup_total"], 1.0)
        self.assertTrue(rep["passed"])

    def test_known_perturbation(self) -> None:
        py, rs = self.tmp / "py", self.tmp / "rust"
        ref = make_fake_dump(py, timings={"load": 0.5, "depth": 2.0, "backscatter": 1.0, "total": 4.0})
        make_fake_dump(rs, timings={"load": 0.25, "depth": 0.5, "backscatter": 0.1, "total": 0.8})

        # Final image: +6 codes on the G channel inside a 16x16 block (no clipping: values <= 230).
        final = ref["final"].copy()
        final[8:24, 8:24, 1] += 6
        Image.fromarray(final).save(rs / "final_srgb.png")
        # Stages: depth scaled by 1.01 (r == 1), illuminant + uniform noise (r < 1).
        golden.save_npy_v1(rs / "depth.npy", ref["depth"] * 1.01)
        noise = np.random.default_rng(5).uniform(-0.01, 0.01, ref["illuminant"].shape)
        golden.save_npy_v1(rs / "illuminant.npy", ref["illuminant"] + noise)
        meta = json.loads((rs / "meta.json").read_text(encoding="utf-8"))
        meta["backscatter_params"][0]["B_inf"] += 0.01
        (rs / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

        diff_png, json_out = self.tmp / "art" / "parity_diff.png", self.tmp / "art" / "parity_report.json"
        rc, text = _quiet(cmp.main, ["--py-dir", str(py), "--rust-dir", str(rs), "--diff-out", str(diff_png),
                                     "--json-out", str(json_out), "--min-psnr", "30", "--min-ssim", "0.9"])
        self.assertEqual(rc, 0, text)
        self.assertIn("### Final sRGB parity", text)
        self.assertIn("| PSNR (dB) |", text)

        rep = json.loads(json_out.read_text(encoding="utf-8"))
        f = rep["final_srgb"]
        mse = 36.0 * 256 / (H * W * 3)
        self.assertAlmostEqual(f["psnr_db"], 10 * math.log10(255.0 ** 2 / mse), places=9)
        self.assertAlmostEqual(f["psnr_per_channel_db"]["G"], 10 * math.log10(255.0 ** 2 / (36.0 * 256 / (H * W))), places=9)
        self.assertEqual(f["psnr_per_channel_db"]["R"], "inf")
        self.assertEqual(f["max_abs_err"], 6)
        self.assertAlmostEqual(f["mae"], 6.0 * 256 / (H * W * 3), places=12)
        self.assertEqual(f["ssim_per_channel"]["R"], 1.0)
        self.assertLess(f["ssim_per_channel"]["G"], 1.0)
        self.assertGreater(f["ssim"], 0.9)
        self.assertLess(f["ssim"], 1.0)
        self.assertEqual(f["p99_abs_err"], 6.0)  # 256 of 9216 samples (2.8%) are off by 6

        st = rep["stages"]
        self.assertAlmostEqual(st["depth"]["pearson_r"], 1.0, places=9)
        self.assertAlmostEqual(st["depth"]["max_abs_err"], 0.09, places=5)
        self.assertLess(st["illuminant"]["pearson_r"], 0.9999)
        self.assertGreater(st["illuminant"]["pearson_r"], 0.99)
        self.assertLessEqual(st["illuminant"]["max_abs_err"], 0.0100001)
        self.assertEqual(st["linear_rgb"]["mae"], 0.0)

        self.assertAlmostEqual(rep["timings"]["total"]["speedup"], 5.0)
        self.assertAlmostEqual(rep["timings"]["backscatter"]["speedup"], 10.0)
        self.assertAlmostEqual(rep["speedup_total"], 5.0)
        self.assertAlmostEqual(rep["params"]["backscatter_params"][0]["B_inf"]["delta"], 0.01, places=9)
        self.assertTrue(rep["passed"])

        with Image.open(diff_png) as im:
            self.assertEqual(im.mode, "RGB")
            self.assertGreaterEqual(im.size[0], 3 * W + 2 * 4)
            arr = np.asarray(im)
        # Amplified error panel: block shows 6 * 5 = 30 on G, elsewhere 0.
        y0 = arr.shape[0] - H
        x0 = 2 * (W + 4)
        self.assertEqual(int(arr[y0 + 10, x0 + 10, 1]), 30)
        self.assertEqual(int(arr[y0 + 40, x0 + 50, 1]), 0)

        # Strict thresholds fail with exit code 1.
        rc, _ = _quiet(cmp.main, ["--py-dir", str(py), "--rust-dir", str(rs), "--min-psnr", "60"])
        self.assertEqual(rc, 1)

    def test_ssim_properties(self) -> None:
        rng = np.random.default_rng(0)
        a = rng.integers(0, 256, (40, 50), dtype=np.uint8)
        self.assertAlmostEqual(cmp.ssim_channel(a, a), 1.0, places=12)
        b = np.clip(a.astype(int) + rng.integers(-40, 41, a.shape), 0, 255).astype(np.uint8)
        s = cmp.ssim_channel(a, b)
        self.assertLess(s, 1.0)
        # Closed form for constant images (sigma terms vanish): (2*mx*my + C1) / (mx^2 + my^2 + C1)
        c1 = (0.01 * 255) ** 2
        flat_a, flat_b = np.full((32, 32), 100, np.uint8), np.full((32, 32), 110, np.uint8)
        self.assertAlmostEqual(cmp.ssim_channel(flat_a, flat_b),
                               (2 * 100 * 110 + c1) / (100 ** 2 + 110 ** 2 + c1), places=12)
        self.assertAlmostEqual(s, cmp.ssim_channel(b, a), places=12)  # symmetric
        self.assertLess(cmp.ssim_channel(a, 255 - a), 0.0)  # anti-correlated

    def test_shape_mismatch_fails(self) -> None:
        py, rs = self.tmp / "py", self.tmp / "rust"
        make_fake_dump(py)
        shutil.copytree(py, rs)
        Image.fromarray(np.zeros((H, W + 2, 3), np.uint8)).save(rs / "final_srgb.png")
        rep = cmp.compare_dirs(py, rs, min_psnr=40, min_ssim=0.99)
        self.assertFalse(rep["passed"])
        self.assertTrue(any("final_srgb" in e for e in rep["errors"]))

    def test_batch_mode(self) -> None:
        py_root, rs_root = self.tmp / "golden", self.tmp / "rust"
        for i, name in enumerate(("PB240601", "PB240602")):
            make_fake_dump(py_root / name, seed=i)
            make_fake_dump(rs_root / name, seed=i,
                           timings={"load": 0.1, "depth": 0.5, "backscatter": 0.2, "total": 2.0 / (i + 1)})
        make_fake_dump(py_root / "only_python", seed=9)  # not matched on the Rust side
        (rs_root / "PB240602" / "final_srgb.png").unlink()
        ref = np.asarray(Image.open(py_root / "PB240602" / "final_srgb.png"))
        pert = ref.copy()
        pert[0:4, 0:4, 0] += 3
        Image.fromarray(pert).save(rs_root / "PB240602" / "final_srgb.png")

        diff_dir, json_out = self.tmp / "diffs", self.tmp / "batch.json"
        rc, text = _quiet(cmp.main, ["--batch", "--py-dir", str(py_root), "--rust-dir", str(rs_root),
                                     "--diff-out", str(diff_dir), "--json-out", str(json_out)])
        self.assertEqual(rc, 0, text)
        self.assertIn("# Batch parity summary", text)
        rep = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertEqual(sorted(rep["samples"]), ["PB240601", "PB240602"])
        self.assertEqual(rep["summary"]["n_samples"], 2)
        self.assertEqual(rep["samples"]["PB240601"]["final_srgb"]["psnr_db"], "inf")
        self.assertEqual(rep["samples"]["PB240602"]["final_srgb"]["max_abs_err"], 3)
        self.assertAlmostEqual(rep["samples"]["PB240601"]["speedup_total"], 2.0)
        self.assertAlmostEqual(rep["samples"]["PB240602"]["speedup_total"], 4.0)
        self.assertAlmostEqual(rep["summary"]["geomean_speedup_total"], math.sqrt(8.0))
        self.assertTrue(rep["passed"])
        self.assertTrue((diff_dir / "PB240601_parity_diff.png").exists())
        self.assertTrue((diff_dir / "PB240602_parity_diff.png").exists())


# --------------------------------------------------------------------------------------
# RAW active-area crop alignment (--align-crop)
# --------------------------------------------------------------------------------------
CONTRACT_NPY = ("linear_rgb", "depth", "backscatter", "direct_signal", "illuminant", "recovered_linear")


def make_textured_dump(d: Path, h: int, w: int, seed: int = 0, timings: dict | None = None) -> None:
    """A dump with non-periodic smooth texture in every stage (unique best crop offset)."""
    import cv2

    rng = np.random.default_rng(seed)
    d.mkdir(parents=True, exist_ok=True)

    def tex(c):
        a = rng.uniform(0, 1, (h, w, c) if c > 1 else (h, w)).astype(np.float32)
        return cv2.GaussianBlur(a, (0, 0), 2.0).reshape(a.shape)

    base = tex(3)
    base = (base - base.min()) / (base.max() - base.min())
    Image.fromarray(np.clip(20 + 210 * base, 0, 255).astype(np.uint8)).save(d / "final_srgb.png")
    Image.fromarray(np.clip(10 + 200 * base[..., ::-1], 0, 255).astype(np.uint8)).save(d / "preview_srgb.png")
    for name in CONTRACT_NPY:
        arr = 1.5 + 7.5 * tex(1) if name == "depth" else tex(3)
        golden.save_npy_v1(d / f"{name}.npy", arr)
    meta = {"width": w, "height": h,
            "timings_sec": timings or {k: 1.0 + i for i, k in enumerate(bench.TIMING_KEYS[:-1])} | {"total": 21.0}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def crop_dump(src: Path, dst: Path, dy: int, dx: int, h: int, w: int, timings: dict | None = None) -> None:
    """Copy ``src`` cropped to ``[dy:dy+h, dx:dx+w]`` on every stage (rawpy-style active area)."""
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("final_srgb.png", "preview_srgb.png"):
        Image.fromarray(np.asarray(Image.open(src / name))[dy:dy + h, dx:dx + w]).save(dst / name)
    for name in CONTRACT_NPY:
        golden.save_npy_v1(dst / f"{name}.npy", np.load(src / f"{name}.npy")[dy:dy + h, dx:dx + w])
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    meta.update(width=w, height=h)
    if timings:
        meta["timings_sec"] = timings
    (dst / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


class CropAlignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="parity_align_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _olympus_pair(self, root: Path, name: str = "P5152803", dy: int = 3, dx: int = 14, seed: int = 0):
        # Rust (rawler) keeps the optical border: 126x200; Python (rawpy) crops to 120x180.
        rs, py = root / "rust" / name, root / "py" / name
        make_textured_dump(rs, 126, 200, seed=seed)
        crop_dump(rs, py, dy, dx, 120, 180)
        return py, rs

    def test_detects_exact_asymmetric_offset_and_recovers_identity(self) -> None:
        py, rs = self._olympus_pair(self.tmp)

        # Default (strict) mode still rejects the shape mismatch cleanly.
        strict = cmp.compare_dirs(py, rs, min_psnr=40, min_ssim=0.99)
        self.assertFalse(strict["passed"])
        self.assertNotIn("crop_alignment", strict)
        self.assertIsNone(strict["final_srgb"])
        self.assertTrue(any("final_srgb shape (120, 180, 3) != (126, 200, 3)" in e for e in strict["errors"]))
        rc, _ = _quiet(cmp.main, ["--py-dir", str(py), "--rust-dir", str(rs)])
        self.assertEqual(rc, 1)

        json_out, diff = self.tmp / "rep.json", self.tmp / "diff.png"
        rc, text = _quiet(cmp.main, ["--py-dir", str(py), "--rust-dir", str(rs), "--align-crop",
                                     "--json-out", str(json_out), "--diff-out", str(diff)])
        self.assertEqual(rc, 0, text)
        self.assertIn("Crop alignment: dy=3 dx=14 (python 120x180, rust 126x200 -> 120x180", text)
        rep = json.loads(json_out.read_text(encoding="utf-8"))
        al = rep["crop_alignment"]
        self.assertEqual((al["dy"], al["dx"]), (3, 14))
        self.assertEqual(al["py_shape"], [120, 180])
        self.assertEqual(al["rust_shape"], [126, 200])
        self.assertEqual(al["aligned_shape"], [120, 180])
        self.assertEqual(al["cropped_side"], "rust")
        self.assertEqual(al["reference"], "preview_srgb.png")
        self.assertGreater(al["score_margin"], 0.0)
        self.assertEqual(rep["errors"], [])
        f = rep["final_srgb"]
        self.assertTrue(f["psnr_db"] == "inf" or f["psnr_db"] >= 100.0)
        self.assertEqual(f"{f['ssim']:.4f}", "1.0000")
        self.assertEqual(f["mae"], 0.0)
        self.assertEqual(set(rep["stages"]), {"preview_srgb", *CONTRACT_NPY})
        for name, st in rep["stages"].items():
            self.assertEqual(st["mae"], 0.0, name)
            self.assertAlmostEqual(st["pearson_r"], 1.0, places=9)
            self.assertEqual(st["shape"][:2], [120, 180], name)
        self.assertTrue(rep["passed"])
        with Image.open(diff) as im:
            self.assertGreaterEqual(im.size[0], 3 * 180)

    def test_python_side_larger_and_offset_search_properties(self) -> None:
        # Mirror case: the Python frame is the larger one -> crop is applied to Python.
        big, small = self.tmp / "py", self.tmp / "rust"
        make_textured_dump(big, 70, 90, seed=4)
        crop_dump(big, small, 5, 0, 64, 90)
        rep = cmp.compare_dirs(big, small, align_crop=True)
        self.assertEqual((rep["crop_alignment"]["dy"], rep["crop_alignment"]["dx"]), (5, 0))
        self.assertEqual(rep["crop_alignment"]["cropped_side"], "python")
        self.assertEqual(rep["final_srgb"]["mae"], 0.0)

        # Offset search is gain/offset invariant (NCC) and exact on every offset.
        rng = np.random.default_rng(1)
        import cv2
        img = cv2.GaussianBlur(rng.uniform(0, 1, (80, 100)).astype(np.float32), (0, 0), 1.5)
        for dy, dx in ((0, 0), (7, 0), (0, 19), (12, 9)):
            sub = img[dy:dy + 60, dx:dx + 80] * 0.7 + 0.1
            off = cmp.find_crop_offset(sub, img)
            self.assertEqual((off["dy"], off["dx"], off["larger"]), (dy, dx, "b"))
        self.assertEqual(cmp.find_crop_offset(img, img)["method"], "identity")
        with self.assertRaises(cmp.AlignmentError):  # neither frame contains the other
            cmp.find_crop_offset(np.zeros((60, 90)), np.zeros((64, 80)))

        # Equal shapes: alignment is the identity and metrics match strict mode.
        same = self.tmp / "same"
        shutil.copytree(big, same)
        rep = cmp.compare_dirs(big, same, align_crop=True)
        self.assertEqual(rep["crop_alignment"]["cropped_side"], None)
        self.assertTrue(rep["passed"])

    def test_rejects_size_difference_beyond_margin(self) -> None:
        rs, py = self.tmp / "rust", self.tmp / "py"
        make_textured_dump(rs, 120, 260, seed=2)
        crop_dump(rs, py, 0, 70, 120, 180)  # 80 px wider: beyond the 64 px RAW border margin
        rep = cmp.compare_dirs(py, rs, min_psnr=40, align_crop=True)
        self.assertFalse(rep["passed"])
        self.assertIsNone(rep["crop_alignment"])
        self.assertIsNone(rep["final_srgb"])
        self.assertTrue(any(e.startswith("align-crop:") and "exceeds the 64 px" in e for e in rep["errors"]))
        rc, text = _quiet(cmp.main, ["--py-dir", str(py), "--rust-dir", str(rs), "--align-crop"])
        self.assertEqual(rc, 1)
        self.assertIn("Crop alignment: FAILED", text)
        # A larger margin accepts it.
        rep = cmp.compare_dirs(py, rs, align_crop=True, align_max_margin=96)
        self.assertEqual((rep["crop_alignment"]["dy"], rep["crop_alignment"]["dx"]), (0, 70))
        self.assertTrue(rep["passed"])

    def test_batch_mode_align_crop_per_sample_offsets(self) -> None:
        self._olympus_pair(self.tmp, "PB240615", 3, 14, seed=1)
        self._olympus_pair(self.tmp, "PB240634", 6, 0, seed=2)
        json_out = self.tmp / "batch.json"
        rc, text = _quiet(cmp.main, ["--batch", "--align-crop", "--py-dir", str(self.tmp / "py"),
                                     "--rust-dir", str(self.tmp / "rust"), "--json-out", str(json_out),
                                     "--diff-out", str(self.tmp / "diffs")])
        self.assertEqual(rc, 0, text)
        self.assertIn("| crop dy,dx |", text)
        self.assertIn("| 3,14 |", text)
        rep = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertTrue(rep["align_crop"])
        self.assertEqual(rep["samples"]["PB240615"]["crop_alignment"]["dx"], 14)
        self.assertEqual(rep["samples"]["PB240634"]["crop_alignment"]["dy"], 6)
        self.assertEqual(rep["summary"]["min_psnr_db"], "inf")
        self.assertTrue((self.tmp / "diffs" / "PB240634_parity_diff.png").exists())
        rc, _ = _quiet(cmp.main, ["--batch", "--py-dir", str(self.tmp / "py"), "--rust-dir", str(self.tmp / "rust")])
        self.assertEqual(rc, 1)  # strict batch still fails on the border mismatch


# --------------------------------------------------------------------------------------
# Gate 4 benchmark harness (scripts/bench_phase4.py)
# --------------------------------------------------------------------------------------
PY_TIMINGS = {"load": 1.6, "depth": 0.8, "backscatter": 3.2, "illuminant": 2.0, "attenuation_fit": 3.4,
              "recover_and_post": 5.0, "total": 16.0}


def _rust_timings(scale: float) -> dict:
    return {k: v * scale for k, v in PY_TIMINGS.items()}


def make_qa_summary(frames: int, de: float, magenta: float, hue: float, flag: str = "pass",
                    orig_frames: int | None = None) -> dict:
    def st(v):
        return {"mean": v, "std": v / 10, "p95": v * 2, "max": v * 3}

    track = {"delta_e76": st(de), "luma_jitter": {"mean": de / 4, "p95": de / 2, "max": de},
             "L_pumping_std": de / 5, "blue_hue_circular_std_deg": 3.5, "dark_magenta_fraction": st(magenta),
             "blue_hue_deg": st(hue), "blue_sat_mean": st(0.4), "zero_clip_fraction": st(0.001),
             "highlight_clip_fraction": st(0.002)}
    orig = {**track, "delta_e76": st(1.0), "blue_hue_deg": st(200.0)}
    n_o = frames if orig_frames is None else orig_frames
    return {"original": {"frame_count": n_o}, "restored": {"frame_count": frames},
            "metrics": {"original": orig, "restored": track}, "flicker_ratio": de / 1.0,
            "flags": {"overall": flag}}


class BenchPhase4Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="bench4_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_image_report_multi_provider_with_fake_aqua_rs(self) -> None:
        golden_root = self.tmp / "golden"
        srcs = {}
        for i, name in enumerate(("P5152803", "PB240615")):
            src = self.tmp / "rawler" / name  # what the Rust decoder "sees" (with border)
            make_textured_dump(src, 126, 200, seed=10 + i)
            crop_dump(src, golden_root / name, 3, 14, 120, 180, timings=PY_TIMINGS)
            srcs[name] = src
        scale = {"cpu": 0.5, "directml": 0.25}
        calls = []

        def fake_runner(cmd):
            calls.append(cmd)
            self.assertEqual(cmd[:2], ["fake-aqua-rs", "image"])
            stem, provider = Path(cmd[2]).stem, cmd[cmd.index("--provider") + 1]
            dump = Path(cmd[cmd.index("--dump-stages") + 1])
            shutil.rmtree(dump, ignore_errors=True)
            shutil.copytree(srcs[stem], dump)
            meta = json.loads((dump / "meta.json").read_text(encoding="utf-8"))
            meta["timings_sec"] = _rust_timings(scale[provider])
            (dump / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            return __import__("subprocess").CompletedProcess(cmd, 0, "", "")

        out = self.tmp / "gate4"
        argv = ["image", "--aqua-rs", "fake-aqua-rs", "--mock-depth", "--providers", "cpu", "directml",
                "--inputs", "P5152803.ORF", "Test/PB240615.ORF", "--golden-dir", str(golden_root),
                "--out-dir", str(out), "--threads", "4"]
        rc, text = _quiet(bench.main, argv, runner=fake_runner)
        self.assertEqual(rc, 0, text)
        self.assertEqual(len(calls), 4)
        self.assertIn("--mock-depth", calls[0])
        self.assertEqual(calls[0][calls[0].index("--threads") + 1], "4")
        self.assertIn("| stage | Python GPU s | Rust CPU s | Rust DirectML s | speedup Rust CPU | "
                      "speedup Rust DirectML |", text)
        self.assertIn("| total | 16.000 | 8.000 | 4.000 | 2.00x | 4.00x |", text)
        self.assertIn("| P5152803 | Rust DirectML | 3,14 | inf | 1.0000 | 0.000 | 0 |", text)
        self.assertIn("IMAGE BENCH RESULT: PASS", text)

        rep = json.loads((out / "gate4_image_report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["providers"], ["cpu", "directml"])
        self.assertEqual(rep["samples"], ["P5152803", "PB240615"])
        self.assertAlmostEqual(rep["mean_timing"]["backscatter"]["speedup_directml"], 4.0)
        self.assertAlmostEqual(rep["timing"]["PB240615"]["load"]["cpu"], 0.8)
        q = rep["quality"]["PB240615"]["cpu"]
        self.assertEqual((q["crop_alignment"]["dy"], q["crop_alignment"]["dx"]), (3, 14))
        self.assertEqual(q["ssim"], 1.0)
        self.assertTrue(rep["passed"])
        self.assertTrue((out / "gate4_image_report.md").exists())
        self.assertTrue((out / "parity_directml.json").exists())
        self.assertTrue((out / "diffs_cpu" / "P5152803_parity_diff.png").exists())

        # Report-only rerun reuses the dumps; dry-run prints the injectable command prefix.
        rc, text = _quiet(bench.main, argv + ["--skip-run"], runner=fake_runner)
        self.assertEqual((rc, len(calls)), (0, 4))
        rc, text = _quiet(bench.main, ["image", "--dry-run", "--aqua-rs", "python", "fake_rs.py", "--providers", "cpu",
                                       "--inputs", "X.ORF", "--golden-dir", str(self.tmp / "none"),
                                       "--out-dir", str(self.tmp / "dry")], runner=fake_runner)
        self.assertEqual((rc, len(calls)), (0, 4))
        self.assertIn("DRY-RUN: python fake_rs.py image X.ORF -o", text)
        self.assertIn("--model", text)

    def test_image_report_builder_marks_missing_and_failures(self) -> None:
        parity = {"cpu": {"samples": {"A": {"final_srgb": {"psnr_db": 31.0, "ssim": 0.95, "mae": 2.0,
                                                            "max_abs_err": 40},
                                            "crop_alignment": None, "errors": ["align-crop: boom"],
                                            "passed": False,
                                            "timings": {"total": {"py_sec": 10.0, "rust_sec": 2.0}}}}},
                  "directml": {"samples": {}}}
        rep = bench.build_image_report(parity)
        self.assertFalse(rep["passed"])
        ok = {"cpu": {"samples": {"A": {**parity["cpu"]["samples"]["A"], "errors": [], "passed": True}}}}
        self.assertTrue(bench.build_image_report(ok)["passed"])
        crashed = bench.build_image_report(ok, {"cpu": {"A": {"returncode": 3, "error_tail": ["DML init failed"],
                                                              "wall_sec": 0.1}}})
        self.assertFalse(crashed["passed"])
        self.assertIn("aqua-rs exited 3: DML init failed", crashed["quality"]["A"]["cpu"]["errors"][0])
        self.assertIsNone(rep["quality"]["A"]["directml"])
        self.assertAlmostEqual(rep["timing"]["A"]["total"]["speedup_cpu"], 5.0)
        md = bench.format_image_markdown(rep)
        self.assertIn("| A | Rust DirectML | - | - | - | - | - | - | - | MISSING |", md)
        self.assertIn("| A | Rust CPU | - | 31.00 | 0.9500 | 2.000 | 40 |", md)
        self.assertIn("ERROR [cpu] align-crop: boom", md)
        self.assertIn("IMAGE BENCH RESULT: FAIL", md)

    def test_video_report_python_vs_rust_with_fake_runner(self) -> None:
        py_root = self.tmp / "gate2_results_v2"
        for stem, de in (("shark_0826_10s", 1.6), ("shark_0828_10s", 1.4)):
            (py_root / stem).mkdir(parents=True)
            (py_root / stem / "video_qa_summary.json").write_text(
                json.dumps(make_qa_summary(320, de, 0.004, 205.0, "warn")), encoding="utf-8")
        clips = [str(self.tmp / "clips" / "shark_0826_10s.mp4"), str(self.tmp / "clips" / "shark_0828_10s.mp4")]
        calls = []

        def fake_runner(cmd):
            calls.append(cmd)
            if cmd[1] == "video":
                Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x00")
                return __import__("subprocess").CompletedProcess(cmd, 0, '{"frames": 320, "fps": 99.0}\n', "")
            self.assertTrue(cmd[1].endswith("video_qa.py"))
            self.assertEqual(cmd[2], "report")
            out = Path(cmd[cmd.index("--output-dir") + 1])
            frames = 320 if "0826" in out.name else 318  # second clip drops two frames
            (out / "video_qa_summary.json").write_text(
                json.dumps(make_qa_summary(frames, 1.2, 0.002, 210.0, "pass", orig_frames=320)), encoding="utf-8")
            return __import__("subprocess").CompletedProcess(cmd, 0, "", "")

        out = self.tmp / "gate4"
        rc, text = _quiet(bench.main, ["video", "--aqua-rs", "fake-aqua-rs", "--provider", "cpu", "--clips", *clips,
                                       "--python-results", str(py_root), "--out-dir", str(out),
                                       "--python-fps", "shark_0828_10s=0.80"], runner=fake_runner)
        self.assertEqual(rc, 1, text)  # frame-count mismatch on the second clip fails the gate
        self.assertEqual([c[1] for c in calls].count("video"), 2)
        self.assertIn("--provider", calls[0])
        self.assertIn("# Gate 4 video benchmark: Python v2 vs Rust CPU", text)
        self.assertIn("| shark_0826_10s | Python v2 | 320 | yes | 381.0 | 0.84 | - | 1.600 | 3.200 | 0.400 | 0.320 |"
                      " 0.0040 | 205.0 | 3.50 | 0.400 |", text)
        self.assertIn("| shark_0828_10s | Rust CPU | 318 | NO |", text)
        self.assertIn("VIDEO BENCH RESULT: FAIL", text)

        rep = json.loads((out / "gate4_video_report_cpu.json").read_text(encoding="utf-8"))
        r1 = rep["clips"]["shark_0826_10s"]["rust"]
        self.assertTrue(r1["frame_count_match"])
        self.assertAlmostEqual(r1["fps"], 320 / r1["seconds"])
        self.assertAlmostEqual(r1["speedup_vs_python"], r1["fps"] / 0.84)
        self.assertEqual(r1["dark_magenta_fraction"], 0.002)
        self.assertEqual(r1["flag"], "pass")
        self.assertEqual(rep["clips"]["shark_0828_10s"]["python"]["fps"], 0.80)
        self.assertAlmostEqual(rep["clips"]["shark_0828_10s"]["python"]["seconds"], 400.0)
        self.assertEqual(rep["clips"]["shark_0826_10s"]["original"]["blue_hue_mean_deg"], 200.0)
        run = json.loads((out / "video_cpu" / "shark_0826_10s" / "rust_run.json").read_text(encoding="utf-8"))
        self.assertEqual(run["reported"], {"frames": 320, "fps": 99.0})

        # --skip-run --skip-qa rebuilds the report from saved artifacts without any command.
        rc, _ = _quiet(bench.main, ["video", "--provider", "cpu", "--clips", *clips, "--python-results", str(py_root),
                                    "--out-dir", str(out), "--skip-run", "--skip-qa"], runner=fake_runner)
        self.assertEqual(len(calls), 4)

    def test_video_report_builder_speed_math(self) -> None:
        rep = bench.build_video_report({
            "clip": {"python_summary": make_qa_summary(300, 2.0, 0.01, 200.0),
                     "rust_summary": make_qa_summary(300, 1.0, 0.005, 205.0),
                     "rust_wall_sec": 30.0, "python_fps": 0.75},
            "no_rust": {"python_summary": make_qa_summary(100, 2.0, 0.01, 200.0), "python_fps": None},
        }, "directml")
        rs = rep["clips"]["clip"]["rust"]
        self.assertAlmostEqual(rs["fps"], 10.0)
        self.assertAlmostEqual(rs["speedup_vs_python"], 10.0 / 0.75)
        self.assertAlmostEqual(rep["clips"]["clip"]["python"]["seconds"], 400.0)
        self.assertIsNone(rep["clips"]["no_rust"]["rust"])
        self.assertIsNone(rep["clips"]["no_rust"]["python"]["seconds"])
        self.assertFalse(rep["passed"])
        md = bench.format_video_markdown(rep)
        self.assertIn("Python v2 vs Rust DirectML", md)
        self.assertIn("| clip | Rust DirectML | 300 | yes | 30.0 | 10.00 | 13.3x |", md)
        self.assertEqual(bench.python_fps_from_summary({"processing": {"fps": 0.9}}), 0.9)
        self.assertIsNone(bench.python_fps_from_summary({}))


if __name__ == "__main__":
    unittest.main()
