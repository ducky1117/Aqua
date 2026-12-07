"""CPU-only tests for the Phase 3 parity tooling (ONNX export, golden dump, Python-vs-Rust compare)."""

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


if __name__ == "__main__":
    unittest.main()
