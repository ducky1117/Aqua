"""Export Depth Anything V2 to a single self-contained ONNX file and verify it against PyTorch.

ONNX I/O contract (consumed by ``rust_aqua`` through ``ort`` 2.x)
-----------------------------------------------------------------
* input  ``pixel_values``    float32 ``[1, 3, 518, 518]`` NCHW, ``(rgb / 255 - mean) / std``
* output ``predicted_depth`` float32 ``[1, 518, 518]`` relative disparity (larger = closer)

The weights are stored inline (no ``.onnx.data`` side file). A ``<stem>.meta.json`` next to
the model records the preprocessing constants read from ``AutoImageProcessor`` plus the
fixed-shape resize rule the Rust port should follow:

1. resize the 8-bit sRGB preview to exactly 518x518 (bicubic, aspect ratio NOT preserved),
2. normalize with ``mean``/``std``, run the model,
3. bicubic-upsample ``predicted_depth`` back to the preview's H x W (``align_corners=False``),
4. feed the result to ``calibrate_range_map`` (``is_disparity = true``).

Verification (``--verify``, on by default) compares two levels:

* **model level**: the same ``pixel_values`` tensor through the PyTorch wrapper and ORT
  (max abs error, Pearson r; gate ``r >= --min-corr``),
* **pipeline level**: the frozen Python ``DepthAnythingV2Estimator.predict`` (HF processor,
  aspect-preserving resize) versus the ONNX contract above, on raw disparity and on the
  calibrated ``[z_min, z_max]`` range map (MAE / RMSE in metres). The default synthetic image
  is 518x518, where both preprocessing paths coincide and the same ``r`` gate applies; for an
  arbitrary ``--verify-image`` the gate is ``--min-pipeline-corr``.

``--mock-model`` swaps in a tiny 2-layer convolutional network so the whole export ->
single-file check -> ORT verification path runs on CPU without downloading anything.

Examples
--------
python scripts/export_depth_onnx.py                                  # real model, FP32, verify
python scripts/export_depth_onnx.py --fp16 --output models/depth_anything_v2_small_fp16.onnx
python scripts/export_depth_onnx.py --mock-model --output out/mock.onnx --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
INPUT_NAME = "pixel_values"
OUTPUT_NAME = "predicted_depth"
INPUT_SIZE = 518
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MOCK_MODEL_ID = "mock://tiny-conv2d"


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def _torch():
    import torch

    return torch


def build_mock_model(seed: int = 0):
    """Tiny deterministic 2-layer Conv2d net with an HF-like ``predicted_depth`` output."""
    torch = _torch()
    nn = torch.nn

    class MockDepthModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(8, 1, kernel_size=3, padding=1)

        def forward(self, pixel_values):
            x = torch.relu(self.conv1(pixel_values))
            # softplus keeps the "disparity" strictly positive like the real head's ReLU+bias
            depth = torch.nn.functional.softplus(self.conv2(x)).squeeze(1)
            return SimpleNamespace(predicted_depth=depth)

    gen = torch.Generator().manual_seed(seed)
    model = MockDepthModel()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.3)
    return model.eval()


def build_wrapper(model):
    """Thin module mapping ``pixel_values -> predicted_depth`` (a plain tensor output)."""
    torch = _torch()

    class DepthOnnxWrapper(torch.nn.Module):
        def __init__(self, inner) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values):
            return self.inner(pixel_values=pixel_values).predicted_depth

    return DepthOnnxWrapper(model).eval()


def load_hf_model(model_id: str):
    from transformers import AutoModelForDepthEstimation

    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    return model.float().eval()


def processor_constants(model_id: str | None) -> dict:
    """Preprocessing constants from ``AutoImageProcessor`` (ImageNet defaults for the mock)."""
    if model_id is None:
        return {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "rescale_factor": 1.0 / 255.0,
            "hf_processor": None,
        }
    from transformers import AutoImageProcessor

    proc = AutoImageProcessor.from_pretrained(model_id)
    hf = {}
    for key in ("size", "keep_aspect_ratio", "ensure_multiple_of", "resample", "do_rescale",
                "rescale_factor", "do_normalize", "image_mean", "image_std", "do_pad"):
        val = getattr(proc, key, None)
        if val is not None and not isinstance(val, (int, float, str, bool, list, dict)):
            val = getattr(val, "value", None) if hasattr(val, "value") else str(val)
        if isinstance(val, dict):
            val = {k: v for k, v in val.items() if v is not None}
        hf[key] = val
    hf["class"] = type(proc).__name__
    return {
        "mean": [float(v) for v in proc.image_mean],
        "std": [float(v) for v in proc.image_std],
        "rescale_factor": float(getattr(proc, "rescale_factor", 1.0 / 255.0) or 1.0 / 255.0),
        "hf_processor": hf,
    }


# --------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------
def _export_raw(wrapper, dummy, path: Path, opset: int) -> str:
    """Try the legacy TorchScript exporter, then fall back to the dynamo exporter."""
    torch = _torch()
    errors = []
    for dynamo in (False, True):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kwargs = dict(
                    input_names=[INPUT_NAME],
                    output_names=[OUTPUT_NAME],
                    opset_version=opset,
                    dynamo=dynamo,
                    do_constant_folding=True,
                )
                if dynamo:
                    kwargs["external_data"] = False
                with torch.no_grad():
                    torch.onnx.export(wrapper, (dummy,), str(path), **kwargs)
            return "torchscript" if not dynamo else "dynamo"
        except Exception as exc:  # pragma: no cover - depends on torch build
            errors.append(f"dynamo={dynamo}: {type(exc).__name__}: {exc}")
    raise RuntimeError("ONNX export failed:\n" + "\n".join(errors))


def external_data_files(onnx_path: Path) -> list[Path]:
    """Side files an exporter may leave next to the model (``*.onnx.data``, ``*.data``)."""
    stem = onnx_path.name
    out = []
    for cand in onnx_path.parent.iterdir():
        if cand == onnx_path or not cand.is_file():
            continue
        if cand.name.startswith(stem) and cand.name != stem:
            out.append(cand)
    return out


def uses_external_data(model) -> bool:
    from onnx import TensorProto

    for init in model.graph.initializer:
        if init.data_location == TensorProto.EXTERNAL or len(init.external_data) > 0:
            return True
    return False


def _rename_io(model) -> None:
    """Force the contract names even if an exporter renamed graph inputs/outputs."""
    graph = model.graph
    real_inputs = [i for i in graph.input if i.name not in {t.name for t in graph.initializer}]
    renames = {}
    if len(real_inputs) == 1 and real_inputs[0].name != INPUT_NAME:
        renames[real_inputs[0].name] = INPUT_NAME
    if len(graph.output) == 1 and graph.output[0].name != OUTPUT_NAME:
        renames[graph.output[0].name] = OUTPUT_NAME
    if not renames:
        return
    for vi in list(graph.input) + list(graph.output):
        if vi.name in renames:
            vi.name = renames[vi.name]
    for node in graph.node:
        for i, n in enumerate(node.input):
            if n in renames:
                node.input[i] = renames[n]
        for i, n in enumerate(node.output):
            if n in renames:
                node.output[i] = renames[n]


def convert_fp16(model):
    """FP16 weights/compute with FP32 I/O, so the tensor contract stays unchanged."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=False)
    _toposort(model.graph)  # the converter appends I/O Cast nodes out of order
    return model


def _toposort(graph) -> None:
    """Stable Kahn sort of ``graph.node`` (required by ``onnx.checker``)."""
    available = {i.name for i in graph.input} | {t.name for t in graph.initializer} | {""}
    pending = list(graph.node)
    ordered = []
    while pending:
        progressed = False
        rest = []
        for node in pending:
            if all(n in available for n in node.input):
                ordered.append(node)
                available.update(node.output)
                progressed = True
            else:
                rest.append(node)
        if not progressed:
            raise RuntimeError("ONNX graph has a cycle or dangling input")
        pending = rest
    copies = [type(n)() for n in ordered]
    for dst, src in zip(copies, ordered):
        dst.CopyFrom(src)
    del graph.node[:]
    graph.node.extend(copies)


def export_onnx(wrapper, output: Path, opset: int, fp16: bool = False) -> dict:
    """Export ``wrapper`` to ``output`` as one self-contained ONNX file; return export info."""
    import onnx

    torch = _torch()
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.stem + ".tmp_export.onnx")
    for f in [tmp, *external_data_files(tmp)] if tmp.exists() else []:
        f.unlink()
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)

    exporter = _export_raw(wrapper, dummy, tmp, opset)
    # Load with external data (if any) and re-save inline: one portable file for Rust.
    model = onnx.load(str(tmp), load_external_data=True)
    _rename_io(model)
    if fp16:
        model = convert_fp16(model)
    for f in [tmp, *external_data_files(tmp)]:
        if f.exists():
            f.unlink()
    for f in external_data_files(output) if output.parent.exists() else []:
        if f.name.endswith(".data"):
            f.unlink()
    onnx.save_model(model, str(output), save_as_external_data=False)

    check = onnx.load(str(output), load_external_data=False)
    if uses_external_data(check):
        raise RuntimeError(f"{output} still references external data")
    onnx.checker.check_model(str(output))
    opset_found = max((o.version for o in check.opset_import if o.domain in ("", "ai.onnx")), default=opset)
    return {
        "exporter": exporter,
        "opset": int(opset_found),
        "size_bytes": output.stat().st_size,
        "self_contained": True,
        "fp16": bool(fp16),
        "inputs": [_value_info(v) for v in check.graph.input
                   if v.name not in {t.name for t in check.graph.initializer}],
        "outputs": [_value_info(v) for v in check.graph.output],
    }


def _value_info(v) -> dict:
    from onnx import TensorProto

    tt = v.type.tensor_type
    dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or None) for d in tt.shape.dim]
    return {"name": v.name, "dtype": TensorProto.DataType.Name(tt.elem_type).lower(), "shape": dims}


def write_meta(output: Path, model_id: str, opset: int, consts: dict, export_info: dict) -> Path:
    meta = {
        "input_name": INPUT_NAME,
        "output_name": OUTPUT_NAME,
        "input_height": INPUT_SIZE,
        "input_width": INPUT_SIZE,
        "input_layout": "NCHW",
        "input_dtype": "float32",
        "output_shape": [1, INPUT_SIZE, INPUT_SIZE],
        "mean": consts["mean"],
        "std": consts["std"],
        "rescale_factor": consts["rescale_factor"],
        "normalization": "(rgb_u8 * rescale_factor - mean) / std",
        "resize": {
            "to_model": "bicubic stretch to 518x518 (aspect ratio not preserved)",
            "from_model": "bicubic upsample to preview HxW, align_corners=false",
        },
        "is_disparity": True,
        "model_id": model_id,
        "opset": int(export_info["opset"]),
        "requested_opset": int(opset),
        "precision": "fp16" if export_info["fp16"] else "fp32",
        "io_dtype": "float32",
        "exporter": export_info["exporter"],
        "self_contained": True,
        "onnx_file": output.name,
        "onnx_size_bytes": export_info["size_bytes"],
        "hf_processor": consts["hf_processor"],
    }
    path = output.with_name(output.stem + ".meta.json")
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------
# Inference helpers (Python reference of the Rust contract)
# --------------------------------------------------------------------------------------
def preprocess(rgb_u8: np.ndarray, mean, std, size: int = INPUT_SIZE) -> np.ndarray:
    """uint8 [H, W, 3] -> float32 [1, 3, size, size] (bicubic stretch + ImageNet norm)."""
    from PIL import Image

    img = Image.fromarray(np.ascontiguousarray(rgb_u8), mode="RGB")
    if img.size != (size, size):
        img = img.resize((size, size), resample=Image.BICUBIC)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def upsample_to(pred: np.ndarray, h: int, w: int) -> np.ndarray:
    """[1, h', w'] -> [H, W] bicubic, identical to ``DepthAnythingV2Estimator.predict``."""
    torch = _torch()
    t = torch.from_numpy(np.ascontiguousarray(pred, dtype=np.float32)).unsqueeze(1)
    out = torch.nn.functional.interpolate(t, size=(h, w), mode="bicubic", align_corners=False)
    return out[0, 0].numpy().astype(np.float32)


def make_session(onnx_path: Path, provider: str = "cpu"):
    import onnxruntime as ort

    providers = ["CPUExecutionProvider"]
    if provider == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)


def onnx_predict(session, rgb_u8: np.ndarray, mean, std) -> np.ndarray:
    """Full ONNX contract: preprocess -> run -> upsample to the image size."""
    x = preprocess(rgb_u8, mean, std)
    pred = session.run([OUTPUT_NAME], {INPUT_NAME: x})[0]
    return upsample_to(pred, *rgb_u8.shape[:2])


def synthetic_image(h: int = INPUT_SIZE, w: int = INPUT_SIZE, seed: int = 7) -> np.ndarray:
    """Deterministic underwater-like test image: blue-green depth gradient + textured objects."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    water = np.array([0.05, 0.35, 0.55], np.float32) * (1.0 - 0.5 * y) + np.array([0.15, 0.25, 0.2], np.float32) * y
    img = np.broadcast_to(water, (h, w, 3)).copy()
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for cy, cx, r, col in ((0.75, 0.3, 0.18, (0.55, 0.45, 0.3)), (0.6, 0.72, 0.12, (0.7, 0.3, 0.25)),
                           (0.9, 0.55, 0.22, (0.4, 0.38, 0.28))):
        m = ((yy - cy * h) ** 2 + (xx - cx * w) ** 2) < (r * min(h, w)) ** 2
        img[m] = np.asarray(col, np.float32)
    img += 0.04 * np.sin(xx / 7.0)[..., None] * np.cos(yy / 11.0)[..., None]
    img += rng.normal(0.0, 0.01, img.shape).astype(np.float32)
    img *= (0.85 + 0.15 * x)
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _stats(a: np.ndarray, b: np.ndarray) -> dict:
    a64 = np.asarray(a, np.float64).ravel()
    b64 = np.asarray(b, np.float64).ravel()
    d = a64 - b64
    sa, sb = a64.std(), b64.std()
    if sa == 0.0 and sb == 0.0:
        r = 1.0 if np.array_equal(a64, b64) else 0.0
    elif sa == 0.0 or sb == 0.0:
        r = 0.0
    else:
        r = float(np.corrcoef(a64, b64)[0, 1])
    return {
        "max_abs_err": float(np.abs(d).max()),
        "mae": float(np.abs(d).mean()),
        "rmse": float(np.sqrt(np.mean(d * d))),
        "pearson_r": r,
        "ref_range": [float(a64.min()), float(a64.max())],
    }


def verify(onnx_path: Path, wrapper, meta: dict, torch_estimator, image: np.ndarray,
           provider: str = "cpu", min_corr: float = 0.999, min_pipeline_corr: float = 0.98,
           z_min: float = 1.5, z_max: float = 9.0) -> dict:
    """Compare PyTorch and ORT at model and pipeline level. Returns a report with ``passed``."""
    torch = _torch()
    from seathru_studio.depth_engine import calibrate_range_map

    sess = make_session(onnx_path, provider)
    mean, std = meta["mean"], meta["std"]
    report: dict = {"onnx": str(onnx_path), "provider": sess.get_providers()[0],
                    "image_shape": list(image.shape)}
    checks = []

    # ---- model level: identical input tensor ----
    x = preprocess(image, mean, std)
    t0 = time.perf_counter()
    with torch.no_grad():
        ref = wrapper(torch.from_numpy(x)).float().cpu().numpy()
    t_torch = time.perf_counter() - t0
    t0 = time.perf_counter()
    got = sess.run([OUTPUT_NAME], {INPUT_NAME: x})[0]
    t_ort = time.perf_counter() - t0
    model_level = _stats(ref, got)
    model_level.update({
        "torch_shape": list(ref.shape), "onnx_shape": list(got.shape), "onnx_dtype": str(got.dtype),
        "finite": bool(np.isfinite(got).all()), "torch_sec": t_torch, "onnx_sec": t_ort,
    })
    expected = [1, INPUT_SIZE, INPUT_SIZE]
    checks.append(("model.shape", list(got.shape) == expected, f"{list(got.shape)} == {expected}"))
    checks.append(("model.dtype", got.dtype == np.float32, str(got.dtype)))
    checks.append(("model.finite", model_level["finite"], ""))
    checks.append(("model.pearson_r", model_level["pearson_r"] >= min_corr,
                   f"{model_level['pearson_r']:.6f} >= {min_corr}"))
    report["model_level"] = model_level

    # ---- pipeline level: frozen Python estimator vs ONNX contract ----
    h, w = image.shape[:2]
    py_raw = np.asarray(torch_estimator.predict(image), np.float32)
    ox_raw = onnx_predict(sess, image, mean, std)
    pipe = _stats(py_raw, ox_raw)
    z_py = calibrate_range_map(py_raw, z_min=z_min, z_max=z_max, is_disparity=True)
    z_ox = calibrate_range_map(ox_raw, z_min=z_min, z_max=z_max, is_disparity=True)
    zs = _stats(z_py, z_ox)
    pipe_gate = min_corr if (h, w) == (INPUT_SIZE, INPUT_SIZE) else min_pipeline_corr
    report["pipeline_level"] = {
        "raw_disparity": pipe,
        "range_map_m": {"mae": zs["mae"], "rmse": zs["rmse"], "max_abs_err": zs["max_abs_err"],
                        "pearson_r": zs["pearson_r"], "z_min": z_min, "z_max": z_max},
        "corr_gate": pipe_gate,
        "finite": bool(np.isfinite(ox_raw).all()),
    }
    checks.append(("pipeline.shape", ox_raw.shape == (h, w), f"{ox_raw.shape} == {(h, w)}"))
    checks.append(("pipeline.finite", report["pipeline_level"]["finite"], ""))
    checks.append(("pipeline.pearson_r", pipe["pearson_r"] >= pipe_gate, f"{pipe['pearson_r']:.6f} >= {pipe_gate}"))
    checks.append(("range_map.finite", bool(np.isfinite(z_ox).all()), ""))

    report["checks"] = [{"name": n, "passed": bool(ok), "detail": d} for n, ok, d in checks]
    report["passed"] = all(ok for _, ok, _ in checks)
    return report


class _TorchWrapperEstimator:
    """Estimator-shaped adapter (used with ``--mock-model``) following the ONNX contract."""

    is_disparity = True

    def __init__(self, wrapper, mean, std) -> None:
        self.wrapper, self.mean, self.std = wrapper, mean, std

    def predict(self, rgb_u8: np.ndarray) -> np.ndarray:
        torch = _torch()
        x = torch.from_numpy(preprocess(rgb_u8, self.mean, self.std))
        with torch.no_grad():
            pred = self.wrapper(x).float().cpu().numpy()
        return upsample_to(pred, *rgb_u8.shape[:2])


def _print_report(rep: dict) -> None:
    ml, pl = rep["model_level"], rep["pipeline_level"]
    print("\n| level | metric | value |\n|---|---|---|")
    print(f"| model | shape | {ml['onnx_shape']} ({ml['onnx_dtype']}) |")
    print(f"| model | max abs err | {ml['max_abs_err']:.3e} |")
    print(f"| model | MAE | {ml['mae']:.3e} |")
    print(f"| model | Pearson r | {ml['pearson_r']:.6f} |")
    print(f"| model | torch / ORT sec | {ml['torch_sec']:.3f} / {ml['onnx_sec']:.3f} |")
    rd, rm = pl["raw_disparity"], pl["range_map_m"]
    print(f"| pipeline | raw disparity r | {rd['pearson_r']:.6f} (gate {pl['corr_gate']}) |")
    print(f"| pipeline | raw disparity max abs err | {rd['max_abs_err']:.3e} |")
    print(f"| pipeline | range map MAE (m) | {rm['mae']:.4f} |")
    print(f"| pipeline | range map RMSE (m) | {rm['rmse']:.4f} |")
    print(f"| pipeline | range map max err (m) | {rm['max_abs_err']:.4f} |")
    for c in rep["checks"]:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']} {c['detail']}")
    print(f"\nVERIFY: {'PASSED' if rep['passed'] else 'FAILED'}")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--output", type=Path, default=Path("models/depth_anything_v2_small.onnx"))
    p.add_argument("--opset", type=int, default=17, help="ONNX opset (17 works with ort 2.x / ORT >= 1.14)")
    p.add_argument("--fp16", action="store_true", help="Convert weights/compute to FP16 (I/O stays FP32)")
    p.add_argument("--verify", dest="verify", action="store_true", default=True)
    p.add_argument("--no-verify", dest="verify", action="store_false")
    p.add_argument("--verify-image", type=Path, default=None, help="Image for verification (default synthetic 518x518)")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cpu",
                   help="Device for the PyTorch reference estimator in --verify")
    p.add_argument("--ort-provider", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--min-corr", type=float, default=0.999)
    p.add_argument("--min-pipeline-corr", type=float, default=0.98,
                   help="Pipeline-level r gate for non-518x518 --verify-image inputs")
    p.add_argument("--z-min", type=float, default=1.5)
    p.add_argument("--z-max", type=float, default=9.0)
    p.add_argument("--mock-model", action="store_true", help="Tiny Conv2d model (CPU tests, no download)")
    p.add_argument("--report-json", type=Path, default=None, help="Write the verification report as JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch = _torch()
    torch.manual_seed(0)

    if args.mock_model:
        model_id = MOCK_MODEL_ID
        model = build_mock_model()
        consts = processor_constants(None)
    else:
        model_id = args.model_id
        print(f"Loading {model_id} (FP32, CPU) ...")
        model = load_hf_model(model_id)
        consts = processor_constants(model_id)
    wrapper = build_wrapper(model)

    t0 = time.perf_counter()
    info = export_onnx(wrapper, args.output, args.opset, fp16=args.fp16)
    meta_path = write_meta(args.output, model_id, args.opset, consts, info)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print(f"Exported {args.output} ({info['size_bytes'] / 1e6:.1f} MB, {info['exporter']} exporter, "
          f"opset {info['opset']}, {'fp16' if args.fp16 else 'fp32'}, self-contained) in "
          f"{time.perf_counter() - t0:.1f}s")
    print(f"  inputs:  {info['inputs']}\n  outputs: {info['outputs']}\n  meta:    {meta_path}")

    if not args.verify:
        return 0

    if args.verify_image is not None:
        from seathru_studio.io_layer import load_preview_srgb

        image = load_preview_srgb(args.verify_image)
    else:
        image = synthetic_image()

    if args.mock_model:
        estimator = _TorchWrapperEstimator(wrapper, meta["mean"], meta["std"])
    else:
        from seathru_studio.depth_engine import DepthAnythingV2Estimator

        estimator = DepthAnythingV2Estimator(model_id=model_id, device=args.device)

    min_corr = args.min_corr
    if args.fp16:
        min_corr = min(min_corr, 0.995)
    rep = verify(args.output, wrapper, meta, estimator, image, provider=args.ort_provider,
                 min_corr=min_corr, min_pipeline_corr=args.min_pipeline_corr,
                 z_min=args.z_min, z_max=args.z_max)
    rep["meta"] = meta
    _print_report(rep)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
