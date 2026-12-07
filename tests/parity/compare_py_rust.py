"""Compare a Python golden dump with a Rust dump (Shared Parity Contract) and benchmark speed.

Both directories use the layout written by ``scripts/generate_golden.py``; any file missing on
either side is skipped (and listed). Reported:

* final sRGB parity (``final_srgb.png``): PSNR overall + per channel, SSIM (Wang et al. 2004,
  11x11 Gaussian window, sigma 1.5, K1 0.01, K2 0.03, L 255, population statistics, mean over
  the interior that excludes the 5-pixel window border, averaged over R/G/B), max error,
  MAE, P99 abs error and share of pixels off by more than 1 / 2 codes;
* per-stage numerics for every shared ``.npy`` (MAE, RMSE, max abs error, Pearson r);
* fitted parameter deltas (``backscatter_params``, ``atten_params``) and fit RMSE;
* speed: per-stage seconds from ``timings_sec`` and speedup ``py_sec / rust_sec``.

Artifacts: ``--diff-out`` writes a 3-panel PNG ``Python | Rust | 5x abs error`` with a
PSNR/SSIM/speedup banner; ``--json-out`` writes the full report; Markdown tables go to stdout.
The exit code is 1 when PSNR < ``--min-psnr`` or SSIM < ``--min-ssim`` (or a shape differs).

``--align-crop`` handles RAW active-area mismatches (e.g. ``rawler`` decoding an Olympus ORF to
4034x3016 with its optical border while LibRaw/``rawpy`` crops to 4014x3016): when the two
sides differ in (H, W) by at most ``--align-max-margin`` pixels per axis, the integer crop
offset ``(dy, dx)`` of the larger frame is found once by exhaustive normalised
cross-correlation (``cv2.matchTemplate`` / ``TM_CCOEFF_NORMED``) of the luminance of
``preview_srgb`` (else ``linear_rgb``, else ``final_srgb``) over every offset in
``[0..dH] x [0..dW]``, and that single offset is applied to every stage before computing
pixel-aligned metrics. The offset is recorded as ``crop_alignment`` in the JSON and Markdown.
Without the flag any shape mismatch is an error (strict mode).

``--batch`` treats ``--py-dir``/``--rust-dir`` as parents and compares every subdirectory name
present in both (e.g. the four RAW samples); ``--diff-out`` is then a directory.

Examples
--------
python tests/parity/compare_py_rust.py --py-dir tests/parity/golden/P5152803 \
    --rust-dir out/rust/P5152803 --diff-out out/parity_diff.png --json-out out/parity_report.json
python tests/parity/compare_py_rust.py --batch --py-dir tests/parity/golden --rust-dir out/rust \
    --diff-out out/diffs --json-out out/parity_batch.json --min-psnr 40 --min-ssim 0.99
python tests/parity/compare_py_rust.py --batch --align-crop --py-dir tests/parity/golden \
    --rust-dir outputs/gate3_rust_e2e --diff-out outputs/gate4_reports/diffs
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

STAGES = ("linear_rgb", "depth_raw", "depth", "backscatter", "direct_signal", "illuminant",
          "recovered_linear")
FINAL_PNG = "final_srgb.png"
PREVIEW_PNG = "preview_srgb.png"
PARAM_KEYS = {
    "backscatter_params": ("B_inf", "beta_B", "J_prime", "beta_D_prime"),
    "atten_params": ("a", "b", "c", "d"),
}
ALIGN_MAX_MARGIN = 64
ALIGN_REFERENCES = (PREVIEW_PNG, "linear_rgb.npy", FINAL_PNG)
SSIM_WIN, SSIM_SIGMA, SSIM_K1, SSIM_K2 = 11, 1.5, 0.01, 0.03
CHANNELS = ("R", "G", "B")


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def psnr(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10(data_range * data_range / mse)


def ssim_channel(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    """Gaussian-window SSIM of one 2-D channel (Wang et al. 2004)."""
    x = np.asarray(a, np.float64)
    y = np.asarray(b, np.float64)
    c1 = (SSIM_K1 * data_range) ** 2
    c2 = (SSIM_K2 * data_range) ** 2

    def blur(img):
        return cv2.GaussianBlur(img, (SSIM_WIN, SSIM_WIN), SSIM_SIGMA, borderType=cv2.BORDER_REFLECT)

    mu_x, mu_y = blur(x), blur(y)
    sxx = blur(x * x) - mu_x * mu_x
    syy = blur(y * y) - mu_y * mu_y
    sxy = blur(x * y) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sxy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sxx + syy + c2)
    smap = num / den
    pad = (SSIM_WIN - 1) // 2
    if smap.shape[0] > 2 * pad and smap.shape[1] > 2 * pad:
        smap = smap[pad:-pad, pad:-pad]
    return float(smap.mean())


def ssim(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> tuple[float, list[float]]:
    """Mean SSIM over channels, plus per-channel values."""
    if a.ndim == 2:
        v = ssim_channel(a, b, data_range)
        return v, [v]
    per = [ssim_channel(a[..., c], b[..., c], data_range) for c in range(a.shape[-1])]
    return float(np.mean(per)), per


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, np.float64).ravel()
    y = np.asarray(b, np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    den = math.sqrt(float(np.dot(x, x)) * float(np.dot(y, y)))
    if den == 0.0:
        return 1.0 if np.array_equal(np.asarray(a), np.asarray(b)) else 0.0
    return float(np.dot(x, y) / den)


def array_stats(py: np.ndarray, rs: np.ndarray) -> dict:
    d = np.asarray(py, np.float64) - np.asarray(rs, np.float64)
    ad = np.abs(d)
    ref_scale = float(np.mean(np.abs(np.asarray(py, np.float64))))
    return {
        "mae": float(ad.mean()),
        "rmse": float(np.sqrt(np.mean(d * d))),
        "max_abs_err": float(ad.max()),
        "pearson_r": pearson(py, rs),
        "rel_mae": float(ad.mean() / ref_scale) if ref_scale > 0 else 0.0,
        "py_mean": float(np.mean(py)),
        "rust_mean": float(np.mean(rs)),
    }


def image_stats(py_u8: np.ndarray, rs_u8: np.ndarray) -> dict:
    py_i = py_u8.astype(np.int16)
    rs_i = rs_u8.astype(np.int16)
    ad = np.abs(py_i - rs_i)
    s_mean, s_per = ssim(py_u8, rs_u8)
    return {
        "psnr_db": psnr(py_u8, rs_u8),
        "psnr_per_channel_db": {CHANNELS[c]: psnr(py_u8[..., c], rs_u8[..., c]) for c in range(3)},
        "ssim": s_mean,
        "ssim_per_channel": {CHANNELS[c]: s_per[c] for c in range(3)},
        "max_abs_err": int(ad.max()),
        "mae": float(ad.mean()),
        "p99_abs_err": float(np.percentile(ad, 99)),
        "frac_gt1": float((ad > 1).mean()),
        "frac_gt2": float((ad > 2).mean()),
    }


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_png(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_meta(d: Path) -> dict:
    p = d / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# --------------------------------------------------------------------------------------
# Active-area crop alignment
# --------------------------------------------------------------------------------------
class AlignmentError(ValueError):
    """The two frames cannot be related by a small integer crop."""


def luminance(img: np.ndarray) -> np.ndarray:
    """Rec.709 luma (any scale) of an ``[H,W,3]`` image, or the ``[H,W]`` image itself, as float32."""
    a = np.asarray(img, np.float32)
    if a.ndim == 3:
        a = a[..., :3] @ np.asarray([0.2126, 0.7152, 0.0722], np.float32)
    elif a.ndim != 2:
        raise AlignmentError(f"cannot take luminance of shape {a.shape}")
    return np.ascontiguousarray(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)


def find_crop_offset(img_a: np.ndarray, img_b: np.ndarray,
                     max_margin: int = ALIGN_MAX_MARGIN) -> dict:
    """Integer crop offset of the larger frame that best matches the smaller one.

    One side must be at least as large as the other on both axes and the difference must be
    ``<= max_margin`` per axis. Every offset in ``[0..dH] x [0..dW]`` is scored exactly with
    zero-mean normalised cross-correlation of luminance (invariant to gain/offset, so it
    tolerates the small tone differences between RAW decoders); a flat frame falls back to
    minimum mean squared error. Returns ``dy``/``dx`` (offset inside the larger frame), which
    side is larger, the score, and the margin of the best score over the runner-up.
    """
    ha, wa = np.shape(img_a)[:2]
    hb, wb = np.shape(img_b)[:2]
    dh, dw = abs(ha - hb), abs(wa - wb)
    if dh > max_margin or dw > max_margin:
        raise AlignmentError(f"size difference {dh}x{dw} px (H x W) exceeds the {max_margin} px crop margin "
                             f"({ha}x{wa} vs {hb}x{wb})")
    if ha >= hb and wa >= wb:
        big, small, larger = img_a, img_b, ("a" if (dh or dw) else "none")
    elif hb >= ha and wb >= wa:
        big, small, larger = img_b, img_a, "b"
    else:
        raise AlignmentError(f"neither frame contains the other ({ha}x{wa} vs {hb}x{wb}); "
                             "crop alignment needs one side larger on both axes")
    lb, ls = luminance(big), luminance(small)
    if dh == 0 and dw == 0:
        return {"dy": 0, "dx": 0, "larger": "none", "method": "identity", "score": None, "score_margin": None}
    method = "ncc"
    if float(ls.std()) > 1e-12:
        res = cv2.matchTemplate(lb, ls, cv2.TM_CCOEFF_NORMED).astype(np.float64)
        res[~np.isfinite(res)] = -np.inf
    else:
        res = None
    if res is None or not np.isfinite(res).any():
        method = "mse"
        res = -cv2.matchTemplate(lb, ls, cv2.TM_SQDIFF).astype(np.float64) / ls.size
    flat = res.ravel()
    best = int(np.argmax(flat))
    dy, dx = np.unravel_index(best, res.shape)
    second = np.max(np.delete(flat, best)) if flat.size > 1 else -np.inf
    return {"dy": int(dy), "dx": int(dx), "larger": larger, "method": method, "score": float(flat[best]),
            "score_margin": float(flat[best] - second) if np.isfinite(second) else None}


def _load_reference(d: Path, name: str) -> np.ndarray:
    return load_png(d / name) if name.endswith(".png") else np.load(d / name, allow_pickle=False)


def detect_crop_alignment(py_dir: Path, rust_dir: Path, max_margin: int = ALIGN_MAX_MARGIN) -> dict:
    """Find the single crop offset relating a Python dump to a Rust dump (see module docstring)."""
    for name in ALIGN_REFERENCES:
        if (py_dir / name).exists() and (rust_dir / name).exists():
            a, b = _load_reference(py_dir, name), _load_reference(rust_dir, name)
            off = find_crop_offset(a, b, max_margin)
            py_shape, rs_shape = list(a.shape[:2]), list(b.shape[:2])
            return {"dy": off["dy"], "dx": off["dx"], "py_shape": py_shape, "rust_shape": rs_shape,
                    "aligned_shape": [min(py_shape[0], rs_shape[0]), min(py_shape[1], rs_shape[1])],
                    "cropped_side": {"a": "python", "b": "rust", "none": None}[off["larger"]],
                    "reference": name, "method": off["method"], "score": off["score"],
                    "score_margin": off["score_margin"]}
    raise AlignmentError(f"no shared alignment reference ({', '.join(ALIGN_REFERENCES)})")


def apply_crop_alignment(a: np.ndarray, b: np.ndarray, align: dict | None):
    """Crop ``a`` (Python) and ``b`` (Rust) to the aligned frame, or return them unchanged.

    Arrays whose leading ``(H, W)`` match the alignment's ``py_shape``/``rust_shape`` are cropped
    with the one recorded offset; anything else (equal shapes, other resolutions) is untouched.
    """
    if not align or align.get("cropped_side") is None:
        return a, b
    if list(a.shape[:2]) != align["py_shape"] or list(b.shape[:2]) != align["rust_shape"]:
        return a, b
    h, w = align["aligned_shape"]
    dy, dx = align["dy"], align["dx"]
    if align["cropped_side"] == "python":
        return a[dy:dy + h, dx:dx + w], b
    return a, b[dy:dy + h, dx:dx + w]


def _crop_text(al: dict) -> str:
    def dims(v):
        return "x".join(str(x) for x in v)

    score = "" if al.get("score") is None else ", %s %.6f" % (al["method"], al["score"])
    return (f"dy={al['dy']} dx={al['dx']} (python {dims(al['py_shape'])}, rust {dims(al['rust_shape'])} "
            f"-> {dims(al['aligned_shape'])}{score})")


# --------------------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------------------
def compare_params(py_meta: dict, rs_meta: dict) -> dict:
    out = {}
    for group, keys in PARAM_KEYS.items():
        py_list, rs_list = py_meta.get(group), rs_meta.get(group)
        if not py_list or not rs_list:
            continue
        rows = []
        for i, (p, r) in enumerate(zip(py_list, rs_list)):
            row = {"channel": p.get("channel", CHANNELS[i])}
            for k in keys + ("rmse",):
                if k in p and k in r:
                    pv, rv = float(p[k]), float(r[k])
                    row[k] = {"py": pv, "rust": rv, "delta": rv - pv,
                              "rel_delta": (rv - pv) / abs(pv) if pv != 0 else None}
            rows.append(row)
        out[group] = rows
    return out


def compare_timings(py_meta: dict, rs_meta: dict) -> dict:
    pt, rt = py_meta.get("timings_sec") or {}, rs_meta.get("timings_sec") or {}
    keys = [k for k in pt if k in rt] + [k for k in rt if k not in pt]
    rows = {}
    for k in keys:
        p, r = pt.get(k), rt.get(k)
        rows[k] = {"py_sec": p, "rust_sec": r,
                   "speedup": (p / r) if (p is not None and r) else None}
    return rows


def compare_dirs(py_dir: Path, rust_dir: Path, min_psnr: float | None = None,
                 min_ssim: float | None = None, diff_out: Path | None = None,
                 align_crop: bool = False, align_max_margin: int = ALIGN_MAX_MARGIN) -> dict:
    py_dir, rust_dir = Path(py_dir), Path(rust_dir)
    py_meta, rs_meta = load_meta(py_dir), load_meta(rust_dir)
    report: dict = {"py_dir": str(py_dir), "rust_dir": str(rust_dir), "missing": [], "errors": []}

    align = None
    if align_crop:
        try:
            align = detect_crop_alignment(py_dir, rust_dir, align_max_margin)
        except AlignmentError as exc:
            report["errors"].append(f"align-crop: {exc}")
        report["crop_alignment"] = align

    final = None
    if (py_dir / FINAL_PNG).exists() and (rust_dir / FINAL_PNG).exists():
        a, b = apply_crop_alignment(load_png(py_dir / FINAL_PNG), load_png(rust_dir / FINAL_PNG), align)
        if a.shape != b.shape:
            report["errors"].append(f"final_srgb shape {a.shape} != {b.shape}")
        else:
            final = image_stats(a, b)
            if diff_out is not None:
                render_diff_panel(a, b, final, compare_timings(py_meta, rs_meta), Path(diff_out))
                report["diff_png"] = str(diff_out)
    else:
        report["missing"].append(FINAL_PNG)
    report["final_srgb"] = final

    stages = {}
    if (py_dir / PREVIEW_PNG).exists() and (rust_dir / PREVIEW_PNG).exists():
        a, b = apply_crop_alignment(load_png(py_dir / PREVIEW_PNG), load_png(rust_dir / PREVIEW_PNG), align)
        if a.shape == b.shape:
            stages["preview_srgb"] = {**array_stats(a, b), "shape": list(a.shape), "unit": "uint8"}
        else:
            report["errors"].append(f"preview_srgb shape {a.shape} != {b.shape}")
    for name in STAGES:
        pp, rp = py_dir / f"{name}.npy", rust_dir / f"{name}.npy"
        if not (pp.exists() and rp.exists()):
            report["missing"].append(f"{name}.npy")
            continue
        a, b = apply_crop_alignment(np.load(pp, allow_pickle=False), np.load(rp, allow_pickle=False), align)
        if a.shape != b.shape:
            report["errors"].append(f"{name} shape {a.shape} != {b.shape}")
            continue
        stages[name] = {**array_stats(a, b), "shape": list(a.shape), "unit": "float"}
    report["stages"] = stages
    report["params"] = compare_params(py_meta, rs_meta)
    report["timings"] = compare_timings(py_meta, rs_meta)
    tot = report["timings"].get("total")
    report["speedup_total"] = tot["speedup"] if tot else None

    checks = []
    if final is not None:
        if min_psnr is not None:
            checks.append({"name": "psnr", "value": final["psnr_db"], "threshold": min_psnr,
                           "passed": final["psnr_db"] >= min_psnr})
        if min_ssim is not None:
            checks.append({"name": "ssim", "value": final["ssim"], "threshold": min_ssim,
                           "passed": final["ssim"] >= min_ssim})
    elif min_psnr is not None or min_ssim is not None:
        checks.append({"name": "final_srgb_present", "value": None, "threshold": None, "passed": False})
    if report["errors"]:
        checks.append({"name": "shapes", "value": len(report["errors"]), "threshold": 0, "passed": False})
    report["checks"] = checks
    report["passed"] = all(c["passed"] for c in checks)
    return report


def find_batch_pairs(py_root: Path, rust_root: Path) -> list[str]:
    def samples(root: Path) -> set[str]:
        return {p.name for p in Path(root).iterdir()
                if p.is_dir() and ((p / FINAL_PNG).exists() or (p / "meta.json").exists())}

    return sorted(samples(py_root) & samples(rust_root))


def compare_batch(py_root: Path, rust_root: Path, min_psnr=None, min_ssim=None,
                  diff_dir: Path | None = None, align_crop: bool = False,
                  align_max_margin: int = ALIGN_MAX_MARGIN) -> dict:
    names = find_batch_pairs(py_root, rust_root)
    samples = {}
    for n in names:
        d = None if diff_dir is None else Path(diff_dir) / f"{n}_parity_diff.png"
        samples[n] = compare_dirs(Path(py_root) / n, Path(rust_root) / n, min_psnr, min_ssim, d,
                                  align_crop=align_crop, align_max_margin=align_max_margin)
    finals = [s["final_srgb"] for s in samples.values() if s["final_srgb"]]
    speed = [s["speedup_total"] for s in samples.values() if s["speedup_total"]]
    summary = {
        "n_samples": len(names),
        "min_psnr_db": min((f["psnr_db"] for f in finals), default=None),
        "min_ssim": min((f["ssim"] for f in finals), default=None),
        "max_abs_err": max((f["max_abs_err"] for f in finals), default=None),
        "mean_speedup_total": float(np.mean(speed)) if speed else None,
        "geomean_speedup_total": float(np.exp(np.mean(np.log(speed)))) if speed else None,
    }
    return {"batch": True, "py_root": str(py_root), "rust_root": str(rust_root), "align_crop": bool(align_crop),
            "samples": samples,
            "summary": summary, "passed": bool(names) and all(s["passed"] for s in samples.values())}


# --------------------------------------------------------------------------------------
# Visual diff
# --------------------------------------------------------------------------------------
def _fmt_db(v: float) -> str:
    return "inf" if v is None or math.isinf(v) else f"{v:.2f}"


def render_diff_panel(py_u8: np.ndarray, rs_u8: np.ndarray, final: dict, timings: dict,
                      out: Path, amplify: float = 5.0, max_panel_w: int = 960) -> Path:
    """Write ``Python | Rust | 5x abs error`` with a metrics banner (RGB PNG)."""
    diff = np.clip(np.abs(py_u8.astype(np.int16) - rs_u8.astype(np.int16)) * amplify, 0, 255).astype(np.uint8)
    h, w = py_u8.shape[:2]
    s = min(1.0, max_panel_w / float(w))
    size = (max(1, int(round(w * s))), max(1, int(round(h * s))))
    panels = [p if s == 1.0 else cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in (py_u8, rs_u8, diff)]
    ph, pw = panels[0].shape[:2]
    gap = 4
    label_h, banner_h = 28, 34
    font = cv2.FONT_HERSHEY_SIMPLEX
    sp = (timings.get("total") or {}).get("speedup")
    banner = (f"PSNR {_fmt_db(final['psnr_db'])} dB | SSIM {final['ssim']:.4f} | max err {final['max_abs_err']} "
              f"| MAE {final['mae']:.3f} | speedup {'n/a' if sp is None else f'{sp:.2f}x'}")
    labels = ("Python", "Rust", f"{amplify:g}x Amplified Abs Error")
    # Small fixtures: widen the canvas (panels stay at native size) so no text is clipped.
    text_w = max(cv2.getTextSize(banner, font, 0.6, 1)[0][0] + 16,
                 2 * (pw + gap) + cv2.getTextSize(labels[2], font, 0.55, 1)[0][0] + 16)
    canvas = np.full((banner_h + label_h + ph, max(3 * pw + 2 * gap, text_w), 3), 24, np.uint8)
    for i, p in enumerate(panels):
        x0 = i * (pw + gap)
        canvas[banner_h + label_h:, x0:x0 + pw] = p
    for i, txt in enumerate(labels):
        cv2.putText(canvas, txt, (i * (pw + gap) + 8, banner_h + 20), font, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(canvas, banner, (8, 23), font, 0.6, (120, 220, 255), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="RGB").save(out, format="PNG")
    return out


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------
def _json_safe(v):
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, float) and not math.isfinite(v):
        return "inf" if v > 0 else ("-inf" if v < 0 else "nan")
    if isinstance(v, np.generic):
        return _json_safe(v.item())
    return v


def write_json(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")


def _g(v, fmt="{:.4g}") -> str:
    if v is None:
        return "-"
    if isinstance(v, float) and math.isinf(v):
        return "inf"
    return fmt.format(v)


def format_markdown(rep: dict, title: str | None = None) -> str:
    lines = []
    if title:
        lines.append(f"## {title}\n")
    if "crop_alignment" in rep:
        al = rep["crop_alignment"]
        lines += [f"Crop alignment: {_crop_text(al) if al else 'FAILED'}", ""]
    f = rep.get("final_srgb")
    if f:
        lines += ["### Final sRGB parity", "", "| metric | all | R | G | B |", "|---|---|---|---|---|"]
        pc, sc = f["psnr_per_channel_db"], f["ssim_per_channel"]
        lines.append(f"| PSNR (dB) | {_fmt_db(f['psnr_db'])} | " + " | ".join(_fmt_db(pc[c]) for c in CHANNELS) + " |")
        lines.append(f"| SSIM | {f['ssim']:.4f} | " + " | ".join(f"{sc[c]:.4f}" for c in CHANNELS) + " |")
        lines += ["", "| max err | MAE | P99 | >1 code | >2 codes |", "|---|---|---|---|---|",
                  f"| {f['max_abs_err']} | {f['mae']:.4f} | {f['p99_abs_err']:.1f} | "
                  f"{100 * f['frac_gt1']:.3f}% | {100 * f['frac_gt2']:.3f}% |", ""]
    if rep.get("stages"):
        lines += ["### Per-stage parity", "", "| stage | shape | MAE | RMSE | max abs | Pearson r |",
                  "|---|---|---|---|---|---|"]
        for n, s in rep["stages"].items():
            lines.append(f"| {n} | {'x'.join(map(str, s['shape']))} | {_g(s['mae'])} | {_g(s['rmse'])} | "
                         f"{_g(s['max_abs_err'])} | {s['pearson_r']:.6f} |")
        lines.append("")
    for group, rows in (rep.get("params") or {}).items():
        keys = PARAM_KEYS[group] + ("rmse",)
        lines += [f"### {group} (py -> rust, delta)", "", "| ch | " + " | ".join(keys) + " |",
                  "|---|" + "---|" * len(keys)]
        for r in rows:
            cells = []
            for k in keys:
                c = r.get(k)
                cells.append("-" if c is None else f"{c['py']:.4g} -> {c['rust']:.4g} ({c['delta']:+.2e})")
            lines.append(f"| {r['channel']} | " + " | ".join(cells) + " |")
        lines.append("")
    if rep.get("timings"):
        lines += ["### Speed", "", "| stage | python s | rust s | speedup |", "|---|---|---|---|"]
        for k, t in rep["timings"].items():
            lines.append(f"| {k} | {_g(t['py_sec'], '{:.3f}')} | {_g(t['rust_sec'], '{:.3f}')} | "
                         f"{_g(t['speedup'], '{:.2f}x')} |")
        lines.append("")
    if rep.get("missing"):
        lines.append(f"Skipped (missing on one side): {', '.join(rep['missing'])}")
    for e in rep.get("errors", []):
        lines.append(f"ERROR: {e}")
    for c in rep.get("checks", []):
        lines.append(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['name']} "
                     f"{_g(c['value']) if isinstance(c['value'], float) else c['value']} "
                     f">= {c['threshold']}")
    lines.append(f"RESULT: {'PASS' if rep['passed'] else 'FAIL'}")
    return "\n".join(lines)


def format_batch_markdown(rep: dict) -> str:
    aligned = bool(rep.get("align_crop"))
    head = "| sample | PSNR dB | SSIM | max err | MAE | speedup |" + (" crop dy,dx |" if aligned else "") + " result |"
    lines = ["# Batch parity summary", "", head, "|---" * (head.count("|") - 1) + "|"]
    for n, s in rep["samples"].items():
        f = s["final_srgb"] or {}
        crop = ""
        if aligned:
            al = s.get("crop_alignment")
            crop = f" {al['dy']},{al['dx']} |" if al else " FAILED |"
        lines.append(f"| {n} | {_fmt_db(f.get('psnr_db')) if f else '-'} | {_g(f.get('ssim'), '{:.4f}')} | "
                     f"{f.get('max_abs_err', '-')} | {_g(f.get('mae'), '{:.3f}')} | "
                     f"{_g(s['speedup_total'], '{:.2f}x')} |{crop} {'PASS' if s['passed'] else 'FAIL'} |")
    sm = rep["summary"]
    lines += ["", f"samples={sm['n_samples']}  min PSNR={_fmt_db(sm['min_psnr_db'])}  "
              f"min SSIM={_g(sm['min_ssim'], '{:.4f}')}  geomean speedup={_g(sm['geomean_speedup_total'], '{:.2f}x')}",
              ""]
    for n, s in rep["samples"].items():
        lines.append(format_markdown(s, title=n))
        lines.append("")
    lines.append(f"BATCH RESULT: {'PASS' if rep['passed'] else 'FAIL'}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--py-dir", type=Path, required=True, help="Python golden dir (or parent with --batch)")
    p.add_argument("--rust-dir", type=Path, required=True, help="Rust dump dir (or parent with --batch)")
    p.add_argument("--batch", action="store_true", help="Compare matching subdirectories")
    p.add_argument("--diff-out", type=Path, default=None, help="3-panel diff PNG (directory with --batch)")
    p.add_argument("--json-out", type=Path, default=None, help="JSON report path")
    p.add_argument("--min-psnr", type=float, default=40.0, help="Fail below this final PSNR (dB)")
    p.add_argument("--min-ssim", type=float, default=0.99, help="Fail below this final SSIM")
    p.add_argument("--align-crop", action="store_true",
                   help="Auto-align RAW active-area crops (single integer offset for all stages)")
    p.add_argument("--align-max-margin", type=int, default=ALIGN_MAX_MARGIN,
                   help=f"Largest per-axis size difference --align-crop accepts (default {ALIGN_MAX_MARGIN})")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.batch:
        rep = compare_batch(args.py_dir, args.rust_dir, args.min_psnr, args.min_ssim, args.diff_out,
                            align_crop=args.align_crop, align_max_margin=args.align_max_margin)
        if rep["summary"]["n_samples"] == 0:
            print(f"No matching sample subdirectories under {args.py_dir} and {args.rust_dir}", file=sys.stderr)
        print(format_batch_markdown(rep))
    else:
        rep = compare_dirs(args.py_dir, args.rust_dir, args.min_psnr, args.min_ssim, args.diff_out,
                           align_crop=args.align_crop, align_max_margin=args.align_max_margin)
        print(format_markdown(rep, title=f"{args.py_dir.name}: Python vs Rust"))
    if args.json_out is not None:
        write_json(rep, args.json_out)
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
