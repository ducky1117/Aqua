# aqua-rs

Standalone Rust image and video Sea-Thru restoration. The library exposes the five
stages; the `aqua-rs` binary loads an image, estimates range, restores it, and writes
PNG/JPEG output. No Python process is used by the binary or Rust tests.

## Build and run (Windows MSVC)

Rust 1.92+ and Visual Studio C++ Build Tools are required. From the repository root:

```powershell
$env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path
cargo test --manifest-path rust_aqua/Cargo.toml
cargo build --release --manifest-path rust_aqua/Cargo.toml
rust_aqua/target/release/aqua-rs.exe image photo.ORF -o restored.png --model models/depth_anything_v2_small.onnx --threads 8
rust_aqua/target/release/aqua-rs.exe image test.png -o restored.png --mock-depth --dump-stages outputs/rust
```

The default `ort` features automatically download and link ONNX Runtime CPU
binaries during the first build. No SDK download or `ORT_LIB_LOCATION` is needed.
The first build therefore needs network access; subsequent locked builds can use
Cargo's cache. `Cargo.lock` records tested versions. Copy/distribute the runtime
libraries produced by `ort` with the executable if the selected target uses DLLs.

Optional `--features directml` / `--features cuda` expose `--provider directml` /
`--provider cuda`. CPU is the image default; `auto` is the video default. These features compile on Windows; actual
GPU execution needs the corresponding ONNX Runtime provider and driver libraries.
An unavailable requested provider returns an error rather than silently selecting
CPU. No GPU inference was performed during validation.

## Video (Windows FFmpeg pipes)

Install FFmpeg and FFprobe on PATH, including the `libx264` encoder. Build the
DirectML variant for Windows GPU benchmarks:

```powershell
$env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path
cargo build --release --manifest-path rust_aqua/Cargo.toml --features directml
cargo test --manifest-path rust_aqua/Cargo.toml --features directml
rust_aqua/target/release/aqua-rs.exe video dive.mp4 -o restored.mp4 --model models/depth_anything_v2_small.onnx --provider directml --threads 8
rust_aqua/target/release/aqua-rs.exe video test.mp4 -o restored.mp4 --mock-depth --max-frames 30
```

```text
aqua-rs video INPUT -o OUTPUT
  --model ONNX | --mock-depth
  [--provider auto|directml|cuda|cpu] [--threads N]
  [--keyframe-interval 15] [--ema-alpha 0.08] [--depth-ema 0.25]
  [--tone-ema 0.08] [--depth-scale 0.5] [--no-interpolate]
  [--max-gain 4.5] [--bluewater-protect 0.65]
  [--far-desat 0.25] [--far-desat-start-frac 0.65]
  [--contrast 0.35] [--strength 1.0] [--chroma-denoise 4.0]
  [--crf 18] [--preset fast] [--max-frames N]
```

`auto` tries DirectML when that feature is compiled in, prints a brief failure
notice if session creation fails, and falls back to CPU. Explicit GPU requests
fail if unavailable. Both commands report the selected provider; image stage
`meta.json` and video's adjacent `OUTPUT.meta.json` record it. Mock tests use no GPU.
The `ort` build downloads its feature-matched runtime; distribute any runtime DLLs
present beside the built executable together with it. DirectML requires the
Windows graphics runtime and a supported device driver.
On this Windows MSVC build, ONNX Runtime links statically and `ort` places a
`DirectML.dll` symbolic link beside the executable, pointing to its downloaded
DirectML 1.15.4 redistributable. Copy the actual DLL contents when distributing
the executable; a link into the local Cargo/runtime cache is not portable.

Video retains at most one keyframe interval of full-size RGB/depth frames plus
the incoming endpoint. Fits use a maximum dimension of 640 pixels and deterministic
Rayon-parallel LM trials. One ONNX session is loaded per video. Depth is calibrated
at the scaled size before bilinear upsampling, then smoothed with motion-aware EMA.
Physical parameters and subject-aware tone statistics use EMA and endpoint
interpolation. The attenuation envelope enforces effective R >= G >= B at every
pixel, including interpolated parameters. Scene cuts flush the pending segment
without blending; EOF and `--max-frames` hold the final endpoint without extrapolation.
`--no-interpolate` holds each segment's start parameters and tone; EMA still applies.

Decode uses presentation-timestamp passthrough so nonzero-start stream copies do
not duplicate leading frames. Encoding uses H.264 yuv420p (even dimensions required),
copies optional source audio with `-shortest`, and writes BT.709 frame and stream
tags for BT.709 or unspecified sources. Other declared source color tags are retained.
The output is constant frame rate using the source's average FPS; variable-rate
timestamp preservation is outside this RGB24 interface. Progress is flushed every
30 frames. Early stops and failures close and reap both FFmpeg processes.

## CLI and fixture interchange

```text
aqua-rs image INPUT -o OUTPUT
  --model ONNX | --mock-depth | --input-depth NPY
  [--input-linear NPY] [--input-preview PNG] [--input-matrix JSON_OR_PATH]
  [--dump-stages DIR] [--threads N] [--provider cpu|directml|cuda]
  [--max-gain 8] [--z-clip F] [--auto-z-clip]
  [--bluewater-protect 0.35] [--far-desat 0.25] [--far-desat-start-frac 0.65]
  [--contrast 0.35] [--strength 1] [--near-preserve-z 0]
  [--matrix-weight 0.35] [--chroma-denoise 6]
  [--wb-mode gray_world|percentile|none]
```

`--input-depth` consumes **already calibrated** `[H,W]` ranges in meters, bypassing
inference and calibration. `--input-linear` consumes `[H,W,3]` linear camera RGB
and bypasses image decoding; `INPUT` then acts as a provenance label and need not
exist. Supply the original preview and matrix to replay Python's pure physics:

```powershell
rust_aqua/target/release/aqua-rs.exe image fixture.ORF -o result.png --input-linear golden/linear_rgb.npy --input-depth golden/depth.npy --input-preview golden/preview_srgb.png --input-matrix golden/meta.json --dump-stages outputs/parity --threads 8
```

`--input-matrix` accepts an inline 3×3 JSON array, `null`, a JSON file containing
either, or `meta.json` containing `camera_matrix`. Without `--input-preview`, a
display preview is reconstructed from injected linear RGB. This reconstruction
is convenient for tests; use the original preview for parity.

`--mock-depth` creates the specified deterministic vertical `[0,1]` **depth** ramp
and calibrates with `is_disparity=false`. The Python golden script uses a different
mock (a vertical + horizontal **disparity** ramp). Use its `depth.npy` via
`--input-depth` when comparing physics; the two mock switches alone are not a
matching end-to-end fixture.

Dump layout:

```text
meta.json
linear_rgb.npy  depth.npy  backscatter.npy  direct_signal.npy
illuminant.npy  recovered_linear.npy
preview_srgb.png  final_srgb.png
```

NPY files are v1.0, C-order, little-endian `<f4`, directly readable with
`numpy.load`. Only `[H,W]` and `[H,W,3]` are accepted; wrong dtype, version,
Fortran order, truncated data, and trailing payloads are rejected. JSON contains
`input`, `width`, `height`, `timings_sec`, `camera_matrix`, `backscatter_params`,
`atten_params`, and `diagnostics` (`gain_cap_fraction`, `water_mask_mean`), plus
contract version, producer, config, depth source, and an array manifest. Channel
parameter field names match Python (`B_inf`, `beta_B`, `J_prime`, `beta_D_prime`).

## Architecture

| Module | Implementation |
| --- | --- |
| `io` | `rawler` 0.8.0 sensor decoding, black/white scaling, PPG Bayer demosaicing, active-area crop and EXIF orientation; unity WB linear camera RGB; camera-WB/matrix/gamma preview. Standard images use `image` 0.25.10, EXIF transpose and IEC sRGB conversion. |
| `depth` | `ort` 2.0.0-rc.15 CPU session; NCHW ImageNet normalization; sibling `model.meta.json` names, dimensions, mean/std and disparity flag; bicubic model resizing and range calibration, finite/flat guards and bilateral smoothing. |
| `backscatter` | Ten depth bins, darkest 1%, 400/bin cap, winsorized outliers; 12 bounded soft-L1 multistarts with physical v3 bounds and dark-envelope overshoot penalty; coupled G/B subtraction capped at 88%. |
| `illuminant` | `rayon` 1.12 parallel four-neighbor depth masks, 400 Jacobi iterations at quarter scale (minimum 32×32), area downsampling and linear upsampling; fast reflected-border box guided filter. The frozen Python code uses **normalized depth** as the upsampling guide. |
| `attenuation` | Up to 40,000 depth-stratified samples; channelwise 98th percentile exposure normalization; eight bounded soft-L1 two-exponential fits; degenerate fallback, smooth gain shoulder, Red SNR gate, far-water damping, near preservation, strength blend, gain diagnostics and guided water mask. |
| `postprocess` | Subject-only trimmed Gray World, damped matrix, luminance-proportional black point, 99th-percentile exposure, Reinhard shoulder, IEC sRGB, luminance contrast, positive-Cr-only far suppression, post-WB preview blend and guided chroma denoising (half-resolution coefficients above 640 pixels). |
| `lm` | Lightweight four-parameter LM, sigmoid/logit bounds, finite-difference Jacobian and soft-L1 IRLS; `nalgebra` 0.34.2 solves only a 4×4 system. |
| `npy` | Pure Rust v1.0 reader/writer with buffered I/O; no Python/NumPy dependency. |

`rand` 0.9.5 + `rand_chacha` 0.9.0 provide deterministic seed-42 sampling and
multistarts. Optimization and sampling are serial; image kernels run in a local
Rayon pool selected by `--threads`, avoiding global thread-pool initialization.
`clap` validates arguments; `serde` / `serde_json` serialize metadata; `anyhow`
adds contextual errors. `tempfile` is test-only.

## Fidelity and measured limits

The frozen Python code is the algorithmic reference. This prototype preserves
the equations, physical bounds, robust losses, thresholds, ordering, and fallback
behavior, but **does not promise bit-identical Python output**:

- Rawler PPG and LibRaw/rawpy's default AHD use different demosaicing. The RAW
  preview applies camera WB and the row-normalized camera matrix, then a robust
  99th-percentile white anchor. That anchor approximates LibRaw automatic
  brightness; it does not reproduce LibRaw's histogram and preview tone curve.
  Use injected linear/preview/matrix fixtures to isolate physics from RAW I/O.
- ChaCha8 seed 42 is deterministic but differs from NumPy PCG64. The custom
  sigmoid LM also differs from SciPy's trust-region reflective solver. Both can
  select different minima for weakly identifiable four-parameter fits.
- Image crate's Catmull-Rom preprocessing and floating-point box/bilateral
  kernels approximate PIL/OpenCV; model output interpolation uses PyTorch's
  bicubic `a=-0.75`, half-pixel centers and replicated boundaries.
- CLI contrast defaults to the task's/config's `0.35`. Python's CLI/golden
  defaults to `0.20`; explicitly select equal values for comparisons.

A 64×48 deterministic synthetic PNG was run through the frozen Python golden
generator on CPU with `--contrast 0.35`. Rust replay consumed its exact linear,
depth, preview and matrix fixtures. Measured errors (linear data in `[0,1]`):

| Stage | Maximum absolute error | RMSE |
| --- | ---: | ---: |
| linear RGB | 0 | 0 |
| depth | 0 | 0 |
| backscatter | 0.003914 | 0.001341 |
| direct signal | 0.003914 | 0.001338 |
| illuminant | 0.008563 | 0.002663 |
| recovered linear | 0.028658 | 0.002588 |

Final 8-bit RGB PSNR: **44.9466 dB**, maximum channel error: **9/255**. The release
Rust pipeline reported **0.136 s** with two threads; Python reported **1.43 s**
on this tiny fixture. This is a smoke comparison, not the full-resolution Gate 3
benchmark. No real RAW full-batch benchmark or GPU inference was run. The
coordinator must still evaluate the four RAW fixtures and real Depth Anything
model for image-quality and speed acceptance.

## Validation

23 deterministic Rust tests cover NPY interchange/rejections, transfer functions,
camera neutral preservation, calibrated depth guards, coupled subtraction,
synthetic bounded fitting and exposure invariance, filter borders/edges,
illuminant bounds, black-point RGB ratios, positive-Cr suppression, exact
post-WB water blending, recovery controls, water-mask reference values, finish
modes, half-resolution chroma, CLI dump/replay across thread counts, argument
validation, and a tiny real ONNX CPU graph. The ONNX graph is embedded in test
source; tests need no model download or Python environment.

Validated on Windows x86_64 MSVC, `rustc 1.100.1 (20ddd0171 2026-11-25)`.
`cargo check --features directml,cuda` also passes (compile-only).

API references: [rawler](https://docs.rs/rawler/0.8.0/rawler/),
[ort Session](https://docs.rs/ort/2.0.0-rc.15/ort/session/struct.Session.html).


### Exact cargo test output

Command: cargo test --manifest-path rust_aqua/Cargo.toml

```text
   Compiling ort-sys v2.0.0-rc.15
   Compiling ort v2.0.0-rc.15
   Compiling rust_aqua v0.1.0 (C:\Users\Administrator\orca\workspaces\Aqua\phase3-codex\rust_aqua)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 7.29s
     Running unittests src\lib.rs (rust_aqua\target\debug\build\rust_aqua/0968b30186b3815c\out\rust_aqua-0968b30186b3815c.exe)

running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

     Running unittests src\main.rs (rust_aqua\target\debug\build\rust_aqua/c1b1765fde625cf3\out\aqua_rs-c1b1765fde625cf3.exe)

running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

     Running tests\cli.rs (rust_aqua\target\debug\build\rust_aqua/bb4d8e44328fd42c\out\cli-bb4d8e44328fd42c.exe)

running 2 tests
test cli_invalid_parameters_fail_before_io ... ok
test cli_mock_depth_dumps_contract_and_fixture_replay ... ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.08s

     Running tests\core.rs (rust_aqua\target\debug\build\rust_aqua/19611567eb2370bb\out\core-19611567eb2370bb.exe)

running 20 tests
test camera_matrix_preserves_neutral ... ok
test dark_sampler_filters_nonfinite_and_clips_dead_outliers ... ok
test srgb_roundtrip ... ok
test bounded_lm_recovers_known_exponentials ... ok
test coupled_subtraction_protects_green_without_red_veto ... ok
test post_wb_water_blend_is_exact ... ok
test black_point_preserves_rgb_ratios ... ok
test subtraction_is_exact_below_cap ... ok
test far_suppress_only_positive_cr ... ok
test recovery_identity_strength_clip_and_shoulder ... ok
test box_filter_reflection_matches_hand_computation ... ok
test calibrator_handles_flat_nonfinite_and_disparity ... ok
test guided_filter_preserves_edges_and_constant_values ... ok
test npy_roundtrip_two_and_three_dimensions ... ok
test npy_rejects_wrong_dtype_order_truncation_and_shape ... ok
test water_mask_avoids_near_subject_and_flat_depth ... ok
test finish_modes_and_fast_chroma_are_finite ... ok
test illuminant_shape_bounds_and_isolated_pixels ... ok
test attenuation_is_exposure_invariant_and_bounded ... ok
test backscatter_fit_synthetic_and_degenerate ... ok

test result: ok. 20 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.13s

     Running tests\onnx.rs (rust_aqua\target\debug\build\rust_aqua/eb107a88cfeae80d\out\onnx-eb107a88cfeae80d.exe)

running 1 test
test tiny_onnx_cpu_model_and_metadata ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s

   Doc-tests rust_aqua

running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

```

### Exact cargo release build output

Command: cargo build --release --manifest-path rust_aqua/Cargo.toml

```text
   Compiling ort-sys v2.0.0-rc.15
   Compiling ort v2.0.0-rc.15
   Compiling rust_aqua v0.1.0 (C:\Users\Administrator\orca\workspaces\Aqua\phase3-codex\rust_aqua)
    Finished `release` profile [optimized] target(s) in 42.33s
```
