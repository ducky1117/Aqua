# Aqua — Sea-Thru Studio (Desktop, Tauri v2)

Windows desktop app for underwater photo & video restoration. The Rust backend
(`src-tauri/`) wraps the `rust_aqua` Sea-Thru pipeline (ONNX depth via DirectML,
backscatter / attenuation fits, temporal video pipeline). The frontend
(`frontend/`) is plain HTML/CSS/JS served directly by Tauri (`withGlobalTauri: true`),
so there is **no bundler and no frontend build step**.

```
aqua_desktop/
├── frontend/            index.html · styles.css · app.js · assets/logo.svg
├── src-tauri/           Tauri v2 Rust backend (commands + events)
├── scripts/
│   └── package_windows.ps1   Portable ZIP + NSIS .exe + .msi + SHA256SUMS
└── package.json         @tauri-apps/cli ^2
```

## UI: 3 tabs

| Tab | What it does |
|---|---|
| **사진 보정 (Photo Studio)** | Open files / a folder, filmstrip, before/after curtain slider (drag, touch, ←/→ keys, double-click = 50 %), depth-map view, fit / 100 % zoom, full-resolution save. Inspector with presets (built-ins *Deep Reef*, *Open Bluewater*, *Close-up Coral* + user presets) and 12 grouped `TuneParams` sliders using 2-tier rendering: `draft` while dragging, `preview` 140 ms after the drag ends, with a sequence guard so out-of-order responses never flicker. Physics telemetry card (resolution, provider, timings, B∞ / β_B, attenuation RMSE, `gain_cap_fraction`, `water_mask_mean`). |
| **영상 복원 (Video Studio)** | Pick a video (`probe_video`: resolution, FPS, frames, duration, audio, color space, codec), output auto-suggested as `<stem>_seathru.mp4`, validated temporal stabilization defaults, 10-second preview job or full job, cancel, live progress from `video:progress`, automatic H.264 preview proxy for HEVC/10-bit inputs (`prepare_video_preview`), synchronized side-by-side Original / Restored player, "폴더에서 열기". |
| **일괄 처리 & 설정 (Batch & Settings)** | Batch photo queue (jpg / png, current Photo Studio params or a preset), live progress & per-file log from `batch:progress`. ONNX model picker, mock-depth toggle, photo provider, FFmpeg / DirectML diagnostics, presets folder shortcut. |

### Browser preview (no Rust needed)

Open `frontend/index.html` directly in Edge/Chrome. Without `window.__TAURI__`
the app switches to a **Browser Preview Mock Bridge** (orange badge in the header)
that implements every command with synthetic images and simulated jobs.
Hash shortcuts: `index.html#demo` (auto-open sample photos), `#demo,video`, `#demo,batch`.

## IPC contract (frontend ⇄ `src-tauri`)

All names are snake_case. (The frontend also sends camelCase aliases of
multi-word top-level argument keys, so both Tauri argument conventions work.)

| Command | Args |
|---|---|
| `get_app_info` | – |
| `discover_photos` | `{ dirs }` |
| `pick_files` | `{ kind: "photo" \| "folder" \| "video" \| "model", multiple }` |
| `pick_save_path` | `{ default_name, extension }` |
| `load_photo` | `{ path, model_path, provider, refit, mock_depth }` |
| `render_photo` | `{ photo_id, tier: "draft" \| "preview", params }` |
| `close_photo` | `{ photo_id }` (`null` clears all cached photos) |
| `save_photo` | `{ photo_id, output_path, params }` |
| `list_presets` / `save_preset` / `delete_preset` | – / `{ name, params }` / `{ name }` |
| `probe_video` | `{ path }` |
| `prepare_video_preview` | `{ path, max_seconds }` |
| `start_video_job` | `{ req }` → `{ job_id }` |
| `start_batch_photos` | `{ req }` → `{ job_id }` |
| `cancel_job` | `{ job_id }` |
| `open_in_shell` | `{ path }` |

Events: `video:progress`, `batch:progress`.

`TuneParams`: `max_gain`, `z_clip` (number or `null`), `auto_z_clip`, `strength`,
`near_preserve_z`, `bluewater_protect`, `far_desat_strength`, `far_desat_start_frac`,
`contrast_strength`, `camera_matrix_weight`, `chroma_denoise_strength`, `wb_mode`.

`start_video_job` `req`: `input_path`, `output_path`, `model_path`, `mock_depth`, `provider`,
`keyframe_interval`, `ema_alpha`, `depth_ema`, `tone_ema`, `depth_scale`, `interpolate`,
`max_gain`, `bluewater_protect`, `contrast`, `chroma_denoise`, `crf`, `preset`,
`preview_clip_seconds` (`10` or `null`). `input` / `output` are sent as aliases.

`start_batch_photos` `req`: `inputs`, `output_dir`, `format` (`jpg`/`png`), `params`,
`preset`, `model_path`, `provider`, `mock_depth` (`paths` sent as alias of `inputs`).

The frontend reads responses tolerantly (e.g. `jpeg_b64` or `image_jpeg_b64`,
`original_jpeg_b64`, `depth_jpeg_b64`, `render_ms`, `diagnostics.gain_cap_fraction`;
progress payloads with `job_id`, `status`, `pct`, `processed`, `total`, `fps`,
`elapsed_sec`, `eta_sec`; batch payloads with `file`, `output`, `done`, `total`).

## Development

```powershell
cd aqua_desktop
npm install                 # installs @tauri-apps/cli v2
npx tauri dev               # run with live backend
node --check frontend/app.js
```

Requirements: Rust stable (MSVC), Node 20+, WebView2 (built into Windows 11).
MSI bundling uses WiX and NSIS bundling uses NSIS; the Tauri CLI downloads both on first build.

## Local packaging (Windows)

```powershell
# from the repo root — full release: NSIS .exe + .msi + Portable ZIP + SHA256SUMS.txt
powershell -NoProfile -ExecutionPolicy Bypass -File aqua_desktop\scripts\package_windows.ps1 `
    -ModelPath C:\ai_temp\Aqua\models\depth_anything_v2_small.onnx -IncludeFfmpeg

# preview the plan without building anything
powershell -NoProfile -ExecutionPolicy Bypass -File aqua_desktop\scripts\package_windows.ps1 -DryRun
```

| Option | Effect |
|---|---|
| `-DryRun` | Print paths, detected inputs and commands; build/write nothing (exit 0). |
| `-SkipInstallers` | No NSIS/MSI; release exe is built with `tauri build --no-bundle`. |
| `-SkipPortable` | No portable folder / ZIP. |
| `-NoBuild` | Skip `tauri build`; package the existing `src-tauri\target\release` outputs. |
| `-ModelPath <file>` | Depth model to bundle into the portable `models\` (default `<repo>\models\depth_anything_v2_small.onnx`; the `.meta.json` next to it is copied too). Missing model → skipped, with a placement note in `README.txt`. |
| `-OutDir <dir>` | Output directory (default `aqua_desktop\dist`). |
| `-IncludeFfmpeg` | Copy `ffmpeg.exe` / `ffprobe.exe` from `PATH` next to the portable exe. |
| `-ExeName <name>` | Release binary name (default `aqua-studio.exe`). |

Outputs in `aqua_desktop\dist\`:

- `Aqua-Studio-Portable-win64\` and `Aqua-Studio-Portable-win64.zip` — `aqua-studio.exe`, `onnxruntime*.dll` / `DirectML*.dll` (when present), `models\` (when available), `README.txt` (Korean + English quick-start)
- `*_x64-setup.exe` (NSIS) and `*.msi` (WiX); spaces in installer names become `-` so names match GitHub release assets
- `SHA256SUMS.txt` (`<sha256>  <file>`), plus a manifest printed to the console with sizes and hashes

## GitHub Releases

`.github/workflows/release.yml` runs on `windows-latest` for every `v*` tag (or
manually via *Run workflow*, with an optional `release_tag`). It runs the Rust
tests (`rust_aqua --features directml`, `src-tauri`), `npm install`, then
`package_windows.ps1`, and uploads the `.exe`, `.msi`, portable `.zip` and
`SHA256SUMS.txt` to a GitHub Release with generated release notes.

```powershell
git tag v0.2.0
git push origin v0.2.0
```

CI builds do not include the depth model (it is not tracked in git). The release
notes tell users to place it at `models\depth_anything_v2_small.onnx` next to
`aqua-studio.exe` or select it in the app.

`.github/workflows/ci.yml` runs on pushes to `main` and on pull requests:
`node --check`, `tests/test_desktop_frontend.py`, and `cargo test` for `rust_aqua`
and `aqua_desktop/src-tauri`.
