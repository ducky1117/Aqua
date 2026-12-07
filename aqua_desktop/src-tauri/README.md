# Aqua desktop backend

Tauri v2 serves `../frontend` directly, with global `window.__TAURI__` APIs.
The default feature enables DirectML; `--no-default-features` builds the CPU variant.
Native dialogs use rfd, without a frontend dialog plugin. All command argument names
are snake_case. Command failures reject the invoke promise with a readable error.

Commands: `get_app_info`, `discover_photos`, `pick_files`, `pick_save_path`,
`load_photo`, `render_photo`, `save_photo`, `list_presets`, `save_preset`,
`delete_preset`, `probe_video`, `start_video_job`, `start_batch_photos`,
`cancel_job`, `open_in_shell`.

`Backend` owns a synchronized two-photo LRU and a job manager. Photo entries retain
full-resolution linear RGB, source preview, calibrated depth, direct signal and
camera matrix, plus 1280px preview and 640px draft tiers. Optical parameters are
fitted once at a maximum edge of 640px. A persistent ONNX session is replaced only
when its model/provider changes. Water masks are cached by tier and the exact bits
of `far_desat_start_frac`, with a bounded number of entries. Rendering applies
the engine's recovery and photo finish without depth inference or optical fitting.
The gain diagnostic is the mean of the three channel gain-cap fractions.

Interactive rendering uses a dedicated pool of up to four Rayon threads. Fused
recovery avoids a serial diagnostics pass, and selection-based photo tone
estimation preserves the engine's sample positions and photo white-balance
range; numerical comparisons cover recovery and finished pixels.

Blocking photo work, file dialogs, FFmpeg detection and video probing run on
Tauri's blocking pool. Video and batch jobs use separate background threads and
atomic cancellation flags. Subscribe before invoking a job; progress may arrive
before the start command resolves. Events always include the returned job ID.
Statuses are `running`, `completed`, `cancelled`, or `error`; video `pct` is 0–100.
Batch `index` is one-based and `completed` counts successfully saved photos.

`start_video_job({ req })` accepts:

```json
{
  "input_path": "source.mp4",
  "output_path": "restored.mp4",
  "model_path": null,
  "provider": "directml",
  "mock_depth": false,
  "preview_clip_seconds": 10,
  "max_frames": null,
  "keyframe_interval": 15,
  "ema_alpha": 0.08,
  "depth_ema": 0.25,
  "tone_ema": 0.08,
  "depth_scale": 0.5,
  "no_interpolate": false,
  "crf": 18,
  "preset": "fast",
  "threads": null
}
```

An optional `params` object contains the twelve `TuneParams` fields. The video
engine supports gain, strength, bluewater protection, far desaturation/start,
contrast and denoise; the remaining photo-only parameters apply to photo jobs.
The preview limit is rounded from FPS × seconds and combined with `max_frames`
by taking the smaller value. Cancellation removes the partial restored video.

`start_batch_photos({ req })` accepts `input_paths`, `output_dir`, `model_path`,
`provider`, `mock_depth`, `params`, and `extension` (`jpg`, `jpeg`, or `png`).
The sequential worker owns one persistent photo cache/session. Output names
include a sequence number and `_restored` to avoid duplicate basename collisions.
Cancellation is checked between photo loading and saving, and between photos;
already completed photos remain available.

Presets live in `%LOCALAPPDATA%/Aqua Sea-Thru Studio/presets`. Built-ins cannot be
changed or deleted. User filenames are sanitized and prefixed to avoid Windows
reserved device names. NSIS and MSI targets and RGBA PNG/ICO assets are configured
in `tauri.conf.json`. Runtime ONNX/model/FFmpeg distribution is handled by the
Windows packaging script alongside the portable executable.

Validation:

```powershell
cargo test --manifest-path rust_aqua/Cargo.toml
cargo test --manifest-path aqua_desktop/src-tauri/Cargo.toml
cargo test --release --manifest-path aqua_desktop/src-tauri/Cargo.toml --test backend -- --nocapture
cargo build --release --manifest-path aqua_desktop/src-tauri/Cargo.toml
```

Tests use synthetic images and mock depth. The release backend test measures the
median of five default-parameter renders at each tier against 50ms/180ms budgets.
