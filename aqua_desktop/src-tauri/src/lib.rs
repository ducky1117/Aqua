pub mod finish;
mod jobs;
pub mod photo;
pub mod presets;

use anyhow::Result;
use photo::{PhotoCache, PhotoTelemetry, RenderResult, SaveResult, TuneParams};
use presets::{PresetEntry, SavePresetResult};
use serde::Serialize;
use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, Mutex},
};
use tauri::State;

pub type IpcResult<T> = std::result::Result<T, String>;
pub(crate) fn ipc<T>(result: Result<T>) -> IpcResult<T> {
    result.map_err(|e| format!("{e:#}"))
}
#[derive(Default, Clone)]
pub struct Backend {
    pub photos: Arc<Mutex<PhotoCache>>,
    pub jobs: Arc<jobs::JobManager>,
}

pub fn repo_root() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_default();
    for base in [
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf)),
        Some(cwd),
        Some(PathBuf::from(env!("CARGO_MANIFEST_DIR"))),
    ]
    .into_iter()
    .flatten()
    {
        for p in base.ancestors() {
            if p.join("rust_aqua").is_dir() {
                return p.to_owned();
            }
        }
    }
    PathBuf::from(r"C:\ai_temp\Aqua")
}
pub fn model_default() -> Option<PathBuf> {
    let exe = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_default();
    let cwd = std::env::current_dir().unwrap_or_default();
    [
        exe.join("models/depth_anything_v2_small.onnx"),
        cwd.join("models/depth_anything_v2_small.onnx"),
        repo_root().join("models/depth_anything_v2_small.onnx"),
        PathBuf::from(r"C:\ai_temp\Aqua\models\depth_anything_v2_small.onnx"),
    ]
    .into_iter()
    .find(|p| p.is_file())
}
pub fn default_provider() -> String {
    if cfg!(feature = "directml") {
        "directml"
    } else {
        "cpu"
    }
    .into()
}
fn media_dirs() -> Vec<PathBuf> {
    let root = repo_root();
    let mut dirs = vec![root.clone()];
    if root.join("Test").is_dir() {
        dirs.push(root.join("Test"))
    }
    dirs
}
#[derive(Serialize)]
pub struct AppInfo {
    version: String,
    model_path: Option<String>,
    model_found: bool,
    ffmpeg_found: bool,
    ffmpeg_version: Option<String>,
    directml_compiled: bool,
    default_provider: String,
    default_media_dirs: Vec<String>,
    presets_dir: String,
}
#[tauri::command(rename_all = "snake_case")]
async fn get_app_info() -> IpcResult<AppInfo> {
    tauri::async_runtime::spawn_blocking(|| {
        let model = model_default();
        let ffmpeg = Command::new("ffmpeg")
            .arg("-version")
            .output()
            .ok()
            .filter(|o| o.status.success());
        AppInfo {
            version: env!("CARGO_PKG_VERSION").into(),
            model_path: model.as_ref().map(|p| p.to_string_lossy().into_owned()),
            model_found: model.is_some(),
            ffmpeg_found: ffmpeg.is_some(),
            ffmpeg_version: ffmpeg.map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .next()
                    .unwrap_or_default()
                    .to_owned()
            }),
            directml_compiled: cfg!(feature = "directml"),
            default_provider: default_provider(),
            default_media_dirs: media_dirs()
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            presets_dir: presets::presets_dir().to_string_lossy().into_owned(),
        }
    })
    .await
    .map_err(|e| e.to_string())
}
#[derive(Serialize)]
pub struct PhotoEntry {
    id: String,
    name: String,
    path: String,
    dir: String,
    kind: String,
    is_raw: bool,
    size_bytes: u64,
    cached: bool,
}
#[tauri::command(rename_all = "snake_case")]
async fn discover_photos(
    dirs: Option<Vec<String>>,
    state: State<'_, Backend>,
) -> IpcResult<Vec<PhotoEntry>> {
    let cache = state.photos.clone();
    tauri::async_runtime::spawn_blocking(move || {
        ipc((|| {
            let dirs = dirs
                .map(|ds| ds.into_iter().map(PathBuf::from).collect())
                .unwrap_or_else(media_dirs);
            let cache = cache
                .lock()
                .map_err(|_| anyhow::anyhow!("photo cache unavailable"))?;
            let mut out = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for dir in dirs {
                if !dir.is_dir()
                    || dir
                        .file_name()
                        .is_some_and(|n| n.eq_ignore_ascii_case("outputs"))
                {
                    continue;
                }
                for item in std::fs::read_dir(dir)? {
                    let item = item?;
                    let path = item.path();
                    if !path.is_file() {
                        continue;
                    }
                    let ext = path
                        .extension()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_ascii_lowercase();
                    if !["orf", "jpg", "jpeg", "png"].contains(&ext.as_str()) {
                        continue;
                    }
                    let path = std::fs::canonicalize(path)?;
                    let id = photo::photo_id(&path);
                    if !seen.insert(id.clone()) {
                        continue;
                    }
                    out.push(PhotoEntry {
                        id: id.clone(),
                        name: item.file_name().to_string_lossy().into_owned(),
                        path: id,
                        dir: path
                            .parent()
                            .unwrap_or(Path::new(""))
                            .to_string_lossy()
                            .into_owned(),
                        kind: if ext == "orf" { "raw" } else { "photo" }.into(),
                        is_raw: ext == "orf",
                        size_bytes: item.metadata()?.len(),
                        cached: cache.contains(&path),
                    });
                }
            }
            out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
            Ok(out)
        })())
    })
    .await
    .map_err(|e| e.to_string())?
}
#[tauri::command(rename_all = "snake_case")]
async fn pick_files(kind: String, multiple: Option<bool>) -> IpcResult<Vec<String>> {
    tauri::async_runtime::spawn_blocking(move || {
        let dialog = rfd::FileDialog::new();
        let dialog = match kind.as_str() {
            "photo" => dialog.add_filter("Photos", &["orf", "jpg", "jpeg", "png"]),
            "video" => dialog.add_filter("Videos", &["mp4", "mov", "mkv"]),
            "model" => dialog.add_filter("ONNX model", &["onnx"]),
            "folder" => {
                return Ok(dialog
                    .pick_folder()
                    .into_iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect());
            }
            _ => return Err("unknown file kind".into()),
        };
        let paths = if multiple.unwrap_or(true) {
            dialog.pick_files().unwrap_or_default()
        } else {
            dialog.pick_file().into_iter().collect()
        };
        Ok(paths
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect())
    })
    .await
    .map_err(|e| e.to_string())?
}
#[tauri::command(rename_all = "snake_case")]
async fn pick_save_path(
    default_name: String,
    extension: Option<String>,
) -> IpcResult<Option<String>> {
    tauri::async_runtime::spawn_blocking(move || {
        let d = rfd::FileDialog::new().set_file_name(&default_name);
        let d = if let Some(e) = extension {
            d.add_filter("Output", &[e.trim_start_matches('.')])
        } else {
            d
        };
        d.save_file().map(|p| p.to_string_lossy().into_owned())
    })
    .await
    .map_err(|e| e.to_string())
}
#[tauri::command(rename_all = "snake_case")]
async fn load_photo(
    path: String,
    model_path: Option<String>,
    provider: Option<String>,
    refit: Option<bool>,
    mock_depth: Option<bool>,
    state: State<'_, Backend>,
) -> IpcResult<PhotoTelemetry> {
    let cache = state.photos.clone();
    tauri::async_runtime::spawn_blocking(move || {
        ipc((|| {
            let model = model_path.map(PathBuf::from).or_else(model_default);
            cache
                .lock()
                .map_err(|_| anyhow::anyhow!("photo cache unavailable"))?
                .load(
                    Path::new(&path),
                    model.as_deref(),
                    &provider.unwrap_or_else(default_provider),
                    refit.unwrap_or(false),
                    mock_depth.unwrap_or(false),
                )
        })())
    })
    .await
    .map_err(|e| e.to_string())?
}
#[tauri::command(rename_all = "snake_case")]
async fn render_photo(
    photo_id: String,
    tier: String,
    params: TuneParams,
    state: State<'_, Backend>,
) -> IpcResult<RenderResult> {
    let cache = state.photos.clone();
    tauri::async_runtime::spawn_blocking(move || {
        ipc((|| {
            cache
                .lock()
                .map_err(|_| anyhow::anyhow!("photo cache unavailable"))?
                .render(&photo_id, &tier, &params)
        })())
    })
    .await
    .map_err(|e| e.to_string())?
}
#[tauri::command(rename_all = "snake_case")]
async fn close_photo(
    photo_id: Option<String>,
    state: State<'_, Backend>,
) -> IpcResult<bool> {
    let cache = state.photos.clone();
    tauri::async_runtime::spawn_blocking(move || {
        ipc((|| {
            let mut cache = cache
                .lock()
                .map_err(|_| anyhow::anyhow!("photo cache unavailable"))?;
            let removed = match photo_id.as_deref().filter(|s| !s.is_empty()) {
                Some(id) => cache.evict(id),
                None => cache.clear() > 0,
            };
            Ok(removed)
        })())
    })
    .await
    .map_err(|e| e.to_string())?
}
#[tauri::command(rename_all = "snake_case")]
async fn save_photo(
    photo_id: String,
    output_path: String,
    params: TuneParams,
    state: State<'_, Backend>,
) -> IpcResult<SaveResult> {
    let cache = state.photos.clone();
    tauri::async_runtime::spawn_blocking(move || {
        ipc((|| {
            cache
                .lock()
                .map_err(|_| anyhow::anyhow!("photo cache unavailable"))?
                .save(&photo_id, Path::new(&output_path), &params)
        })())
    })
    .await
    .map_err(|e| e.to_string())?
}
#[tauri::command(rename_all = "snake_case")]
fn list_presets() -> IpcResult<Vec<PresetEntry>> {
    ipc(presets::list(&presets::presets_dir()))
}
#[tauri::command(rename_all = "snake_case")]
fn save_preset(name: String, params: TuneParams) -> IpcResult<SavePresetResult> {
    ipc(presets::save(&presets::presets_dir(), &name, params))
}
#[tauri::command(rename_all = "snake_case")]
fn delete_preset(name: String) -> bool {
    presets::delete(&presets::presets_dir(), &name).unwrap_or(false)
}
#[derive(Serialize)]
pub struct VideoMeta {
    path: String,
    name: String,
    width: usize,
    height: usize,
    fps: f64,
    nb_frames: usize,
    duration_sec: f64,
    has_audio: bool,
    color_space: String,
    codec_name: String,
    pix_fmt: String,
    needs_preview_proxy: bool,
}
pub(crate) fn needs_video_preview_proxy(codec_name: &str, pix_fmt: &str) -> bool {
    let codec = codec_name.to_ascii_lowercase();
    let pix = pix_fmt.to_ascii_lowercase();
    !(codec == "h264" && matches!(pix.as_str(), "yuv420p" | "yuvj420p"))
}
fn fnv1a_128(data: &[u8]) -> String {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for &b in data {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 ^= (b ^ 0xa5) as u64;
        h2 = h2.wrapping_mul(0x100000001b3);
    }
    format!("{h1:016x}{h2:016x}")
}
fn run_ffmpeg_preview_proxy(
    src: &Path,
    dst: &Path,
    max_seconds: Option<f64>,
    hwaccel: bool,
) -> Result<()> {
    let mut cmd = Command::new("ffmpeg");
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd.args(["-y", "-v", "error"]);
    if hwaccel {
        cmd.args(["-hwaccel", "auto"]);
    }
    cmd.arg("-i").arg(src);
    if let Some(secs) = max_seconds.filter(|s| s.is_finite() && *s > 0.0) {
        cmd.args(["-t", &format!("{secs:.3}")]);
    }
    cmd.args([
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "scale='if(gt(iw,ih),min(960,iw),-2)':'if(gt(iw,ih),-2,min(960,ih))'",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ])
    .arg(dst);
    let out = cmd.output()?;
    anyhow::ensure!(
        out.status.success(),
        "ffmpeg preview proxy failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(())
}
#[derive(Serialize)]
pub struct PreviewProxyResult {
    proxy_path: String,
    transcoded: bool,
    codec_name: String,
    max_seconds: Option<f64>,
}
#[tauri::command(rename_all = "snake_case")]
async fn probe_video(path: String) -> IpcResult<VideoMeta> {
    tauri::async_runtime::spawn_blocking(move || {
        ipc((|| {
            let p = Path::new(&path);
            let info = rust_aqua::video_io::probe_video(p)?;
            let needs_preview_proxy = needs_video_preview_proxy(&info.codec_name, &info.pix_fmt);
            Ok(VideoMeta {
                name: p
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                path,
                width: info.width,
                height: info.height,
                fps: info.fps,
                nb_frames: info.nb_frames,
                duration_sec: info.nb_frames as f64 / info.fps,
                has_audio: info.has_audio,
                color_space: info.color_space,
                codec_name: info.codec_name,
                pix_fmt: info.pix_fmt,
                needs_preview_proxy,
            })
        })())
    })
    .await
    .map_err(|e| e.to_string())?
}
#[tauri::command(rename_all = "snake_case")]
async fn prepare_video_preview(
    path: String,
    max_seconds: Option<f64>,
) -> IpcResult<PreviewProxyResult> {
    tauri::async_runtime::spawn_blocking(move || {
        ipc((|| {
            let p = Path::new(&path);
            let info = rust_aqua::video_io::probe_video(p)?;
            if !needs_video_preview_proxy(&info.codec_name, &info.pix_fmt) {
                return Ok(PreviewProxyResult {
                    proxy_path: path,
                    transcoded: false,
                    codec_name: info.codec_name,
                    max_seconds,
                });
            }
            let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
            let meta = std::fs::metadata(&canon)?;
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| (d.as_secs(), d.subsec_nanos()))
                .unwrap_or((0, 0));
            let max_ms = max_seconds
                .filter(|s| s.is_finite() && *s > 0.0)
                .map(|s| (s * 1000.0).round() as u64)
                .unwrap_or(0);
            let key = fnv1a_128(
                format!(
                    "v1|{}|{}|{}|{}|{}",
                    canon.to_string_lossy(),
                    meta.len(),
                    mtime.0,
                    mtime.1,
                    max_ms
                )
                .as_bytes(),
            );
            let cache_dir = std::env::temp_dir().join("aqua-studio-preview-cache");
            std::fs::create_dir_all(&cache_dir)?;
            let final_path = cache_dir.join(format!("{key}.mp4"));
            if final_path
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() > 0)
            {
                return Ok(PreviewProxyResult {
                    proxy_path: final_path.to_string_lossy().into_owned(),
                    transcoded: true,
                    codec_name: info.codec_name,
                    max_seconds,
                });
            }
            let tmp_path = cache_dir.join(format!("{key}.{}.tmp.mp4", std::process::id()));
            let res = run_ffmpeg_preview_proxy(&canon, &tmp_path, max_seconds, true)
                .or_else(|_| run_ffmpeg_preview_proxy(&canon, &tmp_path, max_seconds, false));
            if let Err(e) = res {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(e);
            }
            if let Err(_) = std::fs::rename(&tmp_path, &final_path) {
                let _ = std::fs::remove_file(&final_path);
                std::fs::rename(&tmp_path, &final_path)?;
            }
            Ok(PreviewProxyResult {
                proxy_path: final_path.to_string_lossy().into_owned(),
                transcoded: true,
                codec_name: info.codec_name,
                max_seconds,
            })
        })())
    })
    .await
    .map_err(|e| e.to_string())?
}
#[tauri::command(rename_all = "snake_case")]
fn open_in_shell(path: String) -> bool {
    let p = Path::new(&path);
    if !p.exists() {
        return false;
    }
    #[cfg(target_os = "windows")]
    {
        let mut c = Command::new("explorer.exe");
        if p.is_dir() {
            c.arg(p);
        } else {
            c.arg(format!("/select,{}", p.to_string_lossy()));
        }
        c.spawn().is_ok()
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

pub fn run() {
    tauri::Builder::default()
        .manage(Backend::default())
        .invoke_handler(tauri::generate_handler![
            get_app_info,
            discover_photos,
            pick_files,
            pick_save_path,
            load_photo,
            render_photo,
            close_photo,
            save_photo,
            list_presets,
            save_preset,
            delete_preset,
            probe_video,
            prepare_video_preview,
            jobs::start_video_job,
            jobs::start_batch_photos,
            jobs::cancel_job,
            open_in_shell
        ])
        .run(tauri::generate_context!())
        .expect("run Aqua Sea-Thru Studio");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_proxy_detection_flags_hevc_and_10bit() {
        assert!(!needs_video_preview_proxy("h264", "yuv420p"));
        assert!(!needs_video_preview_proxy("H264", "yuvj420p"));
        assert!(needs_video_preview_proxy("hevc", "yuv420p"));
        assert!(needs_video_preview_proxy("h264", "yuv420p10le"));
        assert!(needs_video_preview_proxy("prores", "yuv422p10le"));
        assert!(needs_video_preview_proxy("unknown", "unknown"));
    }

    #[test]
    fn photo_cache_evict_and_clear_handle_missing_entries() {
        let mut cache = PhotoCache::default();
        assert!(!cache.evict("nonexistent"));
        assert_eq!(cache.clear(), 0);
    }
}
