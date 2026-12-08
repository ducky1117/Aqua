use crate::{
    Backend, IpcResult, default_provider, ipc, model_default,
    photo::{PhotoCache, TuneParams, thread_count, validate},
};
use anyhow::{Result, ensure};
use rust_aqua::video::{VideoArgs, VideoProcessor};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};
use tauri::{Emitter, State};

#[derive(Default)]
pub struct JobManager {
    flags: Mutex<HashMap<String, Arc<AtomicBool>>>,
    next: AtomicU64,
}
impl JobManager {
    fn create(&self) -> IpcResult<(String, Arc<AtomicBool>)> {
        let id = format!(
            "job-{}-{}",
            std::process::id(),
            self.next.fetch_add(1, Ordering::Relaxed)
        );
        let flag = Arc::new(AtomicBool::new(false));
        self.flags
            .lock()
            .map_err(|_| "job manager unavailable")?
            .insert(id.clone(), flag.clone());
        Ok((id, flag))
    }
    fn finish(&self, id: &str) {
        if let Ok(mut flags) = self.flags.lock() {
            flags.remove(id);
        }
    }
    fn cancel(&self, id: &str) -> bool {
        if let Ok(flags) = self.flags.lock() {
            if let Some(flag) = flags.get(id) {
                flag.store(true, Ordering::Relaxed);
                return true;
            }
        }
        false
    }
}
#[derive(Serialize)]
pub struct StartJobResult {
    job_id: String,
}
#[derive(Deserialize)]
#[serde(default)]
pub struct VideoJobRequest {
    #[serde(alias = "input", alias = "path")]
    pub input_path: String,
    #[serde(alias = "output")]
    pub output_path: String,
    pub model_path: Option<String>,
    pub provider: Option<String>,
    pub mock_depth: bool,
    pub params: TuneParams,
    pub preview_clip_seconds: Option<f64>,
    pub max_frames: Option<usize>,
    pub keyframe_interval: usize,
    pub ema_alpha: f32,
    pub depth_ema: f32,
    pub tone_ema: f32,
    pub depth_scale: f32,
    pub no_interpolate: bool,
    pub interpolate: Option<bool>,
    pub max_gain: Option<f32>,
    pub bluewater_protect: Option<f32>,
    pub far_desat: Option<f32>,
    pub far_desat_start_frac: Option<f32>,
    pub contrast: Option<f32>,
    pub strength: Option<f32>,
    pub chroma_denoise: Option<f32>,
    pub crf: u8,
    pub preset: String,
    pub threads: Option<usize>,
}
impl Default for VideoJobRequest {
    fn default() -> Self {
        Self {
            input_path: String::new(),
            output_path: String::new(),
            model_path: None,
            provider: None,
            mock_depth: false,
            params: TuneParams::default(),
            preview_clip_seconds: None,
            max_frames: None,
            keyframe_interval: 15,
            ema_alpha: 0.08,
            depth_ema: 0.25,
            tone_ema: 0.08,
            depth_scale: 0.5,
            no_interpolate: false,
            interpolate: None,
            max_gain: None,
            bluewater_protect: None,
            far_desat: None,
            far_desat_start_frac: None,
            contrast: None,
            strength: None,
            chroma_denoise: None,
            crf: 18,
            preset: "fast".into(),
            threads: None,
        }
    }
}
#[derive(Deserialize)]
#[serde(default)]
pub struct BatchPhotosRequest {
    #[serde(alias = "inputs", alias = "paths", alias = "files")]
    pub input_paths: Vec<String>,
    pub output_dir: String,
    pub model_path: Option<String>,
    pub provider: Option<String>,
    pub mock_depth: bool,
    pub params: TuneParams,
    #[serde(alias = "format")]
    pub extension: String,
}
impl Default for BatchPhotosRequest {
    fn default() -> Self {
        Self {
            input_paths: vec![],
            output_dir: String::new(),
            model_path: None,
            provider: None,
            mock_depth: false,
            params: TuneParams::default(),
            extension: "jpg".into(),
        }
    }
}

fn video_args(mut req: VideoJobRequest) -> Result<VideoArgs> {
    if let Some(v) = req.max_gain { req.params.max_gain = v; }
    if let Some(v) = req.bluewater_protect { req.params.bluewater_protect = v; }
    if let Some(v) = req.far_desat { req.params.far_desat_strength = v; }
    if let Some(v) = req.far_desat_start_frac { req.params.far_desat_start_frac = v; }
    if let Some(v) = req.contrast { req.params.contrast_strength = v; }
    if let Some(v) = req.strength { req.params.strength = v; }
    if let Some(v) = req.chroma_denoise { req.params.chroma_denoise_strength = v; }
    if let Some(interp) = req.interpolate { req.no_interpolate = !interp; }
    validate(&req.params)?;
    ensure!(
        req.keyframe_interval > 0 && req.max_frames != Some(0),
        "invalid frame limits"
    );
    for value in [req.ema_alpha, req.depth_ema, req.tone_ema, req.depth_scale] {
        ensure!(
            value.is_finite() && value > 0. && value <= 1.,
            "temporal values must be in (0,1]"
        );
    }
    const ALLOWED_PRESETS: &[&str] = &[
        "ultrafast",
        "superfast",
        "veryfast",
        "faster",
        "fast",
        "medium",
        "slow",
        "slower",
        "veryslow",
    ];
    ensure!(
        req.crf <= 51 && req.threads != Some(0),
        "invalid encoder/thread settings"
    );
    ensure!(
        ALLOWED_PRESETS.contains(&req.preset.as_str()),
        "unsupported x264 preset"
    );
    ensure!(
        !req.input_path.is_empty() && !req.output_path.is_empty(),
        "input_path and output_path required"
    );
    let input = std::fs::canonicalize(&req.input_path)?;
    let output = PathBuf::from(&req.output_path);
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let output = std::fs::canonicalize(parent)?.join(
        output
            .file_name()
            .ok_or_else(|| anyhow::anyhow!("output filename required"))?,
    );
    ensure!(input != output, "input and output must differ");
    let info = rust_aqua::video_io::probe_video(&input)?;
    let max_frames = if let Some(s) = req.preview_clip_seconds {
        ensure!(s.is_finite() && s > 0., "preview seconds must be positive");
        Some(
            ((s * info.fps).round() as usize)
                .max(1)
                .min(req.max_frames.unwrap_or(usize::MAX)),
        )
    } else {
        req.max_frames
    };
    Ok(VideoArgs {
        input,
        output,
        model: req.model_path.map(PathBuf::from).or_else(model_default),
        mock_depth: req.mock_depth,
        provider: req.provider.unwrap_or_else(default_provider),
        keyframe_interval: req.keyframe_interval,
        ema_alpha: req.ema_alpha,
        depth_ema: req.depth_ema,
        tone_ema: req.tone_ema,
        depth_scale: req.depth_scale,
        no_interpolate: req.no_interpolate,
        max_gain: req.params.max_gain,
        bluewater_protect: req.params.bluewater_protect,
        far_desat: req.params.far_desat_strength,
        far_desat_start_frac: req.params.far_desat_start_frac,
        contrast: req.params.contrast_strength,
        strength: req.params.strength,
        chroma_denoise: req.params.chroma_denoise_strength,
        crf: req.crf,
        preset: req.preset,
        max_frames,
        threads: req.threads,
    })
}
#[tauri::command(rename_all = "snake_case")]
pub fn start_video_job(
    app: tauri::AppHandle,
    req: VideoJobRequest,
    state: State<'_, Backend>,
) -> IpcResult<StartJobResult> {
    let manager = state.jobs.clone();
    let (id, flag) = manager.create()?;
    let job_id = id.clone();
    std::thread::spawn(move || {
        let mut processed = 0;
        let mut total = 0;
        let mut fps = 0.;
        let mut elapsed_sec = 0.;
        let mut eta_sec = 0.;
        let output_path = req.output_path.clone();
        let _=app.emit("video:progress",json!({"job_id":id,"processed":0,"total":0,"pct":0.,"fps":0.,"elapsed_sec":0.,"eta_sec":0.,"status":"running","output_path":output_path,"error":null}));
        let result: Result<bool> = (|| {
            let args = video_args(req)?;
            if flag.load(Ordering::Relaxed) {
                return Ok(true);
            }
            let mut processor =
                VideoProcessor::new(&args, args.threads.unwrap_or_else(thread_count))?;
            let stats=processor.process_with_progress(&args,Some(&flag),|p| {
                processed=p.processed;total=p.total;fps=p.fps;elapsed_sec=p.elapsed_sec;eta_sec=p.eta_sec;
                let _=app.emit("video:progress",json!({"job_id":id,"processed":processed,"total":total,"pct":if total>0 {100.*processed as f64/total as f64} else {0.},"fps":fps,"elapsed_sec":elapsed_sec,"eta_sec":eta_sec,"status":"running","output_path":output_path,"error":null}));
            })?;
            Ok(stats.cancelled)
        })();
        let (status, error) = match result {
            Ok(true) => ("cancelled", None),
            Ok(false) => ("completed", None),
            Err(e) => ("error", Some(format!("{e:#}"))),
        };
        let _=app.emit("video:progress",json!({"job_id":id,"processed":processed,"total":total,"pct":if status=="completed" {100.} else if total>0 {100.*processed as f64/total as f64} else {0.},"fps":fps,"elapsed_sec":elapsed_sec,"eta_sec":eta_sec,"status":status,"output_path":output_path,"error":error}));
        manager.finish(&id);
    });
    Ok(StartJobResult { job_id })
}
#[tauri::command(rename_all = "snake_case")]
pub fn start_batch_photos(
    app: tauri::AppHandle,
    req: BatchPhotosRequest,
    state: State<'_, Backend>,
) -> IpcResult<StartJobResult> {
    ipc(validate(&req.params))?;
    if req.input_paths.is_empty() || req.output_dir.is_empty() {
        return Err("input_paths and output_dir required".into());
    }
    if !["jpg", "jpeg", "png"].contains(&req.extension.as_str()) {
        return Err("extension must be jpg or png".into());
    }
    let manager = state.jobs.clone();
    let (id, flag) = manager.create()?;
    let job_id = id.clone();
    std::thread::spawn(move || {
        let mut cache = PhotoCache::default();
        let total = req.input_paths.len();
        let mut completed = 0;
        let mut index = 0;
        let mut current = String::new();
        let result: Result<()> = (|| {
            std::fs::create_dir_all(&req.output_dir)?;
            let model = req.model_path.map(PathBuf::from).or_else(model_default);
            let provider = req.provider.unwrap_or_else(default_provider);
            for (i, input) in req.input_paths.iter().enumerate() {
                if flag.load(Ordering::Relaxed) {
                    break;
                }
                index = i + 1;
                current = input.clone();
                let _=app.emit("batch:progress",json!({"job_id":id,"index":index,"total":total,"current_file":current,"status":"running","completed":completed,"error":null}));
                let photo = cache.load(
                    Path::new(input),
                    model.as_deref(),
                    &provider,
                    false,
                    req.mock_depth,
                )?;
                if flag.load(Ordering::Relaxed) {
                    break;
                }
                // Include the sequence number to avoid duplicate basename overwrites.
                let stem = Path::new(input)
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy();
                let output = Path::new(&req.output_dir)
                    .join(format!("{index:04}_{stem}_restored.{}", req.extension));
                cache.save(&photo.photo_id, &output, &req.params)?;
                completed += 1;
                let _=app.emit("batch:progress",json!({"job_id":id,"index":index,"total":total,"current_file":current,"status":"running","completed":completed,"error":null}));
            }
            Ok(())
        })();
        let (status, error) = match result {
            Err(e) => ("error", Some(format!("{e:#}"))),
            Ok(()) if flag.load(Ordering::Relaxed) => ("cancelled", None),
            Ok(()) => ("completed", None),
        };
        let _=app.emit("batch:progress",json!({"job_id":id,"index":index,"total":total,"current_file":current,"status":status,"completed":completed,"error":error}));
        manager.finish(&id);
    });
    Ok(StartJobResult { job_id })
}
#[tauri::command(rename_all = "snake_case")]
pub fn cancel_job(job_id: String, state: State<'_, Backend>) -> bool {
    state.jobs.cancel(&job_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn job_cancellation_is_independent_and_finished_flags_are_removed() {
        let manager = JobManager::default();
        let (first, a) = manager.create().unwrap();
        let (second, b) = manager.create().unwrap();
        assert_ne!(first, second);
        assert!(manager.cancel(&first));
        assert!(a.load(Ordering::Relaxed));
        assert!(!b.load(Ordering::Relaxed));
        manager.finish(&first);
        assert!(!manager.cancel(&first));
        assert!(manager.cancel(&second));
    }
    #[test]
    fn requests_accept_canonical_snake_case_and_defaults() {
        let req:VideoJobRequest=serde_json::from_value(json!({"input_path":"a.mp4","output_path":"b.mp4","preview_clip_seconds":10.0,"mock_depth":true})).unwrap();
        assert_eq!(req.input_path, "a.mp4");
        assert_eq!(req.preview_clip_seconds, Some(10.));
        assert!(req.mock_depth);
        assert_eq!(req.keyframe_interval, 15);
        let batch: BatchPhotosRequest =
            serde_json::from_value(json!({"input_paths":["a.png"],"output_dir":"outputs"}))
                .unwrap();
        assert_eq!(batch.input_paths.len(), 1);
        assert_eq!(batch.extension, "jpg");
        assert!(
            video_args(VideoJobRequest {
                keyframe_interval: 0,
                ..Default::default()
            })
            .is_err()
        );
        assert!(
            video_args(VideoJobRequest {
                preset: "-invalid-flag".into(),
                input_path: "a.mp4".into(),
                output_path: "b.mp4".into(),
                ..Default::default()
            })
            .is_err()
        );
    }
}
