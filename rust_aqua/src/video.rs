//! Bounded look-ahead video restoration, faithful to the Phase 2 endpoint scheduler.
use crate::{
    Config, Image, attenuation, backscatter,
    depth::{self, DepthSession},
    illuminant, io, postprocess,
    temporal::{
        DepthTemporalSmoother, OpticalParams, TemporalParamFilter, ToneStats, ToneTemporalFilter,
    },
    util::{resize, resize_area},
    video_io::{VideoReader, VideoWriter},
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use rayon::prelude::*;
use std::{
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

#[derive(Args, Debug, Clone)]
pub struct VideoArgs {
    pub input: PathBuf,
    #[arg(short, long)]
    pub output: PathBuf,
    #[arg(long, required_unless_present = "mock_depth")]
    pub model: Option<PathBuf>,
    #[arg(long, conflicts_with = "model")]
    pub mock_depth: bool,
    #[arg(long,default_value="auto",value_parser=["auto","cpu","directml","cuda"])]
    pub provider: String,
    #[arg(long, default_value_t = 15)]
    pub keyframe_interval: usize,
    #[arg(long, default_value_t = 0.08)]
    pub ema_alpha: f32,
    #[arg(long, default_value_t = 0.25)]
    pub depth_ema: f32,
    #[arg(long, default_value_t = 0.08)]
    pub tone_ema: f32,
    #[arg(long, default_value_t = 0.5)]
    pub depth_scale: f32,
    #[arg(long)]
    pub no_interpolate: bool,
    #[arg(long, default_value_t = 4.5)]
    pub max_gain: f32,
    #[arg(long, default_value_t = 0.65)]
    pub bluewater_protect: f32,
    #[arg(long, default_value_t = 0.25)]
    pub far_desat: f32,
    #[arg(long, default_value_t = 0.65)]
    pub far_desat_start_frac: f32,
    #[arg(long, default_value_t = 0.35)]
    pub contrast: f32,
    #[arg(long, default_value_t = 1.0)]
    pub strength: f32,
    #[arg(long, default_value_t = 4.0)]
    pub chroma_denoise: f32,
    #[arg(long, default_value_t = 18)]
    pub crf: u8,
    #[arg(long, default_value = "fast")]
    pub preset: String,
    #[arg(long)]
    pub max_frames: Option<usize>,
    #[arg(long)]
    pub threads: Option<usize>,
}
pub fn run(args: VideoArgs) -> Result<()> {
    let threads = args
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    ensure!(
        threads > 0 && args.keyframe_interval > 0 && args.max_frames != Some(0),
        "threads, keyframe interval and max frames must be positive"
    );
    for (name, value) in [
        ("ema-alpha", args.ema_alpha),
        ("depth-ema", args.depth_ema),
        ("tone-ema", args.tone_ema),
        ("depth-scale", args.depth_scale),
    ] {
        ensure!(
            value.is_finite() && value > 0.0 && value <= 1.0,
            "{name} must be in (0,1]"
        );
    }
    for value in [
        args.bluewater_protect,
        args.far_desat,
        args.far_desat_start_frac,
        args.contrast,
        args.strength,
    ] {
        ensure!(
            value.is_finite() && (0.0..=1.0).contains(&value),
            "restoration strengths must be in [0,1]"
        );
    }
    ensure!(
        args.max_gain.is_finite()
            && args.max_gain >= 1.0
            && args.chroma_denoise.is_finite()
            && (0.0..=256.0).contains(&args.chroma_denoise)
            && args.crf <= 51,
        "invalid gain, denoise or CRF"
    );
    let input = std::fs::canonicalize(&args.input)?;
    let output = if args.output.exists() {
        std::fs::canonicalize(&args.output)?
    } else {
        let parent = args
            .output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(parent)?;
        std::fs::canonicalize(parent)?.join(
            args.output
                .file_name()
                .context("output filename required")?,
        )
    };
    ensure!(input != output, "input and output paths must differ");
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?
        .install(|| {
            VideoProcessor::new(&args, threads)?
                .process(&args)
                .map(|_| ())
        })
}
#[derive(Clone, Copy)]
struct Endpoint {
    optical: OpticalParams,
    tone: ToneStats,
}
struct Frame {
    rgb: Vec<u8>,
    depth: Image,
}
pub struct VideoProcessor {
    args: VideoArgs,
    cfg: Config,
    session: Option<DepthSession>,
    temporal: TemporalParamFilter,
    depth_temporal: DepthTemporalSmoother,
    tone_temporal: ToneTemporalFilter,
    provider: String,
}
fn linear(rgb: &[u8], w: usize, h: usize) -> Image {
    Image::new(
        w,
        h,
        3,
        rgb.par_iter()
            .map(|&v| io::srgb_to_linear(v as f32 / 255.0))
            .collect(),
    )
    .unwrap()
}
fn guide(rgb: &[u8], w: usize, h: usize) -> Image {
    Image::new(w, h, 3, rgb.par_iter().map(|&v| v as f32 / 255.0).collect()).unwrap()
}
impl VideoProcessor {
    pub fn new(a: &VideoArgs, threads: usize) -> Result<Self> {
        let session = if a.mock_depth {
            None
        } else {
            Some(DepthSession::load(
                a.model.as_deref().context("model required")?,
                threads,
                &a.provider,
            )?)
        };
        let provider = session
            .as_ref()
            .map_or("mock", |s| s.provider.as_str())
            .to_owned();
        Ok(Self {
            args: a.clone(),
            cfg: Config {
                max_gain: a.max_gain,
                bluewater_protect: a.bluewater_protect,
                far_desat_strength: a.far_desat,
                far_desat_start_frac: a.far_desat_start_frac,
                contrast_strength: a.contrast,
                strength: a.strength,
                chroma_denoise_strength: a.chroma_denoise,
                ..Config::default()
            },
            session,
            provider,
            temporal: TemporalParamFilter::new(a.ema_alpha, 0.25),
            depth_temporal: DepthTemporalSmoother::new(a.depth_ema),
            tone_temporal: ToneTemporalFilter::new(a.tone_ema),
        })
    }
    fn fit(&mut self, frame: &Frame, cut: bool) -> Result<Endpoint> {
        let (w, h) = (frame.depth.w, frame.depth.h);
        let scale = (640.0 / w.max(h) as f32).min(1.0);
        let (sw, sh) = (
            ((w as f32 * scale).round_ties_even() as usize).max(1),
            ((h as f32 * scale).round_ties_even() as usize).max(1),
        );
        // Resize sRGB before linearization, matching the Python keyframe path.
        let g = resize_area(&guide(&frame.rgb, w, h), sw, sh);
        let preview: Vec<u8> = g
            .data
            .iter()
            .map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
            .collect();
        let src = linear(&preview, sw, sh);
        let depth = resize_area(&frame.depth, sw, sh);
        let bs = backscatter::fit_backscatter(&backscatter::sample_dark_pixels(&src, &depth)?)?;
        let (direct, _) = backscatter::remove_backscatter(&src, &depth, &bs);
        let illum = illuminant::estimate_illuminant(&direct, &depth);
        let at = attenuation::fit_attenuation(&illum, &depth)?;
        let optical = self.temporal.smooth((bs, at), cut);
        let (direct, _) = backscatter::remove_backscatter(&src, &depth, &optical.0);
        let recovered =
            attenuation::recover_scene_video(&direct, &depth, &optical.1, &src, &self.cfg);
        let mask = attenuation::compute_open_water_mask(
            &src,
            &direct,
            &depth,
            self.cfg.far_desat_start_frac,
            &g,
        );
        let tone = self
            .tone_temporal
            .smooth(postprocess::estimate_tone_stats(&recovered, &mask), cut);
        Ok(Endpoint { optical, tone })
    }
    fn render(&self, frame: &Frame, endpoint: Endpoint) -> Vec<u8> {
        let (w, h) = (frame.depth.w, frame.depth.h);
        let src = linear(&frame.rgb, w, h);
        let (direct, _) = backscatter::remove_backscatter(&src, &frame.depth, &endpoint.optical.0);
        let recovered = attenuation::recover_scene_video(
            &direct,
            &frame.depth,
            &endpoint.optical.1,
            &src,
            &self.cfg,
        );
        let mask = attenuation::compute_open_water_mask(
            &src,
            &direct,
            &frame.depth,
            self.cfg.far_desat_start_frac,
            &guide(&frame.rgb, w, h),
        );
        postprocess::photo_finish_with_tone(
            &recovered,
            &frame.depth,
            &mask,
            &frame.rgb,
            None,
            &self.cfg,
            Some(&endpoint.tone),
        )
    }
    fn flush(
        &self,
        pending: &mut Vec<Frame>,
        start: Endpoint,
        end: Option<Endpoint>,
        writer: &mut VideoWriter,
        progress: &mut Progress<'_>,
    ) -> Result<()> {
        let n = pending.len();
        for (i, frame) in pending.drain(..).enumerate() {
            if progress.cancelled() {
                break;
            }
            let endpoint = end.map_or(start, |end| {
                let t = i as f32 / n as f32;
                Endpoint {
                    optical: TemporalParamFilter::interpolate(&start.optical, &end.optical, t),
                    tone: ToneStats::interpolate(&start.tone, &end.tone, t),
                }
            });
            writer.write(&self.render(&frame, endpoint))?;
            progress.advance()?;
        }
        Ok(())
    }
    pub fn process(&mut self, a: &VideoArgs) -> Result<usize> {
        Ok(self.process_with_progress(a, None, |_| {})?.processed)
    }
    pub fn process_video(
        &mut self,
        input: &Path,
        output: &Path,
        max_frames: Option<usize>,
    ) -> Result<VideoStats> {
        self.process_video_with_progress(input, output, max_frames, None, |_| {})
    }
    pub fn process_video_with_progress<F: FnMut(VideoProgress)>(
        &self,
        input: &Path,
        output: &Path,
        max_frames: Option<usize>,
        cancel: Option<&AtomicBool>,
        on_progress: F,
    ) -> Result<VideoStats> {
        let mut args = self.args.clone();
        args.input = input.into();
        args.output = output.into();
        args.max_frames = max_frames;
        // A fresh temporal state makes this immutable convenience entry point safe
        // to reuse. Existing callers can keep their session via process_with_progress.
        Self::new(
            &args,
            args.threads
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from)),
        )?
        .process_with_progress(&args, cancel, on_progress)
    }
    pub fn process_with_progress<F: FnMut(VideoProgress)>(
        &mut self,
        a: &VideoArgs,
        cancel: Option<&AtomicBool>,
        mut on_progress: F,
    ) -> Result<VideoStats> {
        ensure!(a.input != a.output, "input and output paths must differ");
        ensure!(a.max_frames != Some(0), "max frames must be positive");
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            on_progress(VideoProgress {
                processed: 0,
                total: a.max_frames.unwrap_or(0),
                fps: 0.0,
                elapsed_sec: 0.0,
                eta_sec: 0.0,
            });
            return Ok(VideoStats {
                processed: 0,
                cancelled: true,
            });
        }
        self.temporal.reset();
        self.depth_temporal.reset();
        self.tone_temporal.reset();
        let mut reader = VideoReader::open(&a.input)?;
        let info = reader.info.clone();
        let mut writer = VideoWriter::create(&a.output, &info, Some(&a.input), a.crf, &a.preset)?;
        let mut progress = Progress {
            cancel,
            callback: &mut on_progress,
            last_emit: Instant::now(),
            started: Instant::now(),
            frames: 0,
            total: match (info.nb_frames, a.max_frames) {
                (0, n) => n.unwrap_or(0),
                (n, Some(m)) => n.min(m),
                (n, None) => n,
            },
        };
        let mut pending = Vec::new();
        let mut endpoint = None;
        let mut read = 0;
        let mut fits = 0;
        let mut cuts = 0;
        while a.max_frames.is_none_or(|max| read < max) {
            if progress.cancelled() {
                break;
            }
            let Some(rgb) = reader.read_frame()? else {
                break;
            };
            read += 1;
            let cut = self.temporal.is_scene_cut(&rgb, info.width, info.height);
            if cut {
                if let Some(start) = endpoint {
                    self.flush(&mut pending, start, None, &mut writer, &mut progress)?;
                }
                self.temporal.reset();
                self.temporal.is_scene_cut(&rgb, info.width, info.height);
                self.depth_temporal.reset();
                self.tone_temporal.reset();
                endpoint = None;
                cuts += 1;
            }
            let depth = if let Some(session) = &mut self.session {
                session.infer_scaled(&rgb, info.width, info.height, a.depth_scale)?
            } else {
                let sw = ((info.width as f32 * a.depth_scale).round_ties_even() as usize).max(1);
                let sh = ((info.height as f32 * a.depth_scale).round_ties_even() as usize).max(1);
                resize(&depth::mock_depth(sw, sh)?, info.width, info.height)
            };
            let depth = self.depth_temporal.smooth(&depth, &rgb, cut);
            let frame = Frame { rgb, depth };
            if endpoint.is_none() {
                endpoint = Some(self.fit(&frame, cut)?);
                fits += 1;
            } else if pending.len() >= a.keyframe_interval {
                let end = self.fit(&frame, false)?;
                fits += 1;
                self.flush(
                    &mut pending,
                    endpoint.unwrap(),
                    (!a.no_interpolate).then_some(end),
                    &mut writer,
                    &mut progress,
                )?;
                endpoint = Some(end);
            }
            pending.push(frame);
        }
        if let Some(start) = endpoint.filter(|_| !progress.cancelled()) {
            self.flush(&mut pending, start, None, &mut writer, &mut progress)?;
        }
        if progress.cancelled() {
            drop(writer);
            drop(reader);
            if a.output.exists() {
                std::fs::remove_file(&a.output)?;
            }
            progress.emit();
            return Ok(VideoStats {
                processed: progress.frames,
                cancelled: true,
            });
        }
        ensure!(progress.frames > 0, "video contains no decoded frames");
        writer.finish()?;
        drop(reader);
        let elapsed = progress.started.elapsed().as_secs_f64();
        println!(
            "[video] done: {} frames | {:.2}s | {:.2} fps | {} fits | {} cuts | provider={}",
            progress.frames,
            elapsed,
            progress.frames as f64 / elapsed,
            fits,
            cuts,
            self.provider
        );
        let metadata = serde_json::json!({"frames_processed":progress.frames,"total_sec":elapsed,"avg_fps":progress.frames as f64/elapsed,"keyframe_fits":fits,"scene_cuts":cuts,"provider":self.provider,"config":self.cfg,"source":info});
        std::fs::write(
            a.output.with_extension("meta.json"),
            serde_json::to_vec_pretty(&metadata)?,
        )?;
        progress.emit();
        Ok(VideoStats {
            processed: progress.frames,
            cancelled: false,
        })
    }
}
#[derive(Clone, Debug)]
pub struct VideoProgress {
    pub processed: usize,
    pub total: usize,
    pub fps: f64,
    pub elapsed_sec: f64,
    pub eta_sec: f64,
}
#[derive(Clone, Debug)]
pub struct VideoStats {
    pub processed: usize,
    pub cancelled: bool,
}
struct Progress<'a> {
    cancel: Option<&'a AtomicBool>,
    callback: &'a mut dyn FnMut(VideoProgress),
    last_emit: Instant,
    started: Instant,
    frames: usize,
    total: usize,
}
impl Progress<'_> {
    fn cancelled(&self) -> bool {
        self.cancel.is_some_and(|c| c.load(Ordering::Relaxed))
    }
    fn emit(&mut self) {
        let elapsed_sec = self.started.elapsed().as_secs_f64();
        let fps = self.frames as f64 / elapsed_sec.max(1e-9);
        (self.callback)(VideoProgress {
            processed: self.frames,
            total: self.total,
            fps,
            elapsed_sec,
            eta_sec: self.total.saturating_sub(self.frames) as f64 / fps.max(1e-9),
        });
        self.last_emit = Instant::now();
    }
    fn advance(&mut self) -> Result<()> {
        self.frames += 1;
        if self.frames % 5 == 0 || self.last_emit.elapsed().as_secs_f64() >= 0.5 {
            self.emit();
        }
        if self.frames % 30 == 0 {
            let elapsed = self.started.elapsed().as_secs_f64();
            let fps = self.frames as f64 / elapsed.max(1e-9);
            let count = if self.total > 0 {
                format!(
                    "{}/{} ({:.1}%)",
                    self.frames,
                    self.total,
                    100.0 * self.frames as f64 / self.total as f64
                )
            } else {
                format!("{}/?", self.frames)
            };
            let eta = if self.total > 0 {
                format!(
                    "{:.0}s",
                    self.total.saturating_sub(self.frames) as f64 / fps
                )
            } else {
                "?".into()
            };
            println!("[video] {count} | {fps:.1} fps | elapsed {elapsed:.0}s | ETA {eta}");
            std::io::stdout().flush()?;
        }
        Ok(())
    }
}
