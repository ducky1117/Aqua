use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand};
use rust_aqua::{Config, Image, attenuation, backscatter, depth, illuminant, io, npy, postprocess};
use std::{collections::BTreeMap, path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(
    name = "aqua-rs",
    version,
    about = "Standalone multi-core Sea-Thru image and video restoration"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Image(ImageArgs),
    Video(rust_aqua::video::VideoArgs),
}
#[derive(Args)]
struct ImageArgs {
    input: PathBuf,
    #[arg(short, long)]
    output: PathBuf,
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long,conflicts_with_all=["model","input_depth"])]
    mock_depth: bool,
    /// Already calibrated range map (not raw relative disparity).
    #[arg(long, conflicts_with = "model")]
    input_depth: Option<PathBuf>,
    #[arg(long)]
    input_linear: Option<PathBuf>,
    #[arg(long)]
    input_preview: Option<PathBuf>,
    /// Inline 3x3 JSON array, null, or path to JSON (matrix or meta.json).
    #[arg(long)]
    input_matrix: Option<String>,
    #[arg(long)]
    dump_stages: Option<PathBuf>,
    #[arg(long, default_value_t = 8.0)]
    max_gain: f32,
    #[arg(long)]
    z_clip: Option<f32>,
    #[arg(long)]
    auto_z_clip: bool,
    #[arg(long, default_value_t = 0.35)]
    bluewater_protect: f32,
    #[arg(long, default_value_t = 0.25)]
    far_desat: f32,
    #[arg(long, default_value_t = 0.65)]
    far_desat_start_frac: f32,
    #[arg(long, default_value_t = 0.35)]
    contrast: f32,
    #[arg(long, default_value_t = 1.0)]
    strength: f32,
    #[arg(long, default_value_t = 0.0)]
    near_preserve_z: f32,
    #[arg(long, default_value_t = 0.35)]
    matrix_weight: f32,
    #[arg(long, default_value_t = 6.0)]
    chroma_denoise: f32,
    #[arg(long,default_value="gray_world",value_parser=["gray_world","percentile","none"])]
    wb_mode: String,
    #[arg(long)]
    threads: Option<usize>,
    #[arg(long,default_value="cpu",value_parser=["auto","cpu","directml","cuda"])]
    provider: String,
}
fn parse_matrix(s: &str) -> Result<Option<[[f32; 3]; 3]>> {
    let content = if s.trim_start().starts_with('[') || s.trim() == "null" {
        s.to_owned()
    } else {
        std::fs::read_to_string(s).context("read input matrix JSON")?
    };
    let value: serde_json::Value = serde_json::from_str(&content)?;
    let value = if value.is_object() {
        value
            .get("camera_matrix")
            .context("missing camera_matrix")?
            .clone()
    } else {
        value
    };
    let m: Option<[[f32; 3]; 3]> = serde_json::from_value(value)?;
    ensure!(
        m.as_ref()
            .is_none_or(|m| m.as_flattened().iter().all(|v| v.is_finite())),
        "nonfinite camera matrix"
    );
    Ok(m)
}
fn run(a: ImageArgs) -> Result<()> {
    ensure!(
        a.max_gain.is_finite() && a.max_gain >= 1.0,
        "max-gain must be finite and at least 1"
    );
    ensure!(
        a.z_clip.is_none_or(|z| z.is_finite() && z > 0.0),
        "z-clip must be finite and positive"
    );
    for (name, v) in [
        ("bluewater-protect", a.bluewater_protect),
        ("far-desat", a.far_desat),
        ("far-desat-start-frac", a.far_desat_start_frac),
        ("contrast", a.contrast),
        ("strength", a.strength),
        ("matrix-weight", a.matrix_weight),
    ] {
        ensure!(
            v.is_finite() && (0.0..=1.0).contains(&v),
            "{name} must be in [0,1]"
        );
    }
    ensure!(
        a.near_preserve_z.is_finite()
            && a.near_preserve_z >= 0.0
            && a.chroma_denoise.is_finite()
            && (0.0..=256.0).contains(&a.chroma_denoise),
        "invalid near preservation or denoising strength"
    );
    let threads = a
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    ensure!(threads > 0, "threads must be positive");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let cfg = Config {
        max_gain: a.max_gain,
        z_clip: a.z_clip,
        auto_z_clip: a.auto_z_clip,
        strength: a.strength,
        near_preserve_z: a.near_preserve_z,
        bluewater_protect: a.bluewater_protect,
        far_desat_strength: a.far_desat,
        far_desat_start_frac: a.far_desat_start_frac,
        contrast_strength: a.contrast,
        camera_matrix_weight: a.matrix_weight,
        chroma_denoise_strength: a.chroma_denoise,
        wb_mode: a.wb_mode.clone(),
    };
    pool.install(|| process(&a, &cfg, threads))
}
fn process(a: &ImageArgs, cfg: &Config, threads: usize) -> Result<()> {
    let total = Instant::now();
    let mut timings = BTreeMap::new();
    let t = Instant::now();
    // Fixture input bypasses RAW decode entirely; INPUT is then only a provenance label.
    let loaded = if let Some(path) = &a.input_linear {
        let linear = npy::read(path)?;
        ensure!(linear.c == 3, "input-linear must have shape [H,W,3]");
        let preview = if let Some(path) = &a.input_preview {
            let (w, h, p) = io::load_preview(path)?;
            ensure!(
                w == linear.w && h == linear.h,
                "input-preview and input-linear size mismatch"
            );
            p
        } else {
            linear
                .data
                .iter()
                .map(|&v| (io::linear_to_srgb(v) * 255.0 + 0.5) as u8)
                .collect()
        };
        io::Loaded {
            linear,
            preview,
            camera_matrix: None,
        }
    } else {
        let mut loaded = io::load(&a.input)?;
        if let Some(path) = &a.input_preview {
            let (w, h, p) = io::load_preview(path)?;
            ensure!(
                w == loaded.linear.w && h == loaded.linear.h,
                "input-preview size mismatch"
            );
            loaded.preview = p;
        }
        loaded
    };
    let io::Loaded {
        linear,
        preview,
        mut camera_matrix,
    } = loaded;
    linear.validate_finite()?;
    if let Some(s) = &a.input_matrix {
        camera_matrix = parse_matrix(s)?;
    }
    timings.insert("load", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let (w, h) = (linear.w, linear.h);
    let mut active_provider = if a.mock_depth {
        "mock".to_owned()
    } else {
        "input-depth".to_owned()
    };
    let depth = if let Some(path) = &a.input_depth {
        npy::read(path)?
    } else if a.mock_depth {
        depth::mock_depth(w, h)?
    } else {
        let mut session = depth::DepthSession::load(
            a.model
                .as_deref()
                .context("provide --model, --mock-depth, or --input-depth")?,
            threads,
            &a.provider,
        )?;
        active_provider = session.provider.clone();
        session.infer(&preview, w, h)?
    };
    ensure!(
        depth.c == 1 && depth.same_size(&linear),
        "depth must have shape [H,W] matching linear input"
    );
    depth.validate_finite()?;
    ensure!(
        depth.data.iter().all(|&z| z >= 0.0),
        "calibrated depth must be nonnegative"
    );
    timings.insert("depth", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let samples = backscatter::sample_dark_pixels(&linear, &depth)?;
    let bs = backscatter::fit_backscatter(&samples)?;
    let (direct, bc) = backscatter::remove_backscatter(&linear, &depth, &bs);
    timings.insert("backscatter", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let illum = illuminant::estimate_illuminant(&direct, &depth);
    timings.insert("illuminant", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let atten = attenuation::fit_attenuation(&illum, &depth)?;
    timings.insert("attenuation_fit", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let (recovered, gain_cap_fraction) =
        attenuation::recover_scene(&direct, &depth, &atten, &linear, &cfg);
    let guide = Image::new(w, h, 3, preview.iter().map(|&v| v as f32 / 255.0).collect())?;
    let mask = if cfg.bluewater_protect > 0.0 {
        attenuation::compute_open_water_mask(
            &linear,
            &direct,
            &depth,
            cfg.far_desat_start_frac,
            &guide,
        )
    } else {
        Image::zeros(w, h, 1)
    };
    let output =
        postprocess::photo_finish(&recovered, &depth, &mask, &preview, camera_matrix, &cfg);
    timings.insert("recover_and_post", t.elapsed().as_secs_f64());
    timings.insert("total", total.elapsed().as_secs_f64());
    io::save(&a.output, w, h, &output)?;
    if let Some(dir) = &a.dump_stages {
        std::fs::create_dir_all(dir)?;
        let mut arrays = serde_json::Map::new();
        for (name, img) in [
            ("linear_rgb", &linear),
            ("depth", &depth),
            ("backscatter", &bc),
            ("direct_signal", &direct),
            ("illuminant", &illum),
            ("recovered_linear", &recovered),
        ] {
            npy::write(dir.join(format!("{name}.npy")), img)?;
            arrays.insert(
                name.into(),
                serde_json::json!({"file":format!("{name}.npy"),"dtype":"<f4","shape":img.shape()}),
            );
        }
        for (name, rgb) in [("preview_srgb", &preview), ("final_srgb", &output)] {
            io::save(&dir.join(format!("{name}.png")), w, h, rgb)?;
            arrays.insert(
                name.into(),
                serde_json::json!({"file":format!("{name}.png"),"dtype":"uint8","shape":[h,w,3]}),
            );
        }
        let meta = serde_json::json!({"contract_version":1,"reference":"v0.1-python-ref","producer":"rust","input":a.input,"width":w,"height":h,"timings_sec":timings,"config":cfg,"camera_matrix":camera_matrix,"backscatter_params":bs,"atten_params":atten,"diagnostics":{"gain_cap_fraction":gain_cap_fraction,"water_mask_mean":mask.data.iter().map(|&v|v as f64).sum::<f64>()/(w*h) as f64},"provider":active_provider,"depth_source":if a.input_depth.is_some(){"input-depth"}else if a.mock_depth{"mock://linear-gradient"}else{"onnx"},"arrays":arrays});
        std::fs::write(dir.join("meta.json"), serde_json::to_vec_pretty(&meta)?)?;
    }
    println!(
        "{}x{} restored in {:.3}s -> {} | provider={}",
        w,
        h,
        timings["total"],
        a.output.display(),
        active_provider
    );
    Ok(())
}
fn main() -> std::process::ExitCode {
    let result = match Cli::parse().command {
        Command::Image(a) => run(a),
        Command::Video(a) => rust_aqua::video::run(a),
    };
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err:#}");
            std::process::ExitCode::FAILURE
        }
    }
}
