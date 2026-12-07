use crate::{
    Image,
    util::{bounds, percentile, reflect, resize_bicubic},
};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub fn calibrate_range_map(raw: &Image, is_disparity: bool) -> Result<Image> {
    ensure!(raw.c == 1, "depth must have one channel");
    let finite: Vec<f32> = raw.data.iter().copied().filter(|v| v.is_finite()).collect();
    ensure!(!finite.is_empty(), "finite depth predictions required");
    let median = percentile(&finite, 50.0) as f32;
    let low = percentile(&finite, 1.0) as f32;
    let high = percentile(&finite, 99.0) as f32;
    let mut z = raw.clone();
    for v in &mut z.data {
        if !v.is_finite() {
            *v = median;
        }
    }
    let absmax = z.data.iter().map(|v| v.abs()).fold(1.0, f32::max);
    if high - low <= 1e-6 * absmax {
        z.data.fill(5.25);
        return Ok(z);
    }
    z.data.par_iter_mut().for_each(|v| {
        let n = ((*v - low) / (high - low).max(1e-6)).clamp(0.0, 1.0);
        *v = if is_disparity {
            1.0 / (1.0 / 9.0 + n * (1.0 / 1.5 - 1.0 / 9.0))
        } else {
            1.5 + 7.5 * n
        };
    });
    // OpenCV bilateralFilter d=7, circular support r=3, reflect101 boundaries.
    let mut out = z.clone();
    out.data.par_iter_mut().enumerate().for_each(|(i, v)| {
        let y = i / z.w;
        let x = i % z.w;
        let center = z.data[i];
        let mut sum = 0.0;
        let mut weight = 0.0;
        for dy in -3isize..=3 {
            for dx in -3isize..=3 {
                let distance = dx * dx + dy * dy;
                if distance > 9 {
                    continue;
                }
                let val = z.data[reflect(y as isize + dy, z.h, true) * z.w
                    + reflect(x as isize + dx, z.w, true)];
                let ww = (-0.5 * ((val - center) / 0.35).powi(2)
                    - 0.5 * distance as f32 / 4.5f32.powi(2))
                .exp();
                sum += ww * val;
                weight += ww;
            }
        }
        *v = (sum / weight).clamp(1.5, 9.0);
    });
    Ok(out)
}
pub fn mock_depth(w: usize, h: usize) -> Result<Image> {
    let data = (0..h)
        .flat_map(|y| std::iter::repeat_n(y as f32 / (h - 1).max(1) as f32, w))
        .collect();
    calibrate_range_map(&Image::new(w, h, 1, data)?, false)
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelMeta {
    pub input_name: String,
    pub output_name: String,
    pub input_height: usize,
    pub input_width: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub rescale_factor: f32,
    pub is_disparity: bool,
}
impl Default for ModelMeta {
    fn default() -> Self {
        Self {
            input_name: "pixel_values".into(),
            output_name: "predicted_depth".into(),
            input_height: 518,
            input_width: 518,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            rescale_factor: 1.0 / 255.0,
            is_disparity: true,
        }
    }
}
pub fn read_meta(model: &Path) -> Result<ModelMeta> {
    let sidecar = model.with_extension("meta.json");
    let meta = if sidecar.exists() {
        serde_json::from_slice(&std::fs::read(sidecar)?)?
    } else {
        ModelMeta::default()
    };
    ensure!(
        meta.input_height > 0
            && meta.input_width > 0
            && meta.input_height <= 8192
            && meta.input_width <= 8192,
        "invalid ONNX input dimensions"
    );
    ensure!(
        meta.std.iter().all(|v| v.is_finite() && *v > 0.0)
            && meta.mean.iter().all(|v| v.is_finite())
            && meta.rescale_factor.is_finite(),
        "invalid ONNX normalization"
    );
    Ok(meta)
}
/// Loaded ONNX graph reused across image/video frames.
pub struct DepthSession {
    session: ort::session::Session,
    pub meta: ModelMeta,
    pub provider: String,
    pub threads: usize,
}
impl DepthSession {
    pub fn load(model: &Path, threads: usize, provider: &str) -> Result<Self> {
        ensure!(threads > 0, "threads must be positive");
        if provider == "auto" {
            #[cfg(feature = "directml")]
            match Self::load(model, threads, "directml") {
                Ok(session) => return Ok(session),
                Err(e) => eprintln!("[depth] DirectML unavailable ({e}); falling back to cpu"),
            }
            return Self::load(model, threads, "cpu");
        }
        let meta = read_meta(model)?;
        // ONNX Runtime permits only one environment per process. Keep it alive for
        // all reusable sessions, including an auto-provider CPU fallback.
        static ENV: std::sync::OnceLock<
            std::result::Result<ort::environment::Environment, String>,
        > = std::sync::OnceLock::new();
        let env = ENV
            .get_or_init(|| ort::init().build().map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let builder = ort::session::Session::builder(env)?
            .with_intra_threads(threads.max(1))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut builder = match provider {
            "cpu" => builder,
            #[cfg(feature = "directml")]
            "directml" => builder
                .with_parallel_execution(false)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .with_memory_pattern(false)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            #[cfg(feature = "cuda")]
            "cuda" => builder
                .with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            _ => bail!("execution provider {provider} unavailable; compile its Cargo feature"),
        };
        let session = builder.commit_from_file(model)?;
        Ok(Self {
            session,
            meta,
            provider: provider.into(),
            threads,
        })
    }
    pub fn infer(&mut self, preview: &[u8], w: usize, h: usize) -> Result<Image> {
        self.infer_scaled(preview, w, h, 1.0)
    }
    pub fn infer_scaled(
        &mut self,
        preview: &[u8],
        w: usize,
        h: usize,
        depth_scale: f32,
    ) -> Result<Image> {
        ensure!(
            w > 0 && h > 0 && depth_scale.is_finite() && depth_scale > 0.0 && depth_scale <= 1.0,
            "invalid depth dimensions/scale"
        );
        ensure!(
            w.checked_mul(h).and_then(|n| n.checked_mul(3)) == Some(preview.len()),
            "preview size mismatch"
        );
        let sw = ((w as f32 * depth_scale).round_ties_even() as usize).max(1);
        let sh = ((h as f32 * depth_scale).round_ties_even() as usize).max(1);
        let meta = &self.meta;
        let rgb = image::RgbImage::from_raw(w as u32, h as u32, preview.to_vec())
            .context("preview size mismatch")?;
        let rgb = if depth_scale < 1.0 {
            let src = Image::new(w, h, 3, preview.iter().map(|&v| v as f32).collect())?;
            let small = crate::util::resize_area(&src, sw, sh);
            image::RgbImage::from_raw(
                sw as u32,
                sh as u32,
                small
                    .data
                    .iter()
                    .map(|v| v.round().clamp(0.0, 255.0) as u8)
                    .collect(),
            )
            .context("scaled preview size mismatch")?
        } else {
            rgb
        };
        // image's Catmull-Rom uses the PIL bicubic a=-0.5 reconstruction kernel.
        let rgb = image::imageops::resize(
            &rgb,
            meta.input_width as u32,
            meta.input_height as u32,
            image::imageops::FilterType::CatmullRom,
        );
        let n = meta.input_width * meta.input_height;
        let mut data = vec![0.0f32; n * 3];
        for (i, p) in rgb.pixels().enumerate() {
            for c in 0..3 {
                data[c * n + i] = (p[c] as f32 * meta.rescale_factor - meta.mean[c]) / meta.std[c];
            }
        }
        let tensor =
            ort::value::Tensor::from_array(([1, 3, meta.input_height, meta.input_width], data))?;
        let outputs = self
            .session
            .run(ort::inputs![meta.input_name.as_str()=>tensor])?;
        let output = outputs
            .get(meta.output_name.as_str())
            .context("missing predicted_depth output")?;
        let (shape, values) = output.try_extract_tensor::<f32>()?;
        ensure!(
            shape.len() >= 2 && shape.len() <= 4,
            "depth output must be [H,W], [1,H,W], or [1,1,H,W]"
        );
        ensure!(
            shape[..shape.len() - 2].iter().all(|&n| n == 1),
            "depth output batch/channels must be 1"
        );
        let oh = usize::try_from(shape[shape.len() - 2])?;
        let ow = usize::try_from(shape[shape.len() - 1])?;
        let raw = Image::new(ow, oh, 1, values.to_vec())?;
        let raw = resize_bicubic(&raw, sw, sh);
        let (lo, hi) = bounds(&raw.data);
        ensure!(
            lo.is_finite() && hi.is_finite(),
            "ONNX returned nonfinite depth"
        );
        let calibrated = calibrate_range_map(&raw, meta.is_disparity)?;
        Ok(if sw == w && sh == h {
            calibrated
        } else {
            crate::util::resize(&calibrated, w, h)
        })
    }
}
pub fn infer(
    model: &Path,
    preview: &[u8],
    w: usize,
    h: usize,
    threads: usize,
    provider: &str,
) -> Result<Image> {
    DepthSession::load(model, threads, provider)?.infer(preview, w, h)
}
