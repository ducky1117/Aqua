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
pub fn infer(
    model: &Path,
    preview: &[u8],
    w: usize,
    h: usize,
    threads: usize,
    provider: &str,
) -> Result<Image> {
    let meta = read_meta(model)?;
    let rgb = image::RgbImage::from_raw(w as u32, h as u32, preview.to_vec())
        .context("preview size mismatch")?;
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
    let env = ort::init().build()?;
    let builder = ort::session::Session::builder(&env)?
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
    let mut session = builder.commit_from_file(model)?;
    let tensor =
        ort::value::Tensor::from_array(([1, 3, meta.input_height, meta.input_width], data))?;
    let outputs = session.run(ort::inputs![meta.input_name.as_str()=>tensor])?;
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
    let raw = resize_bicubic(&raw, w, h);
    let (lo, hi) = bounds(&raw.data);
    ensure!(
        lo.is_finite() && hi.is_finite(),
        "ONNX returned nonfinite depth"
    );
    calibrate_range_map(&raw, meta.is_disparity)
}
