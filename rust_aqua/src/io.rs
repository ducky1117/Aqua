use crate::{Image, util::percentile};
use anyhow::{Context, Result, bail};
use nalgebra::Matrix3;
use rawler::{
    imgop::develop::{Intermediate, ProcessingStep, RawDevelop},
    imgop::xyz::Illuminant,
};
use rayon::prelude::*;
use std::path::Path;

pub fn srgb_to_linear(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
pub fn linear_to_srgb(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.max(1e-12).powf(1.0 / 2.4) - 0.055
    }
}
pub struct Loaded {
    pub linear: Image,
    pub preview: Vec<u8>,
    pub camera_matrix: Option<[[f32; 3]; 3]>,
}
pub fn camera_to_srgb(xyz_to_cam: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let a = Matrix3::from_row_slice(xyz_to_cam.as_flattened());
    if a.determinant().abs() < 1e-8 {
        return None;
    }
    let xyz = Matrix3::from_row_slice(&[
        3.2404542, -1.5371385, -0.4985314, -0.969266, 1.8760108, 0.041556, 0.0556434, -0.2040259,
        1.0572252,
    ]);
    let m = xyz * a.try_inverse()?;
    let mut out = [[0.0; 3]; 3];
    for c in 0..3 {
        let sum = (0..3).map(|j| m[(c, j)]).sum::<f32>();
        if sum.abs() < 1e-6 {
            return None;
        }
        for j in 0..3 {
            out[c][j] = m[(c, j)] / sum;
        }
    }
    Some(out)
}
pub fn load_preview(path: &Path) -> Result<(usize, usize, Vec<u8>)> {
    let mut decoder = image::ImageReader::open(path)?
        .with_guessed_format()?
        .into_decoder()?;
    use image::ImageDecoder;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = image::DynamicImage::from_decoder(decoder)?;
    img.apply_orientation(orientation);
    let rgb = img.to_rgb8();
    Ok((rgb.width() as usize, rgb.height() as usize, rgb.into_raw()))
}
pub fn load(path: &Path) -> Result<Loaded> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if [
        "orf", "dng", "cr2", "cr3", "nef", "arw", "rw2", "raf", "pef", "srw",
    ]
    .contains(&ext.as_str())
    {
        return load_raw(path);
    }
    let (w, h, preview) = load_preview(path)?;
    let linear = Image::new(
        w,
        h,
        3,
        preview
            .par_iter()
            .map(|&v| srgb_to_linear(v as f32 / 255.0))
            .collect(),
    )?;
    Ok(Loaded {
        linear,
        preview,
        camera_matrix: None,
    })
}
fn orient(src: &Image, flips: (bool, bool, bool)) -> Image {
    let (transpose, hflip, vflip) = flips;
    let (w, h) = if transpose {
        (src.h, src.w)
    } else {
        (src.w, src.h)
    };
    let mut out = Image::zeros(w, h, 3);
    for y in 0..src.h {
        for x in 0..src.w {
            let xx = if hflip { src.w - 1 - x } else { x };
            let yy = if vflip { src.h - 1 - y } else { y };
            let (dx, dy) = if transpose { (yy, xx) } else { (xx, yy) };
            out.data[(dy * w + dx) * 3..(dy * w + dx + 1) * 3]
                .copy_from_slice(&src.data[(y * src.w + x) * 3..(y * src.w + x + 1) * 3]);
        }
    }
    out
}
fn load_raw(path: &Path) -> Result<Loaded> {
    let raw =
        rawler::decode_file(path).with_context(|| format!("decode RAW {}", path.display()))?;
    let mut xyz = [raw.xyz_to_cam[0], raw.xyz_to_cam[1], raw.xyz_to_cam[2]];
    // rawler 0.8 camera tables prefer ColorMatrix over the legacy field.
    if Matrix3::from_row_slice(xyz.as_flattened())
        .determinant()
        .abs()
        < 1e-8
    {
        if let Some((_, m)) = raw.color_matrix_find_first([
            Illuminant::D65,
            Illuminant::A,
            Illuminant::D50,
            Illuminant::Daylight,
        ]) {
            if m.len() >= 9 {
                for c in 0..3 {
                    xyz[c].copy_from_slice(&m[3 * c..3 * c + 3]);
                }
            }
        }
    }
    let camera_matrix = camera_to_srgb(xyz);
    let develop = RawDevelop::new_with(&[
        ProcessingStep::Rescale,
        ProcessingStep::Demosaic,
        ProcessingStep::CropActiveArea,
    ]);
    let pixels = match develop.develop_intermediate(&raw)? {
        Intermediate::ThreeColor(p) => p,
        _ => bail!("RAW must demosaic to three camera channels"),
    };
    let mut linear = Image::new(pixels.width, pixels.height, 3, pixels.into_flatten())?;
    // Quantize like rawpy's 16-bit linear output; unity WB, no gamma or auto-bright.
    linear
        .data
        .par_iter_mut()
        .for_each(|v| *v = (v.clamp(0.0, 1.0) * 65535.0).round() / 65535.0);
    linear = orient(&linear, raw.orientation.to_flips());
    let mut preview_linear = linear.clone();
    let mut wb = [1.0; 3];
    let green = raw.wb_coeffs[1];
    if green.is_finite() && green > 0.0 {
        for (c, v) in wb.iter_mut().enumerate() {
            let coeff = raw.wb_coeffs[c] / green;
            if coeff.is_finite() && coeff > 0.0 {
                *v = coeff;
            }
        }
    }
    preview_linear.data.par_chunks_mut(3).for_each(|p| {
        let balanced = [p[0] * wb[0], p[1] * wb[1], p[2] * wb[2]];
        for c in 0..3 {
            p[c] = if let Some(m) = camera_matrix {
                (0..3).map(|j| m[c][j] * balanced[j]).sum::<f32>().max(0.0)
            } else {
                balanced[c]
            };
        }
    });
    // Approximate LibRaw auto-bright with a robust global white anchor.
    let white = percentile(&preview_linear.data, 99.0).max(1e-5) as f32;
    let preview = preview_linear
        .data
        .par_iter()
        .map(|v| (linear_to_srgb(v / white) * 255.0 + 0.5).clamp(0.0, 255.0) as u8)
        .collect();
    Ok(Loaded {
        linear,
        preview,
        camera_matrix,
    })
}
pub fn save(path: &Path, w: usize, h: usize, rgb: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    image::save_buffer(path, rgb, w as u32, h as u32, image::ColorType::Rgb8)
        .with_context(|| format!("save {}", path.display()))
}
