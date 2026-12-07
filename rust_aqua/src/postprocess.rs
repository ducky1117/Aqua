use crate::{
    Config, Image,
    attenuation::far_depth_weight,
    illuminant::{coefficients, guided_filter},
    io::linear_to_srgb,
    util::{luma, luminance, percentile, resize, resize_area},
};
use rayon::prelude::*;

fn sample(v: &[f32]) -> Vec<f32> {
    v.iter()
        .step_by((v.len() / 120_000).max(1))
        .copied()
        .collect()
}
fn trimmed(v: &[f32]) -> f32 {
    let lo = percentile(v, 5.0) as f32;
    let hi = percentile(v, 95.0) as f32;
    let values: Vec<_> = v.iter().filter(|&&v| v >= lo && v <= hi).collect();
    (values.iter().map(|&&v| v as f64).sum::<f64>() / values.len().max(1) as f64) as f32
}
pub fn remove_black_point(img: &mut Image, bp: f32) {
    img.data.par_chunks_mut(3).for_each(|p| {
        let y = luminance(p);
        let s = if y > 1e-6 {
            (y - bp).max(0.0) / y.max(1e-6)
        } else {
            0.0
        };
        for v in p {
            *v *= s;
        }
    });
}
pub fn far_chroma_suppress(img: &mut Image, depth: &Image, strength: f32, start: f32) {
    let far = far_depth_weight(depth, start);
    img.data.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
        let y = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
        let delta = (0.713 * (p[0] - y)).max(0.0) * strength * far.data[i];
        p[0] = (p[0] - 1.403 * delta).clamp(0.0, 1.0);
        p[1] = (p[1] + 0.714 * delta).clamp(0.0, 1.0);
    });
}
pub fn blend_bluewater(img: &mut Image, preview: &[u8], mask: &Image, strength: f32) {
    img.data.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
        let w = (strength * mask.data[i]).clamp(0.0, 0.9);
        for c in 0..3 {
            p[c] = (1.0 - w) * p[c] + w * preview[3 * i + c] as f32 / 255.0;
        }
    });
}
fn matrix(img: &mut Image, m: Option<[[f32; 3]; 3]>, weight: f32) {
    if let Some(m) = m.filter(|_| weight > 0.0) {
        let w = weight.clamp(0.0, 1.0);
        img.data.par_chunks_mut(3).for_each(|p| {
            let old = [p[0], p[1], p[2]];
            for c in 0..3 {
                p[c] = ((1.0 - w) * old[c] + w * (0..3).map(|j| m[c][j] * old[j]).sum::<f32>())
                    .max(0.0);
            }
        });
    }
}
pub fn fast_guided_chroma(y: &Image, chroma: &Image, r: usize) -> Image {
    if y.w.max(y.h) <= 640 {
        return guided_filter(y, chroma, r, 1e-5);
    }
    let (w, h) = ((y.w / 2).max(1), (y.h / 2).max(1));
    let (a, b) = coefficients(
        &resize_area(y, w, h),
        &resize_area(chroma, w, h),
        (r / 2).max(1),
        1e-5,
        false,
    );
    let a = resize(&a, y.w, y.h);
    let b = resize(&b, y.w, y.h);
    let mut out = chroma.clone();
    out.data.par_chunks_mut(2).enumerate().for_each(|(i, p)| {
        for c in 0..2 {
            p[c] = a.data[2 * i + c] * y.data[i] + b.data[2 * i + c];
        }
    });
    out
}
pub fn chroma_denoise(rgb: &mut [u8], w: usize, h: usize, strength: f32) {
    if strength <= 0.0 {
        return;
    }
    let src: Vec<f32> = rgb.iter().map(|&v| v as f32 / 255.0).collect();
    let mut y = Image::zeros(w, h, 1);
    let mut chroma = Image::zeros(w, h, 2);
    for i in 0..w * h {
        let p = &src[3 * i..3 * i + 3];
        let yy = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
        y.data[i] = yy;
        chroma.data[2 * i] = 0.713 * (p[0] - yy) + 0.5;
        chroma.data[2 * i + 1] = 0.564 * (p[2] - yy) + 0.5;
    }
    let clean = fast_guided_chroma(&y, &chroma, (strength.round_ties_even() as usize).max(1));
    let blend = (strength / 6.0).clamp(0.0, 1.0);
    rgb.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
        let cr = chroma.data[2 * i] + blend * (clean.data[2 * i] - chroma.data[2 * i]) - 0.5;
        let cb =
            chroma.data[2 * i + 1] + blend * (clean.data[2 * i + 1] - chroma.data[2 * i + 1]) - 0.5;
        let yy = y.data[i];
        let out = [
            yy + 1.403 * cr,
            yy - 0.714 * cr - 0.344 * cb,
            yy + 1.773 * cb,
        ];
        for c in 0..3 {
            p[c] = (out[c] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
    });
}
pub use crate::temporal::ToneStats;
/// Subject-aware video tone anchors, estimated in linear light.
pub fn estimate_tone_stats(recovered: &Image, mask: &Image) -> ToneStats {
    let mut img = recovered.clone();
    img.data.iter_mut().for_each(|v| *v = v.max(0.0));
    let subjects: Vec<bool> = sample(&mask.data).iter().map(|&v| v < 0.5).collect();
    let use_subject =
        subjects.iter().filter(|&&v| v).count() as f32 >= 0.15 * subjects.len() as f32;
    let selected = |v: &[f32]| -> Vec<f32> {
        sample(v)
            .into_iter()
            .zip(&subjects)
            .filter_map(|(v, &keep)| (!use_subject || keep).then_some(v))
            .collect()
    };
    let means: [f32; 3] = std::array::from_fn(|c| trimmed(&selected(&img.channel(c))).max(1e-6));
    let target = means.iter().sum::<f32>() / 3.0;
    let scales = means.map(|v| (target / v).clamp(0.55, 2.2));
    img.data.chunks_exact_mut(3).for_each(|p| {
        for c in 0..3 {
            p[c] *= scales[c];
        }
    });
    let mut lum = luma(&img);
    let bp = percentile(&selected(&lum.data), 0.5) as f32 * 0.85;
    lum.data.iter_mut().for_each(|v| *v = (*v - bp).max(0.0));
    ToneStats {
        wb_scales: scales,
        bp_y: bp,
        p_hi: (percentile(&sample(&lum.data), 99.0) as f32).max(1e-5),
    }
}
pub fn photo_finish(
    recovered: &Image,
    depth: &Image,
    mask: &Image,
    preview: &[u8],
    camera: Option<[[f32; 3]; 3]>,
    cfg: &Config,
) -> Vec<u8> {
    photo_finish_with_tone(recovered, depth, mask, preview, camera, cfg, None)
}
pub fn photo_finish_with_tone(
    recovered: &Image,
    depth: &Image,
    mask: &Image,
    preview: &[u8],
    camera: Option<[[f32; 3]; 3]>,
    cfg: &Config,
    tone_stats: Option<&ToneStats>,
) -> Vec<u8> {
    let mut img = recovered.clone();
    for v in &mut img.data {
        *v = v.max(0.0);
    }
    if let Some(ts) = tone_stats {
        img.data.par_chunks_mut(3).for_each(|p| {
            for c in 0..3 {
                p[c] *= ts.wb_scales[c];
            }
        });
        matrix(&mut img, camera, cfg.camera_matrix_weight);
        if ts.bp_y > 0.0 {
            remove_black_point(&mut img, ts.bp_y);
        }
        img.data
            .par_iter_mut()
            .for_each(|v| *v *= 0.88 / ts.p_hi.max(1e-5));
    } else {
        let water = sample(&mask.data);
        let subjects: Vec<bool> = water.iter().map(|&v| v < 0.5).collect();
        let use_subject =
            subjects.iter().filter(|&&v| v).count() as f64 >= 0.15 * subjects.len() as f64;
        let subject_sample = |v: &[f32]| {
            let s = sample(v);
            if use_subject {
                s.into_iter()
                    .zip(&subjects)
                    .filter_map(|(v, &keep)| keep.then_some(v))
                    .collect()
            } else {
                s
            }
        };
        match cfg.wb_mode.as_str() {
            "gray_world" => {
                let means: [f32; 3] =
                    std::array::from_fn(|c| trimmed(&subject_sample(&img.channel(c))).max(1e-6));
                let target = means.iter().sum::<f32>() / 3.0;
                let scales = means.map(|v| (target / v).clamp(0.25, 4.0));
                img.data.par_chunks_mut(3).for_each(|p| {
                    for c in 0..3 {
                        p[c] *= scales[c];
                    }
                });
                matrix(&mut img, camera, cfg.camera_matrix_weight);
                let lum = luma(&img);
                let bp = percentile(&subject_sample(&lum.data), 0.5) as f32 * 0.85;
                if bp > 0.0 {
                    remove_black_point(&mut img, bp);
                }
                let hi = percentile(&sample(&luma(&img).data), 99.0).max(1e-5) as f32;
                img.data.par_iter_mut().for_each(|v| *v *= 0.88 / hi);
            }
            "percentile" => {
                for c in 0..3 {
                    let s = sample(&img.channel(c));
                    let lo = percentile(&s, 0.5) as f32;
                    let hi = percentile(&s, 99.5) as f32;
                    let span = (hi - lo).max(1e-5);
                    for p in img.data.chunks_mut(3) {
                        p[c] = ((p[c] - lo) / span).max(0.0);
                    }
                }
                matrix(&mut img, camera, cfg.camera_matrix_weight);
            }
            _ => {
                matrix(&mut img, camera, cfg.camera_matrix_weight);
                let hi = percentile(&sample(&img.data), 99.5).max(1e-5) as f32;
                for v in &mut img.data {
                    *v /= hi;
                }
            }
        }
    }
    img.data.par_iter_mut().for_each(|v| {
        let x = v.max(0.0);
        let rolled = if x > 0.95 {
            0.95 + 0.05 * (x - 0.95) / (x - 0.95 + 0.05)
        } else {
            x
        };
        *v = linear_to_srgb(rolled);
    });
    if cfg.contrast_strength > 0.0 {
        img.data.par_chunks_mut(3).for_each(|p| {
            let y = luminance(p);
            let x = y.clamp(0.0, 1.0);
            let yy = x + 1.8 * cfg.contrast_strength * x * (1.0 - x) * (x - 0.5);
            for v in p {
                *v = (*v * yy / y.max(1e-5)).clamp(0.0, 1.0);
            }
        });
    }
    if cfg.far_desat_strength > 0.0 {
        far_chroma_suppress(
            &mut img,
            depth,
            cfg.far_desat_strength,
            cfg.far_desat_start_frac,
        );
    }
    if cfg.bluewater_protect > 0.0 {
        blend_bluewater(&mut img, preview, mask, cfg.bluewater_protect);
    }
    let mut rgb: Vec<u8> = img
        .data
        .par_iter()
        .map(|v| (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8)
        .collect();
    chroma_denoise(&mut rgb, img.w, img.h, cfg.chroma_denoise_strength);
    rgb
}
