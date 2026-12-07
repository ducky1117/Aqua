use crate::{
    Config, Image,
    illuminant::guided_filter,
    lm,
    util::{bounds, box_filter, luma, percentile, resize, resize_area, smooth},
};
use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ChannelParams {
    pub channel: &'static str,
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub rmse: f64,
}
pub type Params = [ChannelParams; 3];
pub fn model(z: f64, p: &[f64; 4]) -> f64 {
    p[0] * (p[1] * z).exp() + p[2] * (p[3] * z).exp()
}
pub fn far_depth_weight(depth: &Image, start: f32) -> Image {
    let (lo, hi) = bounds(&depth.data);
    let mut out = depth.clone();
    out.data.par_iter_mut().for_each(|v| {
        *v = if hi - lo <= 1e-6 {
            0.0
        } else {
            smooth(
                ((*v - lo) / (hi - lo) - start.clamp(0.0, 1.0))
                    / (1.0 - start.clamp(0.0, 1.0)).max(1e-6),
            )
        }
    });
    out
}
pub fn fit_attenuation(illum: &Image, depth: &Image) -> Result<Params> {
    ensure!(
        illum.c == 3 && depth.c == 1 && illum.same_size(depth),
        "illuminant/depth shape mismatch"
    );
    let valid: Vec<usize> = (0..depth.data.len())
        .filter(|&i| {
            depth.data[i].is_finite() && illum.data[3 * i..3 * i + 3].iter().all(|v| v.is_finite())
        })
        .collect();
    ensure!(!valid.is_empty(), "finite attenuation samples required");
    let z: Vec<f32> = valid.iter().map(|&i| depth.data[i].max(0.1)).collect();
    let (loz, hiz) = bounds(&z);
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut ids = Vec::new();
    for b in 0..20 {
        let mut bin: Vec<usize> = (0..z.len())
            .filter(|&i| {
                (((z[i] - loz) / (hiz - loz).max(1e-20) * 20.0)
                    .floor()
                    .min(19.0) as usize)
                    == b
            })
            .collect();
        if bin.len() > 2000 {
            bin.shuffle(&mut rng);
            bin.truncate(2000);
        }
        ids.extend(bin);
    }
    let mut unique: Vec<f32> = ids.iter().map(|&i| z[i]).collect();
    unique.sort_unstable_by(f32::total_cmp);
    unique.dedup();
    let degenerate =
        unique.len() < 4 || ((hiz - loz) as f64) < 0.02 * percentile(&z, 50.0).max(0.1);
    let fitted: Vec<_> = (0..3usize)
        .into_par_iter()
        .map(|c| {
            let exposure: Vec<f32> = valid.iter().map(|&i| illum.data[3 * i + c]).collect();
            let reference = percentile(&exposure, 98.0).max(1e-4);
            let ys: Vec<f64> = ids
                .iter()
                .map(|&i| {
                    (-(exposure[i] as f64 / reference).clamp(1e-4, 1.0).ln() / z[i] as f64)
                        .clamp(0.0, 6.0)
                })
                .collect();
            let med = percentile(&ys.iter().map(|&v| v as f32).collect::<Vec<_>>(), 50.0);
            let residual = |p: &[f64; 4]| {
                ids.iter()
                    .zip(&ys)
                    .map(|(&i, &y)| model(z[i] as f64, p) - y)
                    .collect::<Vec<_>>()
            };
            let mut best = [med, 0.0, 0.0, 0.0];
            let mut loss = f64::INFINITY;
            if !degenerate {
                let winner = (0..8usize)
                    .into_par_iter()
                    .map(|trial| {
                        let mut rng =
                            ChaCha8Rng::seed_from_u64(42 ^ ((c as u64) << 16) ^ trial as u64);
                        let mut start = if trial == 0 {
                            [med * 0.7, -0.3, med * 0.3, -0.05]
                        } else {
                            [
                                rng.random_range(0.01..2.5),
                                rng.random_range(-2.0..-0.01),
                                rng.random_range(0.01..1.5),
                                rng.random_range(-1.0..-0.001),
                            ]
                        };
                        let lo = [0.0, -5.0, 0.0, -5.0];
                        let hi = [5.0, 0.0, 5.0, 0.0];
                        for j in 0..4 {
                            start[j] = start[j].clamp(lo[j] + 1e-5, hi[j] - 1e-5);
                        }
                        let p = lm::fit(start, lo, hi, 0.1, residual);
                        let r = residual(&p);
                        let l = r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64;
                        (l, trial, p)
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
                    .unwrap();
                loss = winner.0;
                best = winner.2;
            }
            if !loss.is_finite() {
                let r = residual(&best);
                loss = r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64;
            }
            ChannelParams {
                channel: ["R", "G", "B"][c],
                a: best[0],
                b: best[1],
                c: best[2],
                d: best[3],
                rmse: loss.sqrt(),
            }
        })
        .collect();
    Ok(fitted.try_into().unwrap())
}
pub fn evaluate_attenuation(z: f32, p: &ChannelParams) -> f32 {
    p.a as f32 * (p.b as f32 * z).exp() + p.c as f32 * (p.d as f32 * z).exp()
}
/// Returns recovered image and the reference's pre-shoulder gain cap fractions.
pub fn recover_scene(
    direct: &Image,
    depth: &Image,
    params: &Params,
    original: &Image,
    cfg: &Config,
) -> (Image, [f64; 3]) {
    recover_impl(direct, depth, params, original, cfg, false)
}
/// Apply the video's pointwise minimum envelope R >= G >= B, also after interpolation.
pub fn recover_scene_video(
    direct: &Image,
    depth: &Image,
    params: &Params,
    original: &Image,
    cfg: &Config,
) -> Image {
    recover_impl(direct, depth, params, original, cfg, true).0
}
pub fn video_beta(z: f32, params: &Params) -> [f32; 3] {
    let r = evaluate_attenuation(z, &params[0]);
    let g = evaluate_attenuation(z, &params[1]).min(r);
    [r, g, evaluate_attenuation(z, &params[2]).min(g)]
}
fn recover_impl(
    direct: &Image,
    depth: &Image,
    params: &Params,
    original: &Image,
    cfg: &Config,
    video: bool,
) -> (Image, [f64; 3]) {
    let cap = cfg.z_clip.or_else(|| {
        cfg.auto_z_clip
            .then(|| percentile(&depth.data, 95.0) as f32)
    });
    let far = far_depth_weight(depth, cfg.far_desat_start_frac);
    let mut out = direct.clone();
    out.data.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
        let z = cap.map_or(depth.data[i], |c| depth.data[i].min(c));
        let mut gain = [1.0; 3];
        if cfg.max_gain > 1.0 {
            let knee = (0.75 * cfg.max_gain).max(1.0);
            let headroom = (cfg.max_gain - knee).max(1e-6);
            let beta = if video {
                video_beta(z, params)
            } else {
                std::array::from_fn(|c| evaluate_attenuation(z, &params[c]))
            };
            for c in 0..3 {
                let raw = (beta[c] * z).clamp(0.0, 15.0).exp();
                gain[c] = if raw > knee {
                    knee + headroom * ((raw - knee) / headroom).tanh()
                } else {
                    raw
                };
            }
            let ratio = p[0] / p[1].max(p[2]).max(1e-5);
            let noise = smooth(
                ((0.008 - p[0]) / 0.008).clamp(0.0, 1.0) * ((0.12 - ratio) / 0.12).clamp(0.0, 1.0),
            );
            let red_log = gain[0].ln();
            let mean_log = (red_log + gain[1].ln() + gain[2].ln()) / 3.0;
            gain[0] *= (-noise * (red_log - mean_log).max(0.0)).exp();
            if cfg.bluewater_protect > 0.0 {
                let orig = &original.data[3 * i..3 * i + 3];
                let ratio = orig[0].max(0.0) / orig[1].max(orig[2]).max(1e-5);
                let weight = cfg.bluewater_protect * far.data[i] * smooth((0.35 - ratio) / 0.30);
                let target = gain[1].min(gain[2]).min(gain[0].max(1.0).sqrt());
                gain[0] -= weight * (gain[0] - target).max(0.0);
                gain[1] -= 0.5 * weight * (gain[1] - gain[2]).max(0.0);
            }
            if cfg.near_preserve_z > 0.0 {
                let t = smooth(depth.data[i] / cfg.near_preserve_z);
                for g in &mut gain {
                    *g = 1.0 + (*g - 1.0) * t;
                }
            }
        }
        for c in 0..3 {
            p[c] = ((1.0 - cfg.strength) * original.data[3 * i + c]
                + cfg.strength * p[c] * gain[c])
                .max(0.0);
        }
    });
    let mut counts = [0usize; 3];
    // Video does not publish per-frame gain-cap diagnostics. Avoid a second
    // full-frame exponential pass after recovery on its hot path.
    if video {
        return (out, [0.0; 3]);
    }
    for &depth in &depth.data {
        let z = cap.map_or(depth, |c| depth.min(c));
        for c in 0..3 {
            if (evaluate_attenuation(z, &params[c]) * z)
                .clamp(0.0, 15.0)
                .exp()
                > 0.95 * cfg.max_gain
            {
                counts[c] += 1;
            }
        }
    }
    (out, counts.map(|n| n as f64 / depth.data.len() as f64))
}
pub fn compute_open_water_mask(
    original: &Image,
    direct: &Image,
    depth: &Image,
    start: f32,
    guide: &Image,
) -> Image {
    let start = (start - 0.25).max(0.35);
    let far = far_depth_weight(depth, start);
    if depth.w.max(depth.h) >= 1280 {
        let (w, h) = ((depth.w / 2).max(1), (depth.h / 2).max(1));
        // Pass the original start fraction to preserve recursive semantics.
        let small = compute_open_water_mask(
            &resize_area(original, w, h),
            &resize_area(direct, w, h),
            &resize_area(depth, w, h),
            start + 0.25,
            &resize_area(guide, w, h),
        );
        let mut mask = resize(&small, depth.w, depth.h);
        for (m, f) in mask.data.iter_mut().zip(&far.data) {
            *m = m.min(*f);
        }
        return mask;
    }
    let lum = luma(guide);
    let mean = box_filter(&lum, 7, false);
    let mut mask = Image::zeros(depth.w, depth.h, 1);
    mask.data.par_iter_mut().enumerate().for_each(|(i, m)| {
        let o = &original.data[3 * i..3 * i + 3];
        let d = &direct.data[3 * i..3 * i + 3];
        let ratio = o[0].max(0.0) / o[1].max(o[2]).max(1e-5);
        let low = smooth((0.35 - ratio) / 0.30);
        let dom = smooth(
            ((1.0 - (d[1].max(0.0) + d[2].max(0.0)) / (o[1].max(0.0) + o[2].max(0.0)).max(1e-5))
                .clamp(0.0, 1.0)
                - 0.30)
                / 0.40,
        );
        let texture = (lum.data[i] - mean.data[i]).abs();
        let cool = ((0.55 - ratio) / 0.20).clamp(0.0, 1.0);
        let flat = ((0.035 - texture) / 0.020).clamp(0.0, 1.0);
        *m = (far.data[i] * low * dom).max(far.data[i] * cool * flat);
    });
    let mut refined = guided_filter(&lum, &mask, 4, 1e-5);
    for (r, m) in refined.data.iter_mut().zip(&mask.data) {
        *r = r.min(*m).clamp(0.0, 1.0);
    }
    refined
}
