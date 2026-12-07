use crate::{
    Image, lm,
    util::{bounds, percentile},
};
use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ChannelParams {
    pub channel: &'static str,
    #[serde(rename = "B_inf")]
    pub b_inf: f64,
    #[serde(rename = "beta_B")]
    pub beta_b: f64,
    #[serde(rename = "J_prime")]
    pub j_prime: f64,
    #[serde(rename = "beta_D_prime")]
    pub beta_d_prime: f64,
    pub rmse: f64,
}
pub type Params = [ChannelParams; 3];
pub type DarkSamples = [(Vec<f32>, Vec<f32>); 3];
pub fn sample_dark_pixels(img: &Image, depth: &Image) -> Result<DarkSamples> {
    ensure!(
        img.c == 3 && depth.c == 1 && img.same_size(depth),
        "RGB/depth shape mismatch"
    );
    let (zmin, zmax) = bounds(&depth.data);
    ensure!(
        zmin.is_finite() && zmax.is_finite(),
        "finite depths required"
    );
    let channels: Vec<_> = (0..3)
        .into_par_iter()
        .map(|c| {
            let mut rng = ChaCha8Rng::seed_from_u64(42 ^ ((c as u64) << 16));
            let mut zs = Vec::new();
            let mut intensities = Vec::new();
            for b in 0..10 {
                let mut ids: Vec<usize> = (0..depth.data.len())
                    .filter(|&i| {
                        let z = depth.data[i];
                        let t = (z - zmin) / (zmax - zmin).max(1e-20);
                        z.is_finite()
                            && z >= 0.0
                            && img.data[3 * i + c].is_finite()
                            && (t * 10.0).floor().min(9.0) as usize == b
                    })
                    .collect();
                if ids.is_empty() {
                    continue;
                }
                ids.sort_unstable_by(|&a, &b| img.data[3 * a + c].total_cmp(&img.data[3 * b + c]));
                ids.truncate(
                    ((ids.len() as f64 * 0.01).ceil() as usize)
                        .max(4)
                        .min(ids.len()),
                );
                if ids.len() > 400 {
                    ids.shuffle(&mut rng);
                    ids.truncate(400);
                }
                let vals: Vec<f32> = ids.iter().map(|&i| img.data[3 * i + c]).collect();
                let lo = percentile(&vals, 10.0) as f32;
                let hi = percentile(&vals, 90.0) as f32;
                for (&i, &v) in ids.iter().zip(&vals) {
                    zs.push(depth.data[i]);
                    intensities.push(if ids.len() >= 4 { v.clamp(lo, hi) } else { v });
                }
            }
            (zs, intensities)
        })
        .collect();
    Ok(channels.try_into().unwrap())
}
pub fn model(z: f64, p: &[f64; 4]) -> f64 {
    p[0] * (1.0 - (-p[1] * z).exp()) + p[2] * (-p[3] * z).exp()
}
pub fn fit_backscatter(samples: &DarkSamples) -> Result<Params> {
    let fitted: Result<Vec<_>> = samples
        .par_iter()
        .enumerate()
        .map(|(c, (zs, is))| {
            let pairs: Vec<_> = zs
                .iter()
                .zip(is)
                .filter(|(z, i)| z.is_finite() && i.is_finite() && **z >= 0.0)
                .map(|(&z, &i)| (z, i.clamp(0.0, 1.0)))
                .collect();
            ensure!(!pairs.is_empty(), "no finite dark samples for channel {c}");
            let z: Vec<f32> = pairs.iter().map(|p| p.0).collect();
            let i: Vec<f32> = pairs.iter().map(|p| p.1).collect();
            let (zmin, zmax) = bounds(&z);
            let imax = percentile(&i, 98.0).max(1e-4);
            let z20 = percentile(&z, 20.0) as f32;
            let z80 = percentile(&z, 80.0) as f32;
            let near: Vec<f32> = pairs.iter().filter(|p| p.0 <= z20).map(|p| p.1).collect();
            let far: Vec<f32> = pairs.iter().filter(|p| p.0 >= z80).map(|p| p.1).collect();
            let lo = [0.0, 0.03, 0.0, 0.0];
            let hi = [
                (percentile(&far, 95.0) * 1.35)
                    .max(imax * 1.25)
                    .max(0.02)
                    .min(1.0),
                5.0,
                (0.5 * percentile(&near, 50.0)).min(0.35 * imax).max(1e-5),
                5.0,
            ];
            let mut bins = Vec::new();
            for b in 0..10 {
                let members: Vec<_> = pairs
                    .iter()
                    .filter(|p| {
                        (((p.0 - zmin) as f64 / (zmax as f64 - zmin as f64 + 1e-8) * 10.0).floor()
                            as usize)
                            == b
                    })
                    .collect();
                if !members.is_empty() {
                    bins.push((
                        percentile(&members.iter().map(|p| p.0).collect::<Vec<_>>(), 50.0),
                        percentile(&members.iter().map(|p| p.1).collect::<Vec<_>>(), 20.0),
                    ));
                }
            }
            let residual = |p: &[f64; 4]| {
                let mut r: Vec<f64> = pairs
                    .iter()
                    .map(|&(z, i)| model(z as f64, p) - i as f64)
                    .collect();
                let weight = (pairs.len() as f64 / bins.len().max(1) as f64).sqrt();
                r.extend(bins.iter().map(|&(z, floor)| {
                    (p[0] * (1.0 - (-p[1] * z).exp()) - floor).max(0.0) * weight
                }));
                r
            };
            let mut best = [0.0, 0.0, percentile(&i, 50.0), 0.0];
            let mut unique = z.clone();
            unique.sort_unstable_by(f32::total_cmp);
            unique.dedup();
            if unique.len() >= 4 && (zmax - zmin) as f64 >= 0.02 * percentile(&z, 50.0).max(0.1) {
                best = (0..12usize)
                    .into_par_iter()
                    .map(|trial| {
                        let mut rng =
                            ChaCha8Rng::seed_from_u64(42 ^ ((c as u64) << 16) ^ trial as u64);
                        let mut start = if trial == 0 {
                            [imax.min(0.5), 0.3, (imax * 0.2).min(0.1), 0.5]
                        } else {
                            [
                                rng.random_range(1e-4..(imax * 2.0 + 0.05).min(1.0)),
                                rng.random_range(0.01..2.5),
                                rng.random_range(0.0..(imax + 0.05).min(1.0)),
                                rng.random_range(0.01..2.5),
                            ]
                        };
                        for j in 0..4 {
                            start[j] = start[j].clamp(lo[j] + 1e-6, hi[j] - 1e-6);
                        }
                        let p = lm::fit(start, lo, hi, 0.01, residual);
                        let r = residual(&p);
                        let l = r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64;
                        (l, trial, p)
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
                    .unwrap()
                    .2;
            }
            let rmse = (pairs
                .iter()
                .map(|&(z, i)| (model(z as f64, &best) - i as f64).powi(2))
                .sum::<f64>()
                / pairs.len() as f64)
                .sqrt();
            Ok(ChannelParams {
                channel: ["R", "G", "B"][c],
                b_inf: best[0],
                beta_b: best[1],
                j_prime: best[2],
                beta_d_prime: best[3],
                rmse,
            })
        })
        .collect();
    Ok(fitted?.try_into().unwrap())
}
pub fn evaluate(depth: &Image, params: &Params) -> Image {
    let mut b = Image::zeros(depth.w, depth.h, 3);
    b.data
        .par_chunks_mut(3)
        .zip(&depth.data)
        .for_each(|(p, &z)| {
            for c in 0..3 {
                p[c] = params[c].b_inf as f32 * (1.0 - (-(params[c].beta_b as f32) * z).exp());
            }
        });
    b
}
pub fn remove_backscatter(img: &Image, depth: &Image, params: &Params) -> (Image, Image) {
    let bc = evaluate(depth, params);
    let mut direct = img.clone();
    direct
        .data
        .par_chunks_mut(3)
        .zip(bc.data.par_chunks(3))
        .for_each(|(p, b)| {
            for v in p.iter_mut() {
                *v = v.max(0.0);
            }
            let scale = (0.88 * p[1] / b[1].max(1e-6))
                .min(0.88 * p[2] / b[2].max(1e-6))
                .min(1.0);
            let coupled = b[1] > 1e-4 && b[2] > 1e-4;
            for c in 0..3 {
                let subtract = if c > 0 && coupled {
                    b[c] * scale
                } else {
                    b[c].min(0.88 * p[c])
                };
                p[c] = (p[c] - subtract).max(1e-4);
            }
        });
    (direct, bc)
}
