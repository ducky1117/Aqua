//! Photo tone estimation over the engine's exact sample positions. Selection
//! replaces full sorting for percentiles; supplied tone anchors avoid repeatedly
//! allocating full-resolution channel/luminance arrays during slider renders.
use rust_aqua::{
    Config, Image,
    postprocess::{self, ToneStats},
    util::luminance,
};

fn percentile(values: &[f32], pct: f64) -> f32 {
    let mut values: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if values.is_empty() {
        return 0.;
    }
    let x = pct.clamp(0., 100.) * (values.len() - 1) as f64 / 100.;
    let lo = x.floor() as usize;
    let hi = x.ceil() as usize;
    let a = *values.select_nth_unstable_by(lo, f32::total_cmp).1;
    let b = if hi == lo {
        a
    } else {
        *values.select_nth_unstable_by(hi, f32::total_cmp).1
    };
    (a as f64 + (b as f64 - a as f64) * (x - lo as f64)) as f32
}
fn trimmed(v: &[f32]) -> f32 {
    let lo = percentile(v, 5.);
    let hi = percentile(v, 95.);
    let mut total = 0.;
    let mut count = 0;
    for &x in v {
        if x >= lo && x <= hi {
            total += x as f64;
            count += 1;
        }
    }
    (total / count.max(1) as f64) as f32
}
pub fn photo_finish(
    recovered: &Image,
    depth: &Image,
    mask: &Image,
    preview: &[u8],
    camera: Option<[[f32; 3]; 3]>,
    cfg: &Config,
) -> Vec<u8> {
    if cfg.wb_mode != "gray_world" {
        return postprocess::photo_finish(recovered, depth, mask, preview, camera, cfg);
    }
    let step = (mask.data.len() / 120_000).max(1);
    let subjects: Vec<bool> = mask.data.iter().step_by(step).map(|&x| x < 0.5).collect();
    let use_subject =
        subjects.iter().filter(|&&v| v).count() as f64 >= 0.15 * subjects.len() as f64;
    let mut samples: Vec<[f32; 3]> = recovered
        .data
        .chunks_exact(3)
        .step_by(step)
        .map(|p| [p[0].max(0.), p[1].max(0.), p[2].max(0.)])
        .collect();
    let means: [f32; 3] = std::array::from_fn(|c| {
        let v: Vec<f32> = samples
            .iter()
            .zip(&subjects)
            .filter_map(|(p, &keep)| (!use_subject || keep).then_some(p[c]))
            .collect();
        trimmed(&v).max(1e-6)
    });
    let target = means.iter().sum::<f32>() / 3.;
    let scales = means.map(|m| (target / m).clamp(0.25, 4.));
    for p in &mut samples {
        for c in 0..3 {
            p[c] *= scales[c];
        }
        if let Some(m) = camera.filter(|_| cfg.camera_matrix_weight > 0.) {
            let old = *p;
            let weight = cfg.camera_matrix_weight.clamp(0., 1.);
            for c in 0..3 {
                p[c] = ((1. - weight) * old[c]
                    + weight * (0..3).map(|j| m[c][j] * old[j]).sum::<f32>())
                .max(0.);
            }
        }
    }
    let subject_lum: Vec<f32> = samples
        .iter()
        .zip(&subjects)
        .filter_map(|(p, &keep)| (!use_subject || keep).then_some(luminance(p)))
        .collect();
    let bp = percentile(&subject_lum, 0.5) * 0.85;
    if bp > 0. {
        for p in &mut samples {
            let y = luminance(p);
            let s = if y > 1e-6 {
                (y - bp).max(0.) / y.max(1e-6)
            } else {
                0.
            };
            for v in p {
                *v *= s;
            }
        }
    }
    let lum: Vec<f32> = samples.iter().map(|p| luminance(p)).collect();
    let tone = ToneStats {
        wb_scales: scales,
        bp_y: bp,
        p_hi: percentile(&lum, 99.).max(1e-5),
    };
    postprocess::photo_finish_with_tone(recovered, depth, mask, preview, camera, cfg, Some(&tone))
}
