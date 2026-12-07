//! Temporal state is advanced in presentation order; interpolation never crosses cuts.
use crate::{Image, attenuation, backscatter, util::reflect};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct ToneStats {
    pub wb_scales: [f32; 3],
    pub bp_y: f32,
    pub p_hi: f32,
}
impl ToneStats {
    pub fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let mix = |a, b| (1.0 - t) * a + t * b;
        Self {
            wb_scales: std::array::from_fn(|c| mix(a.wb_scales[c], b.wb_scales[c])),
            bp_y: mix(a.bp_y, b.bp_y),
            p_hi: mix(a.p_hi, b.p_hi),
        }
    }
}
pub type OpticalParams = (backscatter::Params, attenuation::Params);
pub struct TemporalParamFilter {
    pub alpha: f32,
    pub scene_cut_threshold: f32,
    previous: Option<OpticalParams>,
    thumb: Vec<u8>,
}
impl TemporalParamFilter {
    pub fn new(alpha: f32, scene_cut_threshold: f32) -> Self {
        Self {
            alpha: alpha.clamp(0.01, 1.0),
            scene_cut_threshold,
            previous: None,
            thumb: Vec::new(),
        }
    }
    pub fn reset(&mut self) {
        self.previous = None;
        self.thumb.clear();
    }
    pub fn is_scene_cut(&mut self, frame: &[u8], w: usize, h: usize) -> bool {
        let thumb: Vec<_> = (0..h)
            .step_by(16)
            .flat_map(|y| {
                (0..w)
                    .step_by(16)
                    .flat_map(move |x| frame[3 * (y * w + x)..3 * (y * w + x) + 3].iter().copied())
            })
            .collect();
        let cut = self.thumb.len() == thumb.len()
            && !thumb.is_empty()
            && thumb
                .iter()
                .zip(&self.thumb)
                .map(|(&a, &b)| (a as f32 - b as f32).abs() / 255.0)
                .sum::<f32>()
                / thumb.len() as f32
                >= self.scene_cut_threshold;
        self.thumb = thumb;
        cut
    }
    pub fn interpolate(a: &OpticalParams, b: &OpticalParams, t: f32) -> OpticalParams {
        let t = t.clamp(0.0, 1.0) as f64;
        let mix = |a, b| (1.0 - t) * a + t * b;
        let mut out = *a;
        for c in 0..3 {
            let (x, y) = (&mut out.0[c], &b.0[c]);
            x.b_inf = mix(x.b_inf, y.b_inf);
            x.beta_b = mix(x.beta_b, y.beta_b);
            x.j_prime = mix(x.j_prime, y.j_prime);
            x.beta_d_prime = mix(x.beta_d_prime, y.beta_d_prime);
            x.rmse = mix(x.rmse, y.rmse);
            let (x, y) = (&mut out.1[c], &b.1[c]);
            x.a = mix(x.a, y.a);
            x.b = mix(x.b, y.b);
            x.c = mix(x.c, y.c);
            x.d = mix(x.d, y.d);
            x.rmse = mix(x.rmse, y.rmse);
        }
        out
    }
    pub fn smooth(&mut self, params: OpticalParams, cut: bool) -> OpticalParams {
        let out = match self.previous {
            Some(prev) if !cut => Self::interpolate(&prev, &params, self.alpha),
            _ => params,
        };
        self.previous = Some(out);
        out
    }
}
pub struct ToneTemporalFilter {
    pub alpha: f32,
    previous: Option<ToneStats>,
}
impl ToneTemporalFilter {
    pub fn new(alpha: f32) -> Self {
        Self {
            alpha,
            previous: None,
        }
    }
    pub fn reset(&mut self) {
        self.previous = None;
    }
    pub fn smooth(&mut self, mut stats: ToneStats, cut: bool) -> ToneStats {
        stats.wb_scales = stats.wb_scales.map(|v| v.clamp(0.55, 2.2));
        let out = match self.previous {
            Some(prev) if !cut => ToneStats::interpolate(&prev, &stats, self.alpha),
            _ => stats,
        };
        self.previous = Some(out);
        out
    }
}
pub struct DepthTemporalSmoother {
    pub alpha: f32,
    pub motion_threshold: f32,
    previous: Option<Image>,
    luma: Vec<f32>,
}
impl DepthTemporalSmoother {
    pub fn new(alpha: f32) -> Self {
        Self {
            alpha,
            motion_threshold: 0.08,
            previous: None,
            luma: Vec::new(),
        }
    }
    pub fn reset(&mut self) {
        self.previous = None;
        self.luma.clear();
    }
    pub fn smooth(&mut self, depth: &Image, frame: &[u8], cut: bool) -> Image {
        assert_eq!(frame.len(), depth.w * depth.h * 3);
        let luma: Vec<_> = frame
            .chunks_exact(3)
            .map(|p| (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0)
            .collect();
        let mut out = depth.clone();
        if let Some(prev) = self
            .previous
            .as_ref()
            .filter(|p| !cut && p.same_size(depth))
        {
            let motion: Vec<_> = luma
                .iter()
                .zip(&self.luma)
                .map(|(a, b)| (a - b).abs())
                .collect();
            // OpenCV's 5x5 Gaussian kernel (sigma=0), with reflect101 borders.
            const K: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
            let mut horizontal = vec![0.0; motion.len()];
            horizontal
                .par_chunks_mut(depth.w)
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, v) in row.iter_mut().enumerate() {
                        *v = K
                            .iter()
                            .enumerate()
                            .map(|(dx, k)| {
                                k * motion[y * depth.w
                                    + reflect(x as isize + dx as isize - 2, depth.w, true)]
                            })
                            .sum::<f32>()
                            / 16.0;
                    }
                });
            out.data.par_iter_mut().enumerate().for_each(|(i, z)| {
                let (x, y) = (i % depth.w, i / depth.w);
                let m = K
                    .iter()
                    .enumerate()
                    .map(|(dy, k)| {
                        k * horizontal
                            [reflect(y as isize + dy as isize - 2, depth.h, true) * depth.w + x]
                    })
                    .sum::<f32>()
                    / 16.0;
                let responsive = (self.alpha * 3.0).max(0.85).min(1.0);
                let weight = self.alpha
                    + (responsive - self.alpha) * (m / self.motion_threshold).clamp(0.0, 1.0);
                *z = prev.data[i] + weight * (*z - prev.data[i]);
            });
        }
        self.previous = Some(out.clone());
        self.luma = luma;
        out
    }
}
