use crate::{
    Image,
    util::{bounds, box_filter, resize, resize_area},
};
use rayon::prelude::*;

/// Linear guided filter; default border is OpenCV BORDER_REFLECT_101.
pub fn guided_filter(guide: &Image, src: &Image, radius: usize, eps: f32) -> Image {
    let (a, b) = coefficients(guide, src, radius, eps, true);
    let mut out = src.clone();
    out.data
        .par_chunks_mut(src.c)
        .enumerate()
        .for_each(|(i, p)| {
            for (c, v) in p.iter_mut().enumerate() {
                *v = a.data[i * src.c + c] * guide.data[i] + b.data[i * src.c + c];
            }
        });
    out
}
pub(crate) fn coefficients(
    guide: &Image,
    src: &Image,
    r: usize,
    eps: f32,
    border: bool,
) -> (Image, Image) {
    let mi = box_filter(guide, r, border);
    let mut ii = guide.clone();
    for x in &mut ii.data {
        *x *= *x;
    }
    let corr = box_filter(&ii, r, border);
    let mp = box_filter(src, r, border);
    let mut ip = src.clone();
    ip.data
        .par_chunks_mut(src.c)
        .enumerate()
        .for_each(|(i, p)| {
            for v in p {
                *v *= guide.data[i];
            }
        });
    let cip = box_filter(&ip, r, border);
    let mut a = src.clone();
    let mut b = src.clone();
    a.data
        .par_chunks_mut(src.c)
        .zip(b.data.par_chunks_mut(src.c))
        .enumerate()
        .for_each(|(i, (aa, bb))| {
            let var = (corr.data[i] - mi.data[i] * mi.data[i]).max(if border {
                f32::NEG_INFINITY
            } else {
                0.0
            });
            for c in 0..src.c {
                aa[c] =
                    (cip.data[i * src.c + c] - mi.data[i] * mp.data[i * src.c + c]) / (var + eps);
                bb[c] = mp.data[i * src.c + c] - aa[c] * mi.data[i];
            }
        });
    (box_filter(&a, r, border), box_filter(&b, r, border))
}
pub fn estimate_illuminant(direct: &Image, depth: &Image) -> Image {
    estimate_with(direct, depth, 400, 0.25)
}
pub fn estimate_with(direct: &Image, depth: &Image, iters: usize, scale: f32) -> Image {
    let scale = scale.clamp(0.05, 1.0);
    let (d, z) = if scale < 1.0 {
        let w = ((direct.w as f32 * scale).round_ties_even() as usize).max(32);
        let h = ((direct.h as f32 * scale).round_ties_even() as usize).max(32);
        (resize_area(direct, w, h), resize_area(depth, w, h))
    } else {
        (direct.clone(), depth.clone())
    };
    let (lo, hi) = bounds(&z.data);
    let threshold = 0.05 * (hi - lo).max(1e-3);
    let neighbors: Vec<Vec<usize>> = (0..z.w * z.h)
        .map(|i| {
            let x = i % z.w;
            let y = i / z.w;
            let mut ns = Vec::with_capacity(4);
            for n in [
                if y > 0 { Some(i - z.w) } else { None },
                if y + 1 < z.h { Some(i + z.w) } else { None },
                if x > 0 { Some(i - 1) } else { None },
                if x + 1 < z.w { Some(i + 1) } else { None },
            ]
            .into_iter()
            .flatten()
            {
                if (z.data[i] - z.data[n]).abs() <= threshold {
                    ns.push(n);
                }
            }
            ns
        })
        .collect();
    let mut a = d.clone();
    let mut next = d.clone();
    for _ in 0..iters {
        next.data.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
            let ns = &neighbors[i];
            for c in 0..3 {
                p[c] = if ns.is_empty() {
                    a.data[3 * i + c]
                } else {
                    0.08 * d.data[3 * i + c]
                        + 0.92 * ns.iter().map(|&n| a.data[3 * n + c]).sum::<f32>()
                            / ns.len() as f32
                };
            }
        });
        std::mem::swap(&mut a, &mut next);
    }
    for v in &mut a.data {
        *v *= 2.0;
    }
    let mut out = if scale < 1.0 {
        let up = resize(&a, direct.w, direct.h);
        let mut zn = depth.clone();
        let (lo, hi) = bounds(&zn.data);
        for v in &mut zn.data {
            *v = (*v - lo) / (hi - lo).max(1e-6);
        }
        guided_filter(&zn, &up, 16, 1e-3)
    } else {
        a
    };
    for v in &mut out.data {
        *v = v.clamp(1e-5, 1.0);
    }
    out
}
