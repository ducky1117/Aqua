use crate::Image;
use rayon::prelude::*;

pub fn percentile(v: &[f32], pct: f64) -> f64 {
    let mut a: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if a.is_empty() {
        return 0.0;
    }
    a.sort_unstable_by(f32::total_cmp);
    let x = pct.clamp(0.0, 100.0) * (a.len() - 1) as f64 / 100.0;
    let i = x.floor() as usize;
    a[i] as f64 + (a[x.ceil() as usize] as f64 - a[i] as f64) * (x - i as f64)
}
pub fn bounds(v: &[f32]) -> (f32, f32) {
    v.iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        })
}
pub fn smooth(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
pub fn luminance(p: &[f32]) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}
pub fn luma(img: &Image) -> Image {
    Image::new(
        img.w,
        img.h,
        1,
        img.data.par_chunks_exact(3).map(luminance).collect(),
    )
    .unwrap()
}
/// OpenCV INTER_LINEAR (half-pixel centers, replicated boundaries).
pub fn resize(src: &Image, w: usize, h: usize) -> Image {
    if w == src.w && h == src.h {
        return src.clone();
    }
    let mut dst = Image::zeros(w, h, src.c);
    dst.data
        .par_chunks_mut(w * src.c)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = ((y as f64 + 0.5) * src.h as f64 / h as f64 - 0.5).max(0.0);
            let y0 = (fy.floor() as usize).min(src.h - 1);
            let y1 = (y0 + 1).min(src.h - 1);
            let ty = (fy - y0 as f64) as f32;
            for x in 0..w {
                let fx = ((x as f64 + 0.5) * src.w as f64 / w as f64 - 0.5).max(0.0);
                let x0 = (fx.floor() as usize).min(src.w - 1);
                let x1 = (x0 + 1).min(src.w - 1);
                let tx = (fx - x0 as f64) as f32;
                for c in 0..src.c {
                    let at = |yy, xx| src.data[(yy * src.w + xx) * src.c + c];
                    row[x * src.c + c] = (1.0 - ty) * ((1.0 - tx) * at(y0, x0) + tx * at(y0, x1))
                        + ty * ((1.0 - tx) * at(y1, x0) + tx * at(y1, x1));
                }
            }
        });
    dst
}
/// Exact pixel-area integration, including fractional source footprints.
pub fn resize_area(src: &Image, w: usize, h: usize) -> Image {
    if w == src.w && h == src.h {
        return src.clone();
    }
    let mut dst = Image::zeros(w, h, src.c);
    let sx = src.w as f64 / w as f64;
    let sy = src.h as f64 / h as f64;
    dst.data
        .par_chunks_mut(w * src.c)
        .enumerate()
        .for_each(|(y, row)| {
            let ya = y as f64 * sy;
            let yb = (y + 1) as f64 * sy;
            for x in 0..w {
                let xa = x as f64 * sx;
                let xb = (x + 1) as f64 * sx;
                for c in 0..src.c {
                    let mut sum = 0.0;
                    for yy in ya.floor() as usize..(yb.ceil() as usize).min(src.h) {
                        let wy = (yb.min((yy + 1) as f64) - ya.max(yy as f64)).max(0.0);
                        for xx in xa.floor() as usize..(xb.ceil() as usize).min(src.w) {
                            let wx = (xb.min((xx + 1) as f64) - xa.max(xx as f64)).max(0.0);
                            sum += src.data[(yy * src.w + xx) * src.c + c] as f64 * wx * wy;
                        }
                    }
                    row[x * src.c + c] = (sum / (sx * sy)) as f32;
                }
            }
        });
    dst
}
pub fn reflect(mut i: isize, n: usize, reflect101: bool) -> usize {
    if n == 1 {
        return 0;
    }
    while i < 0 || i >= n as isize {
        i = if i < 0 {
            -i - if reflect101 { 0 } else { 1 }
        } else {
            2 * n as isize - i - if reflect101 { 2 } else { 1 }
        };
    }
    i as usize
}
/// Separable running-sum box filter: O(HWC), OpenCV reflected borders.
pub fn box_filter(src: &Image, r: usize, reflect101: bool) -> Image {
    if r == 0 {
        return src.clone();
    }
    let mut tmp = Image::zeros(src.w, src.h, src.c);
    let k = (2 * r + 1) as f64;
    tmp.data
        .par_chunks_mut(src.w * src.c)
        .enumerate()
        .for_each(|(y, row)| {
            for c in 0..src.c {
                let at = |x: isize| {
                    src.data[(y * src.w + reflect(x, src.w, reflect101)) * src.c + c] as f64
                };
                let mut sum: f64 = (-(r as isize)..=r as isize).map(at).sum();
                for x in 0..src.w {
                    row[x * src.c + c] = (sum / k) as f32;
                    sum += at(x as isize + r as isize + 1) - at(x as isize - r as isize);
                }
            }
        });
    // Column jobs return disjoint vectors to avoid unsafe shared writes.
    let columns: Vec<Vec<f32>> = (0..src.w)
        .into_par_iter()
        .map(|x| {
            let mut col = vec![0.0; src.h * src.c];
            for c in 0..src.c {
                let at = |y: isize| {
                    tmp.data[(reflect(y, src.h, reflect101) * src.w + x) * src.c + c] as f64
                };
                let mut sum: f64 = (-(r as isize)..=r as isize).map(at).sum();
                for y in 0..src.h {
                    col[y * src.c + c] = (sum / k) as f32;
                    sum += at(y as isize + r as isize + 1) - at(y as isize - r as isize);
                }
            }
            col
        })
        .collect();
    let mut out = Image::zeros(src.w, src.h, src.c);
    out.data
        .par_chunks_mut(src.w * src.c)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..src.w {
                row[x * src.c..(x + 1) * src.c]
                    .copy_from_slice(&columns[x][y * src.c..(y + 1) * src.c]);
            }
        });
    out
}
/// PyTorch bicubic interpolation, a=-0.75, align_corners=false.
pub fn resize_bicubic(src: &Image, w: usize, h: usize) -> Image {
    let cubic = |x: f32| {
        let x = x.abs();
        if x <= 1.0 {
            (1.25 * x - 2.25) * x * x + 1.0
        } else if x < 2.0 {
            ((-0.75 * x + 3.75) * x - 6.0) * x + 3.0
        } else {
            0.0
        }
    };
    let mut dst = Image::zeros(w, h, src.c);
    dst.data
        .par_chunks_mut(w * src.c)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = (y as f32 + 0.5) * src.h as f32 / h as f32 - 0.5;
            for x in 0..w {
                let fx = (x as f32 + 0.5) * src.w as f32 / w as f32 - 0.5;
                for c in 0..src.c {
                    let mut sum = 0.0;
                    for yy in fy.floor() as isize - 1..=fy.floor() as isize + 2 {
                        for xx in fx.floor() as isize - 1..=fx.floor() as isize + 2 {
                            sum += cubic(fy - yy as f32)
                                * cubic(fx - xx as f32)
                                * src.data[(yy.clamp(0, src.h as isize - 1) as usize * src.w
                                    + xx.clamp(0, src.w as isize - 1) as usize)
                                    * src.c
                                    + c];
                        }
                    }
                    row[x * src.c + c] = sum;
                }
            }
        });
    dst
}
