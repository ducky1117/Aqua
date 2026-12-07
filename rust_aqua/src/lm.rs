//! Four-parameter bounded LM with logit coordinates and soft-L1 IRLS.
//! Bounds are enforced by construction, never by clipping optimization steps.
use nalgebra::{SMatrix, SVector};

fn decode(t: &[f64; 4], lo: &[f64; 4], hi: &[f64; 4]) -> [f64; 4] {
    std::array::from_fn(|j| lo[j] + (hi[j] - lo[j]) / (1.0 + (-t[j]).exp()))
}
fn cost(r: &[f64], scale: f64) -> f64 {
    r.iter()
        .map(|&r| 2.0 * scale * scale * ((1.0 + (r / scale).powi(2)).sqrt() - 1.0))
        .sum()
}
pub fn fit<F>(start: [f64; 4], lo: [f64; 4], hi: [f64; 4], scale: f64, residual: F) -> [f64; 4]
where
    F: Fn(&[f64; 4]) -> Vec<f64>,
{
    let mut t = std::array::from_fn(|j| {
        let q = ((start[j] - lo[j]) / (hi[j] - lo[j])).clamp(1e-7, 1.0 - 1e-7);
        (q / (1.0 - q)).ln()
    });
    let mut r = residual(&decode(&t, &lo, &hi));
    let mut value = cost(&r, scale);
    let mut damping = 1e-3;
    for _ in 0..500 {
        let jac: [Vec<f64>; 4] = std::array::from_fn(|j| {
            let mut tt = t;
            let step = 1e-4;
            tt[j] += step;
            residual(&decode(&tt, &lo, &hi))
                .iter()
                .zip(&r)
                .map(|(a, b)| (a - b) / step)
                .collect()
        });
        let mut a = SMatrix::<f64, 4, 4>::zeros();
        let mut g = SVector::<f64, 4>::zeros();
        for (i, &ri) in r.iter().enumerate() {
            let weight = 1.0 / (1.0 + (ri / scale).powi(2)).sqrt();
            for j in 0..4 {
                g[j] += jac[j][i] * ri * weight;
                for k in 0..4 {
                    a[(j, k)] += jac[j][i] * jac[k][i] * weight;
                }
            }
        }
        if g.amax() < 1e-10 {
            break;
        }
        let mut accepted = false;
        for _ in 0..15 {
            let mut damped = a;
            for j in 0..4 {
                damped[(j, j)] += damping * a[(j, j)].max(1e-8);
            }
            let Some(step) = damped.lu().solve(&(-g)) else {
                damping *= 10.0;
                continue;
            };
            let trial =
                std::array::from_fn(|j| (t[j] + step[j].clamp(-5.0, 5.0)).clamp(-24.0, 24.0));
            let rr = residual(&decode(&trial, &lo, &hi));
            let vv = cost(&rr, scale);
            if vv < value {
                let improvement = value - vv;
                t = trial;
                r = rr;
                value = vv;
                damping = (damping * 0.3).max(1e-10);
                accepted = true;
                if improvement < 1e-11 * (1.0 + value) {
                    return decode(&t, &lo, &hi);
                }
                break;
            }
            damping *= 5.0;
        }
        if !accepted {
            break;
        }
    }
    decode(&t, &lo, &hi)
}
