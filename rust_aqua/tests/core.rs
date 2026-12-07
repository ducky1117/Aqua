use rust_aqua::{
    Config, Image, attenuation, backscatter, depth, illuminant, io, lm, npy, postprocess, util,
};
fn image(w: usize, h: usize, p: [f32; 3]) -> Image {
    Image::new(w, h, 3, p.repeat(w * h)).unwrap()
}
fn range(w: usize, h: usize) -> Image {
    Image::new(
        w,
        h,
        1,
        (0..w * h)
            .map(|i| 1.5 + 7.5 * i as f32 / (w * h - 1).max(1) as f32)
            .collect(),
    )
    .unwrap()
}

#[test]
fn npy_roundtrip_two_and_three_dimensions() {
    let dir = tempfile::tempdir().unwrap();
    for img in [range(7, 4), image(5, 3, [0.0, 0.125, 1.0])] {
        let p = dir.path().join("a.npy");
        npy::write(&p, &img).unwrap();
        let b = npy::read(&p).unwrap();
        assert_eq!(b.shape(), img.shape());
        assert_eq!(b.data, img.data);
        let bytes = std::fs::read(p).unwrap();
        assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
        assert_eq!(
            (10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize) % 64,
            0
        );
    }
}
#[test]
fn npy_rejects_wrong_dtype_order_truncation_and_shape() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("a.npy");
    npy::write(&p, &range(3, 2)).unwrap();
    let bytes = std::fs::read(&p).unwrap();
    for (needle, replacement) in [
        (b"<f4".as_slice(), b">f4".as_slice()),
        (b"False".as_slice(), b"True ".as_slice()),
    ] {
        let mut b = bytes.clone();
        let i = b.windows(needle.len()).position(|s| s == needle).unwrap();
        b[i..i + replacement.len()].copy_from_slice(replacement);
        std::fs::write(&p, b).unwrap();
        assert!(npy::read(&p).is_err());
    }
    std::fs::write(&p, &bytes[..bytes.len() - 1]).unwrap();
    assert!(npy::read(&p).is_err());
    assert!(Image::new(0, 3, 3, vec![]).is_err());
    assert!(Image::new(3, 2, 3, vec![0.0; 6]).is_err());
}
#[test]
fn srgb_roundtrip() {
    for i in 0..=1024 {
        let x = i as f32 / 1024.0;
        assert!((io::linear_to_srgb(io::srgb_to_linear(x)) - x).abs() < 2e-6);
    }
}
#[test]
fn camera_matrix_preserves_neutral() {
    let m = io::camera_to_srgb([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]).unwrap();
    for row in m {
        assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }
    assert!(io::camera_to_srgb([[0.0; 3]; 3]).is_none());
}
#[test]
fn calibrator_handles_flat_nonfinite_and_disparity() {
    let flat = Image::new(3, 3, 1, vec![0.4; 9]).unwrap();
    assert!(
        depth::calibrate_range_map(&flat, true)
            .unwrap()
            .data
            .iter()
            .all(|&z| z == 5.25)
    );
    let bad = Image::new(2, 2, 1, vec![f32::NAN; 4]).unwrap();
    assert!(depth::calibrate_range_map(&bad, true).is_err());
    let mut raw = range(11, 10);
    raw.data[7] = f32::NAN;
    let z = depth::calibrate_range_map(&raw, true).unwrap();
    assert!(
        z.data
            .iter()
            .all(|&z| z.is_finite() && (1.5..=9.0).contains(&z))
    );
    assert!(z.data[0] > z.data[109]);
}
fn bs_params() -> backscatter::Params {
    std::array::from_fn(|c| backscatter::ChannelParams {
        channel: ["R", "G", "B"][c],
        b_inf: [0.1, 0.3, 0.4][c],
        beta_b: 0.3,
        j_prime: 0.0,
        beta_d_prime: 0.5,
        rmse: 0.0,
    })
}
#[test]
fn coupled_subtraction_protects_green_without_red_veto() {
    let z = Image::new(1, 1, 1, vec![5.0]).unwrap();
    let input = image(1, 1, [0.0, 0.01, 0.5]);
    let (d, b) = backscatter::remove_backscatter(&input, &z, &bs_params());
    assert!(d.data[1] >= 0.001199 && d.data[1] <= 0.001201);
    assert!(d.data[2] < input.data[2]);
    assert_eq!(d.data[0], 1e-4);
    let green_sub = input.data[1] - d.data[1];
    let blue_sub = input.data[2] - d.data[2];
    assert!((green_sub / b.data[1] - blue_sub / b.data[2]).abs() < 1e-6);
}
#[test]
fn subtraction_is_exact_below_cap() {
    let z = Image::new(2, 2, 1, vec![2.0; 4]).unwrap();
    let input = image(2, 2, [0.6, 0.6, 0.6]);
    let (d, b) = backscatter::remove_backscatter(&input, &z, &bs_params());
    for i in 0..d.data.len() {
        assert!((d.data[i] - (input.data[i] - b.data[i])).abs() < 1e-7);
    }
}
#[test]
fn bounded_lm_recovers_known_exponentials() {
    let truth = [0.8, -0.2, 0.3, -1.1];
    let zs: Vec<_> = (0..80).map(|i| i as f64 * 0.1 + 0.1).collect();
    let residual = |p: &[f64; 4]| {
        zs.iter()
            .map(|&z| attenuation::model(z, p) - attenuation::model(z, &truth))
            .collect::<Vec<_>>()
    };
    let p = lm::fit(
        [0.7, -0.1, 0.2, -0.9],
        [0.0, -5.0, 0.0, -5.0],
        [5.0, 0.0, 5.0, 0.0],
        0.1,
        residual,
    );
    assert!(
        residual(&p).iter().map(|r| r * r).sum::<f64>() < 1e-7,
        "{p:?}"
    );
    for j in 0..4 {
        assert!((p[j] - truth[j]).abs() < 0.01, "{p:?}");
    }
}
#[test]
fn backscatter_fit_synthetic_and_degenerate() {
    let samples: backscatter::DarkSamples = std::array::from_fn(|c| {
        let z: Vec<_> = (0..100).map(|i| 1.5 + i as f32 * 0.075).collect();
        let p = [0.12 + 0.1 * c as f64, 0.35, 0.01, 0.7];
        let i = z
            .iter()
            .map(|&z| backscatter::model(z as f64, &p) as f32)
            .collect();
        (z, i)
    });
    let p = backscatter::fit_backscatter(&samples).unwrap();
    for cp in p {
        assert!(cp.beta_b >= 0.03 && cp.beta_b <= 5.0);
        assert!(cp.j_prime >= 0.0 && cp.j_prime < 0.1);
        assert!(cp.rmse < 0.008, "{cp:?}");
    }
    let flat: backscatter::DarkSamples = std::array::from_fn(|_| (vec![3.0; 8], vec![0.2; 8]));
    let p = backscatter::fit_backscatter(&flat).unwrap();
    for cp in p {
        assert_eq!(cp.b_inf, 0.0);
        assert_eq!(cp.beta_b, 0.0);
    }
}
#[test]
fn dark_sampler_filters_nonfinite_and_clips_dead_outliers() {
    let z = range(10, 10);
    let mut img = image(10, 10, [0.2, 0.3, 0.4]);
    img.data[0] = f32::NAN;
    img.data[3] = 0.0;
    let pts = backscatter::sample_dark_pixels(&img, &z).unwrap();
    for (z, i) in pts {
        assert!(!z.is_empty());
        assert!(i.iter().all(|v| v.is_finite()));
        assert_eq!(z.len(), i.len());
    }
}
#[test]
fn attenuation_is_exposure_invariant_and_bounded() {
    let z = range(12, 10);
    let mut e = image(12, 10, [0.0; 3]);
    for i in 0..120 {
        for c in 0..3 {
            e.data[3 * i + c] = (0.5 * (-0.14 * z.data[i]).exp()) * (1.0 - c as f32 * 0.2);
        }
    }
    let mut scaled = e.clone();
    for p in scaled.data.chunks_mut(3) {
        for (c, v) in p.iter_mut().enumerate() {
            *v *= [0.7, 1.3, 0.9][c];
        }
    }
    let a = attenuation::fit_attenuation(&e, &z).unwrap();
    let b = attenuation::fit_attenuation(&scaled, &z).unwrap();
    for c in 0..3 {
        assert!(
            a[c].rmse < 0.06,
            "normalized synthetic transmission fit: {:?}",
            a[c]
        );
        assert!((0.0..=5.0).contains(&a[c].a));
        assert!((-5.0..=0.0).contains(&a[c].b));
        for &zz in &z.data {
            assert!(
                (attenuation::evaluate_attenuation(zz, &a[c])
                    - attenuation::evaluate_attenuation(zz, &b[c]))
                .abs()
                    < 0.002
            );
        }
    }
    let flat = Image::new(12, 10, 1, vec![4.0; 120]).unwrap();
    let a = attenuation::fit_attenuation(&e, &flat).unwrap();
    for p in a {
        assert_eq!(p.b, 0.0);
        assert_eq!(p.c, 0.0);
    }
}
#[test]
fn box_filter_reflection_matches_hand_computation() {
    let s = Image::new(3, 1, 1, vec![1.0, 2.0, 4.0]).unwrap();
    let b = util::box_filter(&s, 1, true);
    for (v, e) in b.data.iter().zip([5.0 / 3.0, 7.0 / 3.0, 8.0 / 3.0]) {
        assert!((*v - e).abs() < 1e-6);
    }
    let b = util::box_filter(&s, 1, false);
    assert!((b.data[0] - 4.0 / 3.0).abs() < 1e-6);
}
#[test]
fn guided_filter_preserves_edges_and_constant_values() {
    let mut guide = Image::zeros(32, 16, 1);
    for y in 0..16 {
        for x in 16..32 {
            guide.data[y * 32 + x] = 1.0;
        }
    }
    let out = illuminant::guided_filter(&guide, &guide, 4, 1e-5);
    assert!(out.data[8 * 32 + 15] < 0.002);
    assert!(out.data[8 * 32 + 16] > 0.998);
    let constant = image(32, 16, [0.2, 0.3, 0.4]);
    let out = illuminant::guided_filter(&guide, &constant, 4, 1e-3);
    for (v, e) in out.data.iter().zip(&constant.data) {
        assert!((v - e).abs() < 1e-5);
    }
}
#[test]
fn illuminant_shape_bounds_and_isolated_pixels() {
    let d = image(8, 6, [0.1, 0.2, 0.3]);
    let z = range(8, 6);
    let out = illuminant::estimate_with(&d, &z, 30, 0.25);
    assert_eq!(out.shape(), d.shape());
    for (v, e) in out.data.iter().zip(d.data) {
        assert!((*v - 2.0 * e).abs() < 1e-4);
        assert!((1e-5..=1.0).contains(v));
    }
}
#[test]
fn black_point_preserves_rgb_ratios() {
    let mut img = image(3, 2, [0.01, 0.2, 0.3]);
    postprocess::remove_black_point(&mut img, 0.1);
    for p in img.data.chunks(3) {
        assert!((p[0] / p[1] - 0.05).abs() < 1e-6);
        assert!((p[2] / p[1] - 1.5).abs() < 1e-6);
        assert!(p.iter().all(|&v| v > 0.0));
    }
}
#[test]
fn far_suppress_only_positive_cr() {
    let z = Image::new(2, 1, 1, vec![1.5, 9.0]).unwrap();
    let mut blue = image(2, 1, [0.1, 0.5, 0.7]);
    let old = blue.data.clone();
    postprocess::far_chroma_suppress(&mut blue, &z, 1.0, 0.65);
    assert_eq!(blue.data, old);
    let mut red = image(2, 1, [0.7, 0.2, 0.3]);
    postprocess::far_chroma_suppress(&mut red, &z, 0.5, 0.65);
    assert_eq!(&red.data[..3], &[0.7, 0.2, 0.3]);
    assert!(red.data[3] < 0.7 && red.data[4] > 0.2);
    assert_eq!(red.data[5], 0.3);
}
#[test]
fn post_wb_water_blend_is_exact() {
    let mut img = image(2, 1, [0.8, 0.4, 0.5]);
    let mask = Image::new(2, 1, 1, vec![0.0, 1.0]).unwrap();
    let preview = [10, 90, 200, 10, 90, 200];
    postprocess::blend_bluewater(&mut img, &preview, &mask, 0.35);
    assert_eq!(&img.data[..3], &[0.8, 0.4, 0.5]);
    assert!((img.data[3] - (0.65 * 0.8 + 0.35 * 10.0 / 255.0)).abs() < 1e-6);
}
#[test]
fn recovery_identity_strength_clip_and_shoulder() {
    let z = range(6, 5);
    let d = image(6, 5, [0.02, 0.03, 0.04]);
    let original = image(6, 5, [0.1, 0.2, 0.3]);
    let params = std::array::from_fn(|c| attenuation::ChannelParams {
        channel: ["R", "G", "B"][c],
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        rmse: 0.0,
    });
    let mut cfg = Config {
        bluewater_protect: 0.0,
        ..Config::default()
    };
    let (out, counts) = attenuation::recover_scene(&d, &z, &params, &original, &cfg);
    assert!(counts.iter().all(|&v| v > 0.0));
    for (v, dd) in out.data.iter().zip(&d.data) {
        assert!(*v <= dd * 8.00001 && *v >= *dd);
    }
    cfg.strength = 0.0;
    assert_eq!(
        attenuation::recover_scene(&d, &z, &params, &original, &cfg)
            .0
            .data,
        original.data
    );
    cfg.strength = 1.0;
    cfg.max_gain = 1.0;
    assert_eq!(
        attenuation::recover_scene(&d, &z, &params, &original, &cfg)
            .0
            .data,
        d.data
    );
}
#[test]
fn water_mask_avoids_near_subject_and_flat_depth() {
    let z = range(16, 16);
    let o = image(16, 16, [0.01, 0.3, 0.5]);
    let d = image(16, 16, [0.001, 0.04, 0.05]);
    let mask = attenuation::compute_open_water_mask(&o, &d, &z, 0.65, &o);
    assert_eq!(mask.data[0], 0.0);
    // Python/OpenCV reference: double box smoothing of the tiny far ramp.
    assert!((mask.data[255] - 0.70621824).abs() < 1e-4);
    let flat = Image::new(16, 16, 1, vec![5.0; 256]).unwrap();
    assert!(
        attenuation::compute_open_water_mask(&o, &d, &flat, 0.65, &o)
            .data
            .iter()
            .all(|&v| v == 0.0)
    );
}
#[test]
fn finish_modes_and_fast_chroma_are_finite() {
    let z = range(8, 8);
    let d = image(8, 8, [0.02, 0.2, 0.3]);
    let mask = Image::zeros(8, 8, 1);
    for mode in ["gray_world", "percentile", "none"] {
        let cfg = Config {
            wb_mode: mode.into(),
            ..Config::default()
        };
        let out = postprocess::photo_finish(&d, &z, &mask, &[30, 100, 150].repeat(64), None, &cfg);
        assert_eq!(out.len(), 192);
    }
    let y = Image::new(642, 2, 1, vec![0.5; 1284]).unwrap();
    let src = Image::new(642, 2, 2, vec![0.4; 2568]).unwrap();
    let out = postprocess::fast_guided_chroma(&y, &src, 6);
    assert!(out.data.iter().all(|&v| (v - 0.4).abs() < 1e-5));
}

#[test]
fn parallel_lm_is_bit_identical() {
    let z = range(16, 12);
    let src = Image::new(
        16,
        12,
        3,
        z.data
            .iter()
            .flat_map(|&z| {
                [
                    0.13 * (1.0 - (-0.4 * z).exp()) + 0.01,
                    0.25 * (1.0 - (-0.2 * z).exp()) + 0.02,
                    0.35 * (1.0 - (-0.3 * z).exp()) + 0.03,
                ]
            })
            .collect(),
    )
    .unwrap();
    let illum = Image::new(
        16,
        12,
        3,
        z.data
            .iter()
            .flat_map(|&z| [(-0.3 * z).exp(), (-0.15 * z).exp(), (-0.08 * z).exp()])
            .collect(),
    )
    .unwrap();
    let fit = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let samples = backscatter::sample_dark_pixels(&src, &z).unwrap();
                let bs = backscatter::fit_backscatter(&samples).unwrap();
                let at = attenuation::fit_attenuation(&illum, &z).unwrap();
                let mut bits = Vec::new();
                for p in bs {
                    bits.extend(
                        [p.b_inf, p.beta_b, p.j_prime, p.beta_d_prime, p.rmse].map(f64::to_bits),
                    );
                }
                for p in at {
                    bits.extend([p.a, p.b, p.c, p.d, p.rmse].map(f64::to_bits));
                }
                (bits, samples)
            })
    };
    let one = fit(1);
    assert_eq!(one, fit(4));
    assert_eq!(one, fit(8));
}
