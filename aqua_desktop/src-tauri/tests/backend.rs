use aqua_studio::{
    photo::{PhotoCache, TuneParams, inferno_jpeg},
    presets,
};
use base64::{Engine, engine::general_purpose::STANDARD};
use std::time::Instant;

fn fixture(path: &std::path::Path, w: u32, h: u32) {
    let image = image::RgbImage::from_fn(w, h, |x, y| {
        image::Rgb([
            (20 + (x * 61 / w) + (y * 17 / h)) as u8,
            (65 + (x * 37 / w) + (y * 57 / h)) as u8,
            (100 + (x * 49 / w) + (y * 75 / h)) as u8,
        ])
    });
    image.save(path).unwrap();
}
#[test]
fn photo_cache_render_save_and_inferno() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("reef.png");
        fixture(&path, 1400, 800);
        let mut cache = PhotoCache::default();
        let telemetry = cache.load(&path, None, "cpu", false, true).unwrap();
        assert!(!telemetry.cache_hit);
        assert_eq!(telemetry.fit_count, 1);
        assert_eq!(telemetry.width, 1400);
        assert_eq!(telemetry.preview_width, 1280);
        let hit = cache.load(&path, None, "cpu", false, true).unwrap();
        assert!(hit.cache_hit);
        assert_eq!(hit.fit_count, 1);
        let depth = image::load_from_memory(&STANDARD.decode(&telemetry.depth_jpeg_b64).unwrap())
            .unwrap()
            .to_rgb8();
        assert_eq!(depth.width(), 1280);
        let p = depth.get_pixel(600, 400).0;
        assert!(p[0] != p[1] || p[1] != p[2]);
        let cfg = TuneParams {
            chroma_denoise_strength: 0.,
            ..Default::default()
        };
        let draft = cache.render(&telemetry.photo_id, "draft", &cfg).unwrap();
        let preview = cache.render(&telemetry.photo_id, "preview", &cfg).unwrap();
        assert_eq!(draft.width, 640);
        assert_eq!(preview.width, 1280);
        assert!(draft.render_ms.is_finite());
        assert!(preview.render_ms.is_finite());
        eprintln!(
            "render draft={:.2}ms preview={:.2}ms",
            draft.render_ms, preview.render_ms
        );
        if !cfg!(debug_assertions) {
            let defaults = TuneParams::default();
            for (tier, target_ms) in [("draft", 50.0), ("preview", 180.0)] {
                let mut times = Vec::new();
                for _ in 0..5 {
                    times.push(
                        cache
                            .render(&telemetry.photo_id, tier, &defaults)
                            .unwrap()
                            .render_ms,
                    );
                }
                times.sort_by(f64::total_cmp);
                eprintln!(
                    "release default-params {tier} median={:.2}ms target={target_ms:.0}ms",
                    times[2]
                );
                assert!(
                    times[2] < target_ms,
                    "{tier} exceeds release latency budget: {:.2}ms",
                    times[2]
                );
            }
        }
        let zero = TuneParams {
            strength: 0.,
            ..cfg.clone()
        };
        let weak = cache.render(&telemetry.photo_id, "draft", &zero).unwrap();
        assert_ne!(draft.jpeg_b64, weak.jpeg_b64);
        let protected = cache
            .render(
                &telemetry.photo_id,
                "draft",
                &TuneParams {
                    bluewater_protect: 1.,
                    ..cfg.clone()
                },
            )
            .unwrap();
        let unprotected = cache
            .render(
                &telemetry.photo_id,
                "draft",
                &TuneParams {
                    bluewater_protect: 0.,
                    ..cfg.clone()
                },
            )
            .unwrap();
        assert_ne!(protected.jpeg_b64, unprotected.jpeg_b64);
        let output = dir.path().join("restored.png");
        let saved = cache.save(&telemetry.photo_id, &output, &cfg).unwrap();
        assert_eq!((saved.width, saved.height), (1400, 800));
        assert_eq!(image::image_dimensions(output).unwrap(), (1400, 800));
        assert!(cache.save(&telemetry.photo_id, &path, &cfg).is_err());
        let refit = cache.load(&path, None, "cpu", true, true).unwrap();
        assert_eq!(refit.fit_count, 2);
        for name in ["second.png", "third.png"] {
            let p = dir.path().join(name);
            fixture(&p, 64, 48);
            cache.load(&p, None, "cpu", false, true).unwrap();
        }
        assert!(cache.render(&telemetry.photo_id, "draft", &cfg).is_err());
    });
}
#[test]
fn presets_roundtrip_protection_and_safe_filenames() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(presets::list(dir.path()).unwrap().len(), 3);
    let name = "../CON:<reef>/test";
    let saved = presets::save(dir.path(), name, TuneParams::default()).unwrap();
    let path = std::path::Path::new(&saved.path);
    assert_eq!(path.parent().unwrap(), dir.path());
    assert!(
        path.file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("preset_")
    );
    let list = presets::list(dir.path()).unwrap();
    assert_eq!(list.len(), 4);
    assert!(list.iter().any(|p| p.name == name && !p.builtin));
    assert!(presets::delete(dir.path(), "Deep Reef").is_err());
    assert!(presets::save(dir.path(), "deep reef", TuneParams::default()).is_err());
    assert!(presets::delete(dir.path(), name).unwrap());
    assert!(!presets::delete(dir.path(), name).unwrap());
    assert!(presets::safe_name(" ").is_err());
}
#[test]
fn inferno_constant_depth_is_valid_jpeg() {
    let depth = rust_aqua::Image::new(8, 8, 1, vec![3.; 64]).unwrap();
    let start = Instant::now();
    let bytes = STANDARD.decode(inferno_jpeg(&depth).unwrap()).unwrap();
    assert_eq!(image::load_from_memory(&bytes).unwrap().width(), 8);
    assert!(start.elapsed().as_secs_f64() < 5.);
}

#[test]
fn fused_recovery_matches_engine_with_clipping_and_protection() {
    use rust_aqua::{Image, attenuation};
    let src = Image::new(
        32,
        24,
        3,
        (0..32 * 24)
            .flat_map(|i| {
                let t = i as f32 / (32. * 24.);
                [0.002 + t * 0.08, 0.1 + t * 0.2, 0.2 + t * 0.4]
            })
            .collect(),
    )
    .unwrap();
    let depth = rust_aqua::depth::mock_depth(32, 24).unwrap();
    let direct = Image::new(32, 24, 3, src.data.iter().map(|v| v * 0.7).collect()).unwrap();
    let params = std::array::from_fn(|c| attenuation::ChannelParams {
        channel: ["R", "G", "B"][c],
        a: 0.12 + c as f64 * 0.04,
        b: -0.01,
        c: 0.02,
        d: -0.1,
        rmse: 0.,
    });
    for cfg in [
        TuneParams::default(),
        TuneParams {
            max_gain: 1.,
            strength: 0.,
            ..Default::default()
        },
        TuneParams {
            max_gain: 4.5,
            z_clip: Some(4.),
            bluewater_protect: 0.9,
            near_preserve_z: 3.,
            strength: 0.75,
            ..Default::default()
        },
        TuneParams {
            auto_z_clip: true,
            ..Default::default()
        },
    ] {
        let (expected, counts) = attenuation::recover_scene(&direct, &depth, &params, &src, &cfg);
        let (actual, actual_counts) =
            aqua_studio::photo::recover_cached(&direct, &depth, &params, &src, &cfg);
        assert_eq!(counts, actual_counts);
        assert!(
            expected
                .data
                .iter()
                .zip(&actual.data)
                .all(|(a, b)| (a - b).abs() < 1e-6)
        );
        let mask = Image::new(
            32,
            24,
            1,
            (0..32 * 24)
                .map(|i| if i % 3 == 0 { 0.8 } else { 0.2 })
                .collect(),
        )
        .unwrap();
        for matrix in [
            None,
            Some([[1.1, -0.1, 0.], [-0.1, 1.2, -0.1], [0., -0.1, 1.1]]),
        ] {
            let expected = rust_aqua::postprocess::photo_finish(
                &expected,
                &depth,
                &mask,
                &vec![80; 32 * 24 * 3],
                matrix,
                &cfg,
            );
            let actual = aqua_studio::finish::photo_finish(
                &actual,
                &depth,
                &mask,
                &vec![80; 32 * 24 * 3],
                matrix,
                &cfg,
            );
            assert!(
                expected
                    .iter()
                    .zip(&actual)
                    .all(|(&a, &b)| a.abs_diff(b) <= 1)
            );
        }
    }
}
