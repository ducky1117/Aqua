use rust_aqua::{Image, attenuation, backscatter, postprocess, temporal::*, video_io::*};
use std::{path::Path, process::Command};

fn optical(value: f64) -> OpticalParams {
    (
        std::array::from_fn(|c| backscatter::ChannelParams {
            channel: ["R", "G", "B"][c],
            b_inf: value,
            beta_b: value,
            j_prime: value,
            beta_d_prime: value,
            rmse: 0.0,
        }),
        std::array::from_fn(|c| attenuation::ChannelParams {
            channel: ["R", "G", "B"][c],
            a: value,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            rmse: 0.0,
        }),
    )
}
#[test]
fn optical_interpolation_and_cut_reset() {
    let mut filter = TemporalParamFilter::new(0.1, 0.25);
    assert!(!filter.is_scene_cut(&[0; 16 * 16 * 3], 16, 16));
    assert!(filter.is_scene_cut(&[255; 16 * 16 * 3], 16, 16));
    let a = filter.smooth(optical(1.0), false);
    let b = filter.smooth(optical(3.0), false);
    assert!((b.0[0].b_inf - 1.2).abs() < 1e-6);
    let mid = TemporalParamFilter::interpolate(&a, &b, 0.5);
    assert!((mid.1[2].a - 1.1).abs() < 1e-6);
    assert_eq!(filter.smooth(optical(5.0), true).0[0].b_inf, 5.0);
    filter.reset();
    assert!(!filter.is_scene_cut(&[0; 16 * 16 * 3], 16, 16));
    assert_eq!(
        TemporalParamFilter::interpolate(&a, &b, -1.0).0[0].b_inf,
        a.0[0].b_inf
    );
}
#[test]
fn depth_motion_response_and_reset() {
    let z = Image::new(8, 8, 1, vec![2.0; 64]).unwrap();
    let next = Image::new(8, 8, 1, vec![6.0; 64]).unwrap();
    let mut static_filter = DepthTemporalSmoother::new(0.25);
    let mut moving_filter = DepthTemporalSmoother::new(0.25);
    static_filter.smooth(&z, &[0; 192], false);
    moving_filter.smooth(&z, &[0; 192], false);
    let slow = static_filter.smooth(&next, &[0; 192], false);
    let fast = moving_filter.smooth(&next, &[255; 192], false);
    assert_eq!(slow.data[0], 3.0);
    assert!((fast.data[0] - 5.4).abs() < 1e-5);
    assert_eq!(moving_filter.smooth(&next, &[0; 192], true).data, next.data);
}
#[test]
fn tone_ema_suppresses_pumping_and_clamps_video_white_balance() {
    let mut filter = ToneTemporalFilter::new(0.08);
    let stats = |v| ToneStats {
        wb_scales: [v; 3],
        bp_y: 0.01 * v,
        p_hi: v,
    };
    filter.smooth(stats(1.0), false);
    let smooth = filter.smooth(stats(2.0), false);
    assert!((smooth.p_hi - 1.08).abs() < 1e-6);
    assert!(smooth.wb_scales[0] < 1.1);
    assert_eq!(filter.smooth(stats(4.0), true).wb_scales, [2.2; 3]);
    let a = stats(1.0);
    let b = stats(3.0);
    assert_eq!(ToneStats::interpolate(&a, &b, 0.5).p_hi, 2.0);
}
#[test]
fn video_beta_envelope_at_every_depth() {
    let mut at = optical(0.1).1;
    at[1].a = 0.8;
    at[2].a = 0.4;
    for z in [0.0, 1.5, 5.0, 9.0, 100.0] {
        let b = attenuation::video_beta(z, &at);
        assert_eq!(b, [0.1; 3]);
    }
}
#[test]
fn tone_estimate_matches_image_finish_with_unclamped_scales() {
    let src = Image::new(
        8,
        8,
        3,
        (0..64)
            .flat_map(|i| {
                let v = 0.1 + i as f32 * 0.005;
                [v, v * 0.9, v * 1.1]
            })
            .collect(),
    )
    .unwrap();
    let mask = Image::zeros(8, 8, 1);
    let z = Image::new(8, 8, 1, vec![3.0; 64]).unwrap();
    let cfg = rust_aqua::Config {
        bluewater_protect: 0.0,
        chroma_denoise_strength: 0.0,
        ..Default::default()
    };
    let ts = postprocess::estimate_tone_stats(&src, &mask);
    let a = postprocess::photo_finish(&src, &z, &mask, &[0; 192], None, &cfg);
    let b = postprocess::photo_finish_with_tone(&src, &z, &mask, &[0; 192], None, &cfg, Some(&ts));
    assert!(a.iter().zip(&b).all(|(&x, &y)| x.abs_diff(y) <= 1));
}
fn ffmpeg(args: &[&str]) {
    let out = Command::new("ffmpeg")
        .args(["-y", "-v", "error"])
        .args(args)
        .output()
        .expect("FFmpeg must be on PATH for video integration tests");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
fn decode(path: &Path) -> Vec<Vec<u8>> {
    let mut reader = VideoReader::open(path).unwrap();
    let mut frames = Vec::new();
    while let Some(frame) = reader.read_frame().unwrap() {
        frames.push(frame);
    }
    frames
}
fn run_video(input: &Path, output: &Path, extra: &[&str]) {
    let interval = if extra.contains(&"--long-interval") {
        "20"
    } else {
        "4"
    };
    let extra: Vec<_> = extra
        .iter()
        .copied()
        .filter(|s| *s != "--long-interval")
        .collect();
    let out = Command::new(env!("CARGO_BIN_EXE_aqua-rs"))
        .arg("video")
        .arg(input)
        .arg("-o")
        .arg(output)
        .args([
            "--mock-depth",
            "--threads",
            "2",
            "--keyframe-interval",
            interval,
            "--chroma-denoise",
            "0",
            "--preset",
            "ultrafast",
        ])
        .args(extra)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("provider=mock"));
}
#[test]
fn video_mock_preserves_frames_audio_bt709_and_early_stop() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("source.mp4");
    let out = dir.path().join("out.mp4");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=32x24:rate=12:duration=1.5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3",
        "-c:v",
        "libx264",
        "-g",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-c:a",
        "aac",
        src.to_str().unwrap(),
    ]);
    assert_eq!(decode(&src).len(), 18);
    run_video(&src, &out, &[]);
    let info = probe_video(&out).unwrap();
    assert_eq!(info.nb_frames, 18);
    assert!(info.has_audio);
    assert_eq!(info.color_space, "bt709");
    assert_eq!(info.color_transfer, "bt709");
    assert_eq!(info.color_primaries, "bt709");
    assert_eq!(decode(&out).len(), 18);
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.with_extension("meta.json")).unwrap()).unwrap();
    assert_eq!(meta["frames_processed"], 18);
    assert_eq!(meta["keyframe_fits"], 5);
    let short = dir.path().join("short.mp4");
    run_video(&src, &short, &["--max-frames", "7"]);
    assert_eq!(decode(&short).len(), 7);
    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-show_streams", "-of", "json"])
        .arg(&short)
        .output()
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&probe.stdout).unwrap();
    let audio = json["streams"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["codec_type"] == "audio")
        .unwrap();
    let duration: f64 = audio["duration"].as_str().unwrap().parse().unwrap();
    assert!(duration < 1.0, "audio should be trimmed: {duration}");
    // Stream copy with a nonzero presentation start must not synthesize leading frames.
    let offset = dir.path().join("offset.mp4");
    ffmpeg(&[
        "-i",
        src.to_str().unwrap(),
        "-c",
        "copy",
        "-output_ts_offset",
        "2",
        offset.to_str().unwrap(),
    ]);
    assert_eq!(decode(&offset).len(), 18);
    let restored = dir.path().join("offset-restored.mp4");
    run_video(&offset, &restored, &[]);
    assert_eq!(decode(&restored).len(), 18);
    // Decoder Drop must kill/reap a subprocess even when its stdout pipe is full.
    let mut reader = VideoReader::open(&src).unwrap();
    assert!(reader.read_frame().unwrap().is_some());
    drop(reader);
}

fn flicker(frames: &[Vec<u8>]) -> f64 {
    // Second temporal difference penalizes endpoint steps without penalizing a steady fade.
    let means: Vec<f64> = frames
        .iter()
        .map(|f| f.iter().map(|&v| v as f64).sum::<f64>() / f.len() as f64)
        .collect();
    means
        .windows(3)
        .map(|v| (v[2] - 2.0 * v[1] + v[0]).abs())
        .sum::<f64>()
        / (means.len() - 2) as f64
}
#[test]
fn interpolation_reduces_keyframe_flicker() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("fade.mp4");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "nullsrc=size=32x24:rate=12:duration=2,geq=r='30+2*N+X':g='70+3*N+Y':b='100+3*N+X'",
        "-c:v",
        "libx264",
        "-crf",
        "0",
        "-pix_fmt",
        "yuv420p",
        src.to_str().unwrap(),
    ]);
    let smooth = dir.path().join("smooth.mp4");
    let hold = dir.path().join("hold.mp4");
    run_video(&src, &smooth, &["--crf", "0", "--bluewater-protect", "0"]);
    run_video(
        &src,
        &hold,
        &["--crf", "0", "--bluewater-protect", "0", "--no-interpolate"],
    );
    let a = flicker(&decode(&smooth));
    let b = flicker(&decode(&hold));
    assert!(
        a < b,
        "interpolated flicker {a} should be below held endpoints {b}"
    );
    eprintln!("temporal second-difference flicker: interpolate={a:.6}, hold={b:.6}");
}

#[test]
fn scene_cut_flushes_and_eof_holds_without_blending() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("cut.mp4");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "color=black:size=32x24:rate=10:duration=0.3",
        "-f",
        "lavfi",
        "-i",
        "color=white:size=32x24:rate=10:duration=0.5",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0",
        "-c:v",
        "libx264",
        "-crf",
        "0",
        src.to_str().unwrap(),
    ]);
    let a = dir.path().join("a.mp4");
    let b = dir.path().join("b.mp4");
    run_video(&src, &a, &["--long-interval", "--strength", "0"]);
    run_video(
        &src,
        &b,
        &["--long-interval", "--no-interpolate", "--strength", "0"],
    );
    let frames = decode(&a);
    assert_eq!(frames.len(), 8);
    assert_eq!(frames, decode(&b));
    assert!(frames[2].iter().all(|&v| v < 5));
    assert!(frames[3].iter().all(|&v| v > 200));
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(a.with_extension("meta.json")).unwrap()).unwrap();
    assert_eq!(meta["scene_cuts"], 1);
    assert_eq!(meta["keyframe_fits"], 2);
    let one = dir.path().join("one.mp4");
    run_video(&src, &one, &["--max-frames", "1"]);
    assert_eq!(decode(&one).len(), 1);
}

#[test]
fn encoder_failure_contains_stderr() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("bad.mp4");
    let info = VideoInfo {
        width: 32,
        height: 24,
        fps: 10.0,
        nb_frames: 1,
        has_audio: false,
        color_space: "unknown".into(),
        color_transfer: "unknown".into(),
        color_primaries: "unknown".into(),
        codec_name: "h264".into(),
        pix_fmt: "yuv420p".into(),
    };
    let mut writer = VideoWriter::create(&out, &info, None, 18, "invalid-preset").unwrap();
    let _ = writer.write(&[0; 32 * 24 * 3]);
    let err = writer.finish().unwrap_err().to_string();
    assert!(
        err.contains("ffmpeg exited") && err.contains("preset"),
        "{err}"
    );
}

#[test]
fn progress_callback_and_cancel_remove_partial_output() {
    use rust_aqua::video::{VideoArgs, VideoProcessor};
    use std::sync::atomic::{AtomicBool, Ordering};
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("source.mp4");
    let output = dir.path().join("restored.mp4");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=32x24:rate=12:duration=1.5",
        "-c:v",
        "libx264",
        input.to_str().unwrap(),
    ]);
    let args = VideoArgs {
        input: input.clone(),
        output: output.clone(),
        model: None,
        mock_depth: true,
        provider: "cpu".into(),
        keyframe_interval: 4,
        ema_alpha: 0.08,
        depth_ema: 0.25,
        tone_ema: 0.08,
        depth_scale: 0.5,
        no_interpolate: false,
        max_gain: 4.5,
        bluewater_protect: 0.65,
        far_desat: 0.25,
        far_desat_start_frac: 0.65,
        contrast: 0.35,
        strength: 1.,
        chroma_denoise: 0.,
        crf: 18,
        preset: "ultrafast".into(),
        max_frames: None,
        threads: Some(2),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        let flag = AtomicBool::new(false);
        let mut reports = Vec::new();
        let stats = VideoProcessor::new(&args, 2)
            .unwrap()
            .process_with_progress(&args, Some(&flag), |p| {
                if p.processed >= 5 {
                    flag.store(true, Ordering::Relaxed)
                }
                reports.push(p);
            })
            .unwrap();
        assert!(stats.cancelled);
        assert!(stats.processed >= 5 && stats.processed < 18);
        assert!(!output.exists());
        assert!(!output.with_extension("meta.json").exists());
        assert!(reports.iter().any(|p| p.processed >= 5));
        assert!(reports.iter().all(|p| p.total == 18
            && p.elapsed_sec >= 0.
            && p.fps.is_finite()
            && p.eta_sec.is_finite()));
        let mut reports = Vec::new();
        let stats = VideoProcessor::new(&args, 2)
            .unwrap()
            .process_video_with_progress(&input, &output, Some(7), None, |p| reports.push(p))
            .unwrap();
        assert!(!stats.cancelled);
        assert_eq!(stats.processed, 7);
        assert_eq!(reports.last().unwrap().processed, 7);
        assert_eq!(decode(&output).len(), 7);
        let pre = AtomicBool::new(true);
        let stats = VideoProcessor::new(&args, 2)
            .unwrap()
            .process_video_with_progress(&input, &output, None, Some(&pre), |_| {})
            .unwrap();
        assert!(stats.cancelled);
        assert_eq!(stats.processed, 0);
        assert!(
            output.exists(),
            "pre-cancellation must preserve existing output"
        );
    });
}
