use rust_aqua::npy;
use std::process::Command;

#[test]
fn cli_mock_depth_dumps_contract_and_fixture_replay() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("input.png");
    let output = temp.path().join("out.png");
    let dump = temp.path().join("stages");
    let mut img = image::RgbImage::new(20, 16);
    for (x, y, p) in img.enumerate_pixels_mut() {
        *p = image::Rgb([(30 + x * 3) as u8, (60 + y * 4) as u8, (100 + x + y) as u8]);
    }
    img.save(&input).unwrap();
    let exe = env!("CARGO_BIN_EXE_aqua-rs");
    let result = Command::new(exe)
        .arg("image")
        .arg(&input)
        .arg("-o")
        .arg(&output)
        .arg("--mock-depth")
        .arg("--threads")
        .arg("2")
        .arg("--dump-stages")
        .arg(&dump)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(output.exists());
    for name in [
        "linear_rgb",
        "depth",
        "backscatter",
        "direct_signal",
        "illuminant",
        "recovered_linear",
    ] {
        let a = npy::read(dump.join(format!("{name}.npy"))).unwrap();
        assert_eq!((a.w, a.h), (20, 16));
        assert_eq!(a.c, if name == "depth" { 1 } else { 3 });
        assert!(a.data.iter().all(|v| v.is_finite()));
    }
    for name in ["preview_srgb.png", "final_srgb.png"] {
        let a = image::open(dump.join(name)).unwrap();
        assert_eq!((a.width(), a.height()), (20, 16));
    }
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dump.join("meta.json")).unwrap()).unwrap();
    for key in [
        "input",
        "width",
        "height",
        "timings_sec",
        "camera_matrix",
        "backscatter_params",
        "atten_params",
        "diagnostics",
    ] {
        assert!(!meta.get(key).is_none(), "{key}");
    }
    assert_eq!(meta["backscatter_params"].as_array().unwrap().len(), 3);
    let replay = temp.path().join("replay.png");
    let result = Command::new(exe)
        .args(["image", "provenance-only.ORF", "--input-linear"])
        .arg(dump.join("linear_rgb.npy"))
        .arg("--input-depth")
        .arg(dump.join("depth.npy"))
        .arg("--input-preview")
        .arg(dump.join("preview_srgb.png"))
        .arg("--input-matrix")
        .arg(dump.join("meta.json"))
        .arg("--threads")
        .arg("1")
        .arg("-o")
        .arg(&replay)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        std::fs::read(output).unwrap(),
        std::fs::read(replay).unwrap()
    );
}
#[test]
fn cli_invalid_parameters_fail_before_io() {
    let result = Command::new(env!("CARGO_BIN_EXE_aqua-rs"))
        .args([
            "image",
            "missing.png",
            "-o",
            "never.png",
            "--mock-depth",
            "--max-gain",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("max-gain"));
}
