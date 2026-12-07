//! A 181-byte ReduceMean graph exercises real ONNX Runtime CPU inference.
//! No external model, Python installation, network, or GPU is used by tests.
use rust_aqua::depth;

#[test]
fn tiny_onnx_cpu_model_and_metadata() {
    const MODEL: &[u8] = &[
        8, 8, 58, 170, 1, 10, 73, 10, 12, 112, 105, 120, 101, 108, 95, 118, 97, 108, 117, 101, 115,
        18, 15, 112, 114, 101, 100, 105, 99, 116, 101, 100, 95, 100, 101, 112, 116, 104, 34, 10,
        82, 101, 100, 117, 99, 101, 77, 101, 97, 110, 42, 11, 10, 4, 97, 120, 101, 115, 64, 1, 160,
        1, 7, 42, 15, 10, 8, 107, 101, 101, 112, 100, 105, 109, 115, 24, 0, 160, 1, 2, 18, 14, 116,
        105, 110, 121, 95, 99, 112, 117, 95, 100, 101, 112, 116, 104, 90, 38, 10, 12, 112, 105,
        120, 101, 108, 95, 118, 97, 108, 117, 101, 115, 18, 22, 10, 20, 8, 1, 18, 16, 10, 2, 8, 1,
        10, 2, 8, 3, 10, 2, 8, 4, 10, 2, 8, 4, 98, 37, 10, 15, 112, 114, 101, 100, 105, 99, 116,
        101, 100, 95, 100, 101, 112, 116, 104, 18, 18, 10, 16, 8, 1, 18, 12, 10, 2, 8, 1, 10, 2, 8,
        4, 10, 2, 8, 4, 66, 4, 10, 0, 16, 13,
    ];
    let temp = tempfile::tempdir().unwrap();
    let model = temp.path().join("tiny.onnx");
    std::fs::write(&model, MODEL).unwrap();
    assert_eq!(depth::read_meta(&model).unwrap().input_height, 518);
    std::fs::write(
        model.with_extension("meta.json"),
        r#"{"input_height":4,"input_width":4,"mean":[0,0,0],"std":[1,1,1],"is_disparity":false}"#,
    )
    .unwrap();
    let preview: Vec<u8> = (0..16)
        .flat_map(|i| [10 + i * 10, 20 + i * 10, 30 + i * 10])
        .collect();
    let z = depth::infer(&model, &preview, 4, 4, 1, "cpu").unwrap();
    assert_eq!(z.shape(), [4, 4]);
    assert!(
        z.data
            .iter()
            .all(|&v| v.is_finite() && (1.5..=9.0).contains(&v))
    );
    assert!(z.data[0] < z.data[15]);
    let mut session = depth::DepthSession::load(&model, 1, "cpu").unwrap();
    assert_eq!(session.provider, "cpu");
    for _ in 0..3 {
        assert_eq!(session.infer(&preview, 4, 4).unwrap().data, z.data);
        let scaled = session.infer_scaled(&preview, 4, 4, 0.5).unwrap();
        assert_eq!(scaled.shape(), [4, 4]);
        assert!(
            scaled
                .data
                .iter()
                .all(|v| v.is_finite() && (1.5..=9.0).contains(v))
        );
    }
    assert!(session.infer_scaled(&preview, 4, 4, 0.0).is_err());
    std::fs::write(model.with_extension("meta.json"), r#"{"std":[1,0,1]}"#).unwrap();
    assert!(depth::read_meta(&model).is_err());
}
