use std::path::PathBuf;

const SCENE: &str = r#"
scene "Demo" {
    camera main { pos [0, 1.0, 3.6]; target [0, 1.0, 0]; fov 42; }
    material gold { base [1.00, 0.77, 0.34]; metallic 1.0; roughness 0.15; }
    material lamp { emission [14.0, 12.5, 10.0]; }
    part "sphere" { mesh sphere 0.45; material gold; pos [0, 0.45, 0]; }
    part "floor" { mesh plane 8; }
    part "bulb" { mesh box 1.0 0.05 1.0; material lamp; pos [0, 2.9, 0]; }
}
"#;

fn temp_path(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("umbra-facade-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

#[test]
fn check_ok_scene_reports_info() {
    let report = umbra::check(SCENE);
    assert!(report.ok(), "diagnostics: {:?}", report.diagnostics);
    assert_eq!(report.exit_code, 0);
    assert_eq!(report.status(), "ok");
    let info = report.info.expect("scene info");
    assert!(info.triangles > 0);
    assert_eq!(info.camera, "main");
}

#[test]
fn check_broken_scene_gives_diagnostics() {
    let report = umbra::check(
        "scene \"x\" { material teal { base [0, 1, 1]; } part \"a\" { mesh box 1 1 1; material teel; } }",
    );
    assert!(!report.ok());
    assert_eq!(report.exit_code, 1);
    let diag = report
        .diagnostics
        .iter()
        .find(|d| d.code == "SCN001")
        .expect("SCN001 diagnostic");
    assert!(diag.message.contains("teel"));
    assert!(diag.hint.as_deref().unwrap_or("").contains("teal"));
}

#[test]
fn render_small_preview_writes_png_deterministically() {
    let options = umbra::Options {
        width: Some(64),
        height: Some(36),
        samples: Some(4),
        seed: Some(7),
        denoise: true,
        ..umbra::Options::default()
    };
    let out1 = temp_path("preview1.png");
    let out2 = temp_path("preview2.png");
    let r1 = umbra::render(SCENE, &out1, &options);
    assert!(r1.report.ok(), "diagnostics: {:?}", r1.report.diagnostics);
    assert_eq!((r1.width, r1.height), (64, 36));
    assert_eq!(r1.backend, "cpu");
    let r2 = umbra::render(SCENE, &out2, &options);
    assert!(r2.report.ok());
    assert_eq!(r1.output_sha256, r2.output_sha256);
    assert_eq!(
        std::fs::read(&out1).unwrap(),
        std::fs::read(&out2).unwrap(),
        "same seed must render byte-identical PNGs"
    );
}

#[test]
fn export_glb_writes_file() {
    let out = temp_path("scene.glb");
    let result = umbra::export(
        SCENE,
        umbra::ExportFormat::Glb,
        &out,
        &umbra::Options::default(),
    );
    assert!(
        result.report.ok(),
        "diagnostics: {:?}",
        result.report.diagnostics
    );
    assert!(result.bytes > 0);
    let bytes = std::fs::read(&out).unwrap();
    assert_eq!(&bytes[0..4], b"glTF");
}
