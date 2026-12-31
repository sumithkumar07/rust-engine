//! Hardening step 2 feature-truth tests: material nodes, clearcoat,
//! and the facade library API surface that had no in-repo callers.

use umbra::{Backend, ExportFormat, RenderOptions, SceneOptions};

const NODE_SCENE: &str = r#"scene "nodes" {
  render { width 64; height 36; samples 4; seed 7; }
  camera main { pos [0, 1, 4]; target [0, 0.4, 0]; fov 40; }
  material marble { base [0.9,0.9,0.9]; roughness 0.4; clearcoat 0.8; clearcoat_roughness 0.05;
    node base marble 3 [0.92,0.88,0.82] [0.25,0.42,0.58];
    node roughness noise 6 0.15 0.65;
    node bump noise 8 0.04; }
  material checker { base [0.8,0.8,0.8]; node base checker 2.5 [0.95,0.95,0.95] [0.1,0.1,0.15]; }
  material ramped { node base ramp 3 0.0 [0.15,0.25,0.55] 1.0 [0.92,0.55,0.2]; }
  material fres { node base fresnel 1.45 [0.75,0.18,0.18] [0.95,0.95,0.95]; }
  part a { mesh sphere 0.5; material marble; pos [-0.9, 0.5, 0]; }
  part b { mesh sphere 0.5; material checker; pos [0, 0.5, 0]; }
  part c { mesh sphere 0.5; material ramped; pos [0.9, 0.5, 0]; }
  part d { mesh sphere 0.4; material fres; pos [0, 0.4, 1.1]; }
  light sun { type directional; direction [-0.4,-1,-0.4]; power 3; }
}"#;

#[test]
fn material_nodes_and_clearcoat_render_deterministically() {
    let opts = SceneOptions::default();
    let ropts = RenderOptions {
        width: Some(64),
        height: Some(36),
        samples: Some(4),
        ..Default::default()
    };
    let a = umbra::render(NODE_SCENE, &opts, &ropts).unwrap();
    let b = umbra::render(NODE_SCENE, &opts, &ropts).unwrap();
    assert_eq!(a.framebuffer.rgb, b.framebuffer.rgb);
    // Node graph actually varies the surface: not a flat frame.
    let distinct: std::collections::HashSet<u8> = a.framebuffer.rgb.iter().copied().collect();
    assert!(distinct.len() > 16, "node scene looks flat: {distinct:?}");
    let marble = a
        .compiled
        .materials
        .iter()
        .find(|m| m.name == "marble")
        .unwrap();
    assert!((marble.clearcoat - 0.8).abs() < 1e-6);
    assert!(marble.graph.is_some(), "material graph must compile in");
}

#[test]
fn material_node_errors_are_diagnostics() {
    for bad in [
        NODE_SCENE.replace("node base marble", "node bogus marble"),
        NODE_SCENE.replace("node base marble", "node base bogus"),
        NODE_SCENE.replace("node bump noise 8 0.04;", "node bump noise inf 0.04;"),
    ] {
        assert!(
            umbra::check(&bad, &SceneOptions::default()).is_err(),
            "bad material node must error"
        );
    }
}

#[test]
fn facade_file_api_and_helpers_work() {
    let dir = std::env::temp_dir().join(format!("umbra_feature_truth_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene_path = dir.join("scene.umbra");
    std::fs::write(&scene_path, NODE_SCENE).unwrap();
    let opts = SceneOptions::default();

    // check_file / load_and_compile / render_file / export_file were
    // public facade API with zero in-repo callers (audit finding).
    let checked = umbra::check_file(&scene_path, &opts).unwrap();
    assert!(checked.compiled.stats.materials >= 4);
    let loaded = umbra::load_and_compile(NODE_SCENE, &opts, None).unwrap();
    assert_eq!(loaded.camera_name, "main");
    let ropts = RenderOptions {
        width: Some(32),
        height: Some(18),
        samples: Some(2),
        ..Default::default()
    };
    let rendered = umbra::render_file(&scene_path, &opts, &ropts).unwrap();
    assert_eq!(rendered.framebuffer.width, 32);
    let glb = dir.join("scene.glb");
    let exported = umbra::export_file(&scene_path, &opts, ExportFormat::Glb, &glb).unwrap();
    assert!(exported.bytes > 0 && glb.exists());

    // resolve_backend / sample_storyboard_frames / ffmpeg helpers.
    assert!(umbra::resolve_backend(Backend::Cpu).is_ok());
    assert!(umbra::resolve_backend(Backend::Raster).is_ok());
    assert_eq!(
        umbra::sample_storyboard_frames(0, 20, 5),
        vec![0, 5, 10, 15, 20]
    );
    assert_eq!(umbra::sample_storyboard_frames(5, 1, 4), Vec::<u32>::new());
    assert_eq!(umbra::ffmpeg_available(), umbra::find_ffmpeg().is_some());
    let _ = std::fs::remove_dir_all(&dir);
}
