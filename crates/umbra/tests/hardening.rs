//! Hardening step 1 tests: quality presets, seed modes, sequence cache.

use umbra::{
    parse_movie, render, render_frames, QualityPreset, RenderOptions, SceneOptions, SeedMode,
};

const TINY: &str = r#"
scene "tiny" {
    render { width 64; height 36; samples 4; seed 3; }
    camera main { pos [0, 1.2, 4]; target [0, 0.5, 0]; fov 45; }
    material m { base [0.8, 0.3, 0.2]; roughness 0.5; }
    part ball { mesh sphere 0.5; material m; ground true; }
    light sun { type directional; direction [-0.4, -1, -0.4]; power 3.0; }
}
"#;

#[test]
fn quality_presets_apply_and_explicit_overrides_win() {
    for (preset, w, h, spp) in [
        (QualityPreset::Preview, 480, 270, 16),
        (QualityPreset::Draft, 960, 540, 32),
        (QualityPreset::Final, 1280, 720, 128),
    ] {
        assert_eq!(preset.settings(), (w, h, spp, true));
        assert_eq!(QualityPreset::from_name(preset.as_str()), Some(preset));
    }
    assert_eq!(
        QualityPreset::from_name("review"),
        Some(QualityPreset::Draft)
    );
    assert_eq!(QualityPreset::from_name("ultra"), None);

    // Preset bundle reaches the compiled render settings...
    let out = render(
        TINY,
        &SceneOptions::default(),
        &RenderOptions {
            quality: Some(QualityPreset::Preview),
            width: Some(64),
            height: Some(36),
            samples: Some(2),
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("{}", e.message()));
    // ...but explicit width/height/samples override it, denoise stays on.
    assert_eq!(out.compiled.render.width, 64);
    assert_eq!(out.compiled.render.height, 36);
    assert_eq!(out.compiled.render.samples, 2);
    assert!(out.compiled.render.denoise);
}

fn seq_hashes(seed_mode: SeedMode, tag: &str) -> Vec<String> {
    let dir = std::env::temp_dir().join(format!("umbra_hardening_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ropts = RenderOptions {
        width: Some(96),
        height: Some(54),
        samples: Some(4),
        seed_mode,
        ..Default::default()
    };
    let out = render_frames(
        TINY,
        &SceneOptions::default(),
        &ropts,
        0..=3,
        &dir.join("f_{frame}.png"),
    )
    .unwrap_or_else(|e| panic!("{}", e.message()));
    let hashes: Vec<String> = out.frames.iter().map(|f| f.sha256.clone()).collect();
    let _ = std::fs::remove_dir_all(&dir);
    hashes
}

#[test]
fn stable_seed_mode_is_frame_identical_for_static_scene() {
    // Static scene + stable seed: every frame byte-identical (no boiling),
    // and the sequence cache path must not change results.
    let hashes = seq_hashes(SeedMode::Stable, "stable");
    assert_eq!(hashes.len(), 4);
    assert!(hashes.windows(2).all(|w| w[0] == w[1]), "{hashes:?}");
    // Deterministic across runs.
    assert_eq!(hashes, seq_hashes(SeedMode::Stable, "stable2"));
}

#[test]
fn temporal_seed_mode_varies_noise_per_frame() {
    let hashes = seq_hashes(SeedMode::Temporal, "temporal");
    assert!(
        hashes.windows(2).any(|w| w[0] != w[1]),
        "temporal seeds should decorrelate noise: {hashes:?}"
    );
    assert_eq!(hashes, seq_hashes(SeedMode::Temporal, "temporal2"));
}

#[test]
fn movie_dsl_quality_and_seed_mode_keys() {
    let dir = std::env::temp_dir().join(format!("umbra_hardening_movie_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("s.umbra"), TINY).unwrap();
    let parsed = parse_movie(
        "movie \"T\" { fps 12; quality draft; seed_mode stable; shot \"s\" { scene \"s.umbra\"; frames 0..11; } }",
        &dir,
    )
    .unwrap_or_else(|e| panic!("{}", e.message()));
    assert_eq!(parsed.quality, Some(QualityPreset::Draft));
    assert_eq!(parsed.seed_mode, Some(SeedMode::Stable));

    let bad = parse_movie(
        "movie \"T\" { quality ultra; shot \"s\" { scene \"s.umbra\"; frames 0..11; } }",
        &dir,
    );
    assert!(bad.is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
