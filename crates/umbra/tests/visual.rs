//! Visual regression suite (hardening step 1).
//!
//! Six representative scenes rendered small (128x72, 8 spp, denoised,
//! fixed seed) and compared by exact SHA-256 of the RGB framebuffer.
//! The CPU backend is deterministic, so exact hashes are the strictest
//! possible gate: any change to geometry, materials, lighting,
//! sampling, denoising, or overlays that alters a pixel fails here.
//! When a change is intentional, regenerate with
//! `UMBRA_UPDATE_GOLDEN=1 cargo test --test visual -- --nocapture`,
//! eyeball the new renders, and update the hashes with justification
//! in the commit message (same policy as the Cornell golden).

use umbra::{render, sha256_hex, RenderOptions, SceneOptions};

fn render_hash(scene: &str, frame: f32) -> (String, [f64; 3]) {
    let opts = SceneOptions {
        frame: Some(frame),
        ..Default::default()
    };
    let ropts = RenderOptions {
        width: Some(128),
        height: Some(72),
        samples: Some(8),
        seed: Some(7),
        denoise: true,
        ..Default::default()
    };
    let out =
        render(scene, &opts, &ropts).unwrap_or_else(|e| panic!("render failed: {}", e.message()));
    let rgb = &out.framebuffer.rgb;
    assert_eq!(rgb.len(), 128 * 72 * 3);
    let mut mean = [0f64; 3];
    for px in rgb.as_chunks::<3>().0 {
        for c in 0..3 {
            mean[c] += f64::from(px[c]);
        }
    }
    let n = (rgb.len() / 3) as f64;
    for m in &mut mean {
        *m /= n;
    }
    (sha256_hex(rgb), mean)
}

fn check_golden(name: &str, scene: &str, frame: f32, expected: &str) {
    let (hash, mean) = render_hash(scene, frame);
    if std::env::var_os("UMBRA_UPDATE_GOLDEN").is_some() {
        println!("{name}: {hash} mean={mean:.1?}");
        return;
    }
    // Sanity: a golden must never be a black/blank frame.
    assert!(
        mean.iter().sum::<f64>() > 15.0,
        "{name}: frame looks blank (mean {mean:.1?})"
    );
    assert_eq!(
        hash, expected,
        "{name}: visual regression (mean {mean:.1?}); if intentional, \
         regenerate with UMBRA_UPDATE_GOLDEN=1 and justify in commit"
    );
}

const CORNELL: &str = r#"
scene "golden cornell" {
    render { width 128; height 72; samples 8; seed 7; tonemap "agx"; }
    camera main { pos [0, 1.0, 3.6]; target [0, 1.0, 0]; fov 42; }
    material white { base [0.73, 0.73, 0.73]; roughness 0.9; }
    material red { base [0.65, 0.05, 0.05]; roughness 0.9; }
    material green { base [0.12, 0.45, 0.09]; roughness 0.9; }
    material bulb { base [1, 1, 1]; emission [1, 0.95, 0.85]; emission_strength 8.0; }
    part floor { mesh box 2 0.1 2; material white; pos [0, -0.05, 0]; }
    part ceil { mesh box 2 0.1 2; material white; pos [0, 2.05, 0]; }
    part back { mesh box 2 2 0.1; material white; pos [0, 1, -1.05]; }
    part left { mesh box 0.1 2 2; material red; pos [-1.05, 1, 0]; }
    part right { mesh box 0.1 2 2; material green; pos [1.05, 1, 0]; }
    part lamp { mesh box 0.5 0.05 0.5; material bulb; pos [0, 1.97, 0]; }
    part block { mesh box 0.6 0.6 0.6; material white; pos [-0.3, 0.3, -0.2]; rot [0, 20, 0]; }
    part ball { mesh sphere 0.32; material white; pos [0.45, 0.32, 0.25]; }
}
"#;

const MECHANICAL: &str = r#"
scene "golden mechanical" {
    render { width 128; height 72; samples 8; seed 7; }
    camera main { pos [2.6, 2.0, 3.4]; target [0, 0.6, 0]; fov 40; }
    material steel { base [0.62, 0.65, 0.7]; roughness 0.32; metallic 0.9; }
    material brass { base [0.8, 0.58, 0.25]; roughness 0.38; metallic 0.85; }
    material dark { base [0.16, 0.17, 0.2]; roughness 0.6; metallic 0.4; }
    part base { mesh box 2.4 0.24 1.6; material dark; pos [0, 0.12, 0]; }
    part shaft { mesh cylinder 0.16 1.5; material steel; pos [-0.6, 0.99, 0]; }
    part collar { mesh cylinder 0.3 0.3; material brass; pos [-0.6, 0.55, 0]; }
    part gear { mesh cylinder 0.52 0.18; material brass; pos [0.45, 0.85, 0]; rot [90, 0, 0]; }
    part hub { mesh sphere 0.24; material steel; pos [0.45, 0.85, 0.12]; }
    part arm { mesh box 1.1 0.14 0.2; material steel; pos [0.1, 1.55, 0]; rot [0, 0, 18]; }
    light key { type area; shape rect [2, 2]; pos [2.5, 3.5, 2.5]; power 18.0; }
    light fill { type directional; direction [-0.5, -1, -0.3]; power 1.2; }
}
"#;

const CHARACTER: &str = r#"
scene "golden character" {
    render { width 128; height 72; samples 8; seed 7; fps 12; }
    camera main { pos [0, 1.5, 4.6]; target [0, 0.95, 0]; fov 42; }
    use set_day as set { }
    use robot as hero { pos [-0.4, 0, 0]; rot 65; color [0.85, 0.4, 0.15]; }
    play "hero" { clip walk; from 0; to 59; speed 0.9; move [0.8, 0, 0]; }
}
"#;

const SDF_PHYSICS: &str = r#"
scene "golden sdf physics" {
    render { width 128; height 72; samples 8; seed 7; fps 24; }
    camera main { pos [0, 2.2, 6.2]; target [0, 0.9, 0]; fov 45; }
    material floor_m { base [0.45, 0.45, 0.5]; roughness 0.8; }
    material sdf_m { base [0.2, 0.78, 0.72]; roughness 0.25; }
    material ball_m { base [0.95, 0.45, 0.15]; roughness 0.2; metallic 0.3; }
    material spark_m { base [1.0, 0.8, 0.25]; emission [1.0, 0.7, 0.2]; emission_strength 5.0; }
    part floor { mesh plane 14 14; material floor_m; }
    part creature { mesh sdf 32 sphere [0,0,0] 0.5 smooth_union 0.2 capsule [0,0,0] [0.7,0.5,0] 0.24 smooth_sub 0.08 box [0,0,0.45] [0.25,0.2,0.2]; material sdf_m; pos [-1.8, 0.65, 0]; manifold true; }
    part drop_a { mesh sphere 0.35; material ball_m; pos [0.0, 2.6, 0.0]; physics dynamic; restitution 0.75; velocity [0.6, 0, 0]; }
    part drop_b { mesh sphere 0.35; material ball_m; pos [0.55, 0.35, 0.0]; physics dynamic; restitution 0.75; }
    emitter fountain { shape tetra; size 0.04; material spark_m; pos [1.8, 0.15, 0]; dir [0, 1, 0]; spread 28; speed 4.2; rate 48; count 40; lifetime 20; }
    light sun { type directional; direction [-0.4, -1.0, -0.4]; power 3.2; }
}
"#;

const ASSET_SET: &str = r#"
scene "golden asset set" {
    render { width 128; height 72; samples 8; seed 7; }
    camera main { pos [0, 1.8, 6.4]; target [0, 1.0, 0]; fov 44; }
    use set_day as set { }
    use cottage as home { pos [-1.7, 0, -1.2]; rot 18; }
    use tree as oak { pos [1.9, 0, -0.8]; scale 1.15; }
    use lamp as lamp1 { pos [0.9, 0, 0.6]; }
    use alien as zib { pos [-0.2, 0, 0.4]; rot -20; }
    use signpost as sign { pos [-1.1, 0, 0.9]; rot 30; }
}
"#;

const OVERLAY: &str = r#"
scene "golden overlay" {
    render { width 128; height 72; samples 8; seed 7; fps 24; }
    camera main { pos [0, 1.2, 4.0]; target [0, 0.5, 0]; fov 45; }
    material floor_m { base [0.45, 0.45, 0.5]; roughness 0.8; }
    material hero_m { base [0.2, 0.7, 0.95]; roughness 0.25; }
    part floor { mesh plane 10; material floor_m; }
    part hero { mesh sphere 0.55; material hero_m; ground true; }
    light sun { type directional; direction [-0.4, -1.0, -0.4]; power 3.0; }
    overlay title { type title; text "ACT I"; color [1, 1, 1]; start_frame 0; end_frame 12; size 2; }
    overlay sub { type subtitle; text "Bounce"; start_frame 0; end_frame 12; align bottom; }
    overlay scope { type bars; size 2.39; }
}
"#;

#[test]
fn golden_cornell() {
    check_golden(
        "cornell",
        CORNELL,
        0.0,
        "766a459a8160aabb020173b4034abee0db9776023240249573b2b0f22b078a58",
    );
}

#[test]
fn golden_mechanical() {
    check_golden(
        "mechanical",
        MECHANICAL,
        0.0,
        "9e1fdbfafadf46e796743d2a3414367882e9f928f17e625abe1a1d3e73d4a3ff",
    );
}

#[test]
fn golden_character_walk() {
    check_golden(
        "character",
        CHARACTER,
        18.0,
        "7ddd6aeae37e4820bf5e2391311aa90f98064bc1bd9fe396f51b04c176c917f0",
    );
}

#[test]
fn golden_sdf_physics_particles() {
    check_golden(
        "sdf_physics",
        SDF_PHYSICS,
        18.0,
        "6cb327aeb33e4ab98bdfdf0264e28ed3aacb8d532cd24ee5244a4de79b5ee8ba",
    );
}

#[test]
fn golden_asset_set() {
    check_golden(
        "asset_set",
        ASSET_SET,
        0.0,
        "431d9bd600b3bd47976879fe8feeb4942f9b644511a9d5622ce6876985f9525a",
    );
}

#[test]
fn golden_overlay() {
    check_golden(
        "overlay",
        OVERLAY,
        6.0,
        "284d012f2a72aed1c7ed0e57e0fefc6bb88d24f8242ecf284cff7778950564ff",
    );
}
