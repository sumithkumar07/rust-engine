//! Phase D trust regressions: one strict contract, no silent audit cap,
//! grouped emitter lights, typed empty-range error.

use std::path::PathBuf;

use umbra::{check, render, render_frames, RenderOptions, SceneOptions, Severity};

fn mechanical_source() -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/mechanical.umbra");
    std::fs::read_to_string(path).expect("mechanical example exists")
}

fn strict_opts() -> SceneOptions {
    SceneOptions {
        strict: true,
        ..Default::default()
    }
}

#[test]
fn mechanical_strict_verdict_agrees_across_check_and_render() {
    let src = mechanical_source();

    // Non-strict: succeeds, but penetrations surface as top-level warnings.
    let report = check(&src, &SceneOptions::default()).expect("non-strict check ok");
    let warnings: Vec<_> = report
        .diagnostics
        .iter()
        .filter(|d| d.code == "SCN008" && d.severity == Severity::Warning)
        .collect();
    assert!(
        !warnings.is_empty(),
        "penetration warnings must surface non-strict, got {:?}",
        report.diagnostics
    );
    assert!(!report.audit.audit_truncated);

    // Strict check and strict render must agree (both reject).
    let check_err = check(&src, &strict_opts()).expect_err("strict check rejects");
    assert!(check_err.diagnostics().iter().any(|d| d.code == "SCN007"));

    let ropts = RenderOptions {
        width: Some(64),
        height: Some(48),
        samples: Some(1),
        ..Default::default()
    };
    let render_err = render(&src, &strict_opts(), &ropts).expect_err("strict render rejects");
    assert!(
        render_err.diagnostics().iter().any(|d| d.code == "SCN007"),
        "strict render must apply the spatial gate, got {:?}",
        render_err.diagnostics()
    );

    // Non-strict render succeeds and carries the same warnings.
    let out = render(&src, &SceneOptions::default(), &ropts).expect("non-strict render ok");
    assert!(out.diagnostics.iter().any(|d| d.code == "SCN008"));
}

#[test]
#[allow(clippy::reversed_empty_ranges)] // deliberately empty range under test
fn render_frames_empty_range_is_typed_error_not_panic() {
    let src = mechanical_source();
    let err = render_frames(
        &src,
        &SceneOptions::default(),
        &RenderOptions::default(),
        5..=2,
        std::path::Path::new("frame.png"),
    )
    .expect_err("empty range must error");
    assert_eq!(err.exit_code(), 5);
    assert!(err.diagnostics().iter().any(|d| d.code == "SCN005"));
}

#[test]
fn emissive_sphere_is_one_grouped_mesh_light() {
    let src = r#"scene "glow" {
        render { width 64; height 36; samples 4; seed 3; }
        camera main { pos [0, 1, 5]; target [0, 0.8, 0]; fov 40; }
        material floor { base [0.7, 0.7, 0.7]; roughness 0.9; }
        material bulb { base [1, 1, 1]; emission [1.0, 0.85, 0.6]; emission_strength 4.0; }
        part "floor" { mesh plane 10; material floor; }
        part "bulb" { mesh sphere 0.5; material bulb; pos [0, 1.2, 0]; }
        environment { color [0.02, 0.02, 0.03]; strength 1.0; }
    }"#;
    let report = check(src, &SceneOptions::default()).expect("check ok");
    let tris = report.compiled.stats.triangles;
    assert!(tris > 200, "sphere should have many triangles, got {tris}");
    assert_eq!(
        report.compiled.lights.len(),
        1,
        "one emissive mesh must compile to one grouped light, got {}",
        report.compiled.lights.len()
    );
    assert_eq!(report.compiled.stats.lights, 1);

    // Deterministic render with the grouped light.
    let ropts = RenderOptions {
        width: Some(64),
        height: Some(36),
        samples: Some(4),
        denoise: true,
        ..Default::default()
    };
    let a = render(src, &SceneOptions::default(), &ropts).expect("render a");
    let b = render(src, &SceneOptions::default(), &ropts).expect("render b");
    assert_eq!(a.framebuffer.rgb, b.framebuffer.rgb);
    assert!(
        a.quality.mean_luminance > 0.01,
        "bulb should light the floor"
    );
}

#[test]
fn audit_checks_pairs_beyond_former_128_part_cap() {
    // 140 separated boxes plus one overlapping pair placed last, so the
    // penetration involves parts beyond index 128.
    let mut src = String::from(
        r#"scene "many" {
        render { width 64; height 36; samples 1; seed 1; }
        camera main { pos [0, 30, 60]; target [0, 0, 0]; fov 40; }
        material m { base [0.8, 0.8, 0.8]; roughness 0.9; }
        part "floor" { mesh plane 200; material m; }
"#,
    );
    for i in 0..140 {
        let x = (i % 20) as f32 * 3.0 - 30.0;
        let z = (i / 20) as f32 * 3.0 - 10.0;
        src.push_str(&format!(
            "part \"p{i}\" {{ mesh box 1 1 1; material m; pos [{x}, 0.5, {z}]; }}\n"
        ));
    }
    src.push_str(
        "part \"late_a\" { mesh box 1 1 1; material m; pos [40, 0.5, 0]; }\n\
         part \"late_b\" { mesh box 1 1 1; material m; pos [40.4, 0.5, 0]; }\n\
         light key { type directional; direction [-0.5, -1, -0.5]; power 3; }\n\
         environment { color [0.2, 0.2, 0.2]; strength 1.0; }\n}",
    );
    let report = check(&src, &SceneOptions::default()).expect("check ok");
    assert!(report.audit.pair_total_parts > 128);
    assert!(!report.audit.audit_truncated);
    assert!(
        report.audit.issues.iter().any(|i| i.kind == "penetration"
            && i.parts.iter().any(|p| p == "late_a")
            && i.parts.iter().any(|p| p == "late_b")),
        "penetration beyond part 128 must be found: {:?}",
        report.audit.issues
    );
}

#[test]
fn cornell_shallow_contact_passes_strict_in_check_and_render() {
    // Cornell wall corners overlap 0.05m: inside the 0.1m intentional-
    // contact tolerance, so strict passes in both check and render,
    // while the SCN008 warnings still surface.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/cornell.umbra");
    let src = std::fs::read_to_string(path).expect("cornell example");
    let report = check(&src, &strict_opts()).expect("cornell strict check passes");
    assert!(
        report.diagnostics.iter().any(|d| d.code == "SCN008"),
        "shallow penetration warnings still surface under strict"
    );
    let ropts = RenderOptions {
        width: Some(64),
        height: Some(48),
        samples: Some(4),
        ..Default::default()
    };
    render(&src, &strict_opts(), &ropts).expect("cornell strict render passes");
}
