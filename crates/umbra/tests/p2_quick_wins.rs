//! P2 quick wins: image-description oracle for text-only agents.
use umbra::{render, RenderOptions, SceneOptions};

#[test]
fn description_oracle_reports_exposure_layout_and_colors() {
    let scene = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/cornell.umbra"
    ))
    .unwrap();
    let opts = RenderOptions {
        width: Some(96),
        height: Some(72),
        samples: Some(4),
        denoise: true,
        ..RenderOptions::default()
    };
    let out = render(&scene, &SceneOptions::default(), &opts).unwrap();
    let d = &out.description;
    assert!(!d.summary.is_empty(), "summary present");
    assert!(
        ["nearly_black", "dark", "balanced", "bright", "blown_out"].contains(&d.exposure),
        "exposure class: {}",
        d.exposure
    );
    assert_eq!(d.brightness_grid.len(), 9);
    assert!(!d.dominant_colors.is_empty());
    assert!(d.dominant_colors[0].0.starts_with('#'));
    assert!(
        !d.layout.is_empty(),
        "visible parts laid out by screen region: {}",
        d.summary
    );
    // Deterministic: same scene+seed, same description.
    let out2 = render(&scene, &SceneOptions::default(), &opts).unwrap();
    assert_eq!(d.summary, out2.description.summary);
}
