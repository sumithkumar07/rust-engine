//! Step 4 neural rendering: CPU inference path (same embedded weights
//! as GPU), DSL wiring, upscale caps, determinism, and PSNR sanity.
//! These run on machines with no GPU adapter — that is the point.

use umbra::{render, Backend, RenderOptions, SceneOptions};

const SCENE: &str = r#"
    camera main { pos [0, 1.5, 5.2]; target [0, 0.7, 0]; fov 45; }
    material floor_m { base [0.6, 0.6, 0.6]; roughness 0.85; }
    material back_m  { base [0.75, 0.35, 0.25]; roughness 0.9; }
    material cube_m  { base [0.25, 0.55, 0.9]; roughness 0.35; }
    part floor { mesh plane 14; material floor_m; }
    part back  { mesh box 8 4 0.3; material back_m; pos [0, 2.0, -2.2]; }
    part cube  { mesh box 1 1 1; material cube_m; pos [-1.0, 0.5, 0]; }
    light area_key { type area; shape rect [2.5, 2.5]; pos [-1.0, 3.8, 1.5]; rot [-70, -15, 0]; power 85; color [1.0, 0.96, 0.9]; }
"#;

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        / a.len().max(1) as f64;
    10.0 * (255.0 * 255.0 / mse.max(1e-6)).log10()
}

fn opts(samples: u32) -> RenderOptions {
    RenderOptions {
        width: Some(96),
        height: Some(64),
        samples: Some(samples),
        seed: Some(42),
        backend: Some(Backend::Cpu),
        ..Default::default()
    }
}

#[test]
fn cpu_neural_1x_2x_beat_raw_and_are_deterministic() {
    let scene_opts = SceneOptions::default();
    let raw = render(SCENE, &scene_opts, &opts(2)).unwrap();
    let reference = render(SCENE, &scene_opts, &opts(256)).unwrap();

    let mut neural_opts = opts(2);
    neural_opts.neural = true;
    let neural = render(SCENE, &scene_opts, &neural_opts).unwrap();
    assert_eq!(neural.backend, "cpu");
    assert!(neural.compiled.render.neural);
    assert_eq!(neural.framebuffer.rays, 96 * 64 * 2);
    assert_eq!(neural.framebuffer.non_finite_pixels, 0);

    let neural_again = render(SCENE, &scene_opts, &neural_opts).unwrap();
    assert_eq!(
        neural.framebuffer.rgb, neural_again.framebuffer.rgb,
        "CPU neural must be byte-identical across runs"
    );

    let mut atrous_opts = opts(2);
    atrous_opts.denoise = true;
    let atrous = render(SCENE, &scene_opts, &atrous_opts).unwrap();

    let p_raw = psnr(&raw.framebuffer.rgb, &reference.framebuffer.rgb);
    let p_neural = psnr(&neural.framebuffer.rgb, &reference.framebuffer.rgb);
    let p_atrous = psnr(&atrous.framebuffer.rgb, &reference.framebuffer.rgb);
    assert!(
        p_neural > p_raw + 1.5,
        "neural 1x should beat raw: {p_neural:.2} vs {p_raw:.2} dB"
    );
    assert!(
        p_neural > p_atrous - 1.0,
        "neural 1x should be in À-Trous territory or better: {p_neural:.2} vs {p_atrous:.2} dB"
    );

    // 2x: half-res trace (quarter rays), full-res output.
    let mut up_opts = opts(2);
    up_opts.upscale = Some(2);
    let up = render(SCENE, &scene_opts, &up_opts).unwrap();
    assert!(up.compiled.render.neural, "upscale 2 implies neural");
    assert_eq!(up.framebuffer.width, 96);
    assert_eq!(up.framebuffer.height, 64);
    assert_eq!(up.framebuffer.rays, 48 * 32 * 2);
    assert_eq!(up.framebuffer.non_finite_pixels, 0);
    let p_up = psnr(&up.framebuffer.rgb, &reference.framebuffer.rgb);
    assert!(
        p_up > p_raw + 1.0,
        "neural 2x should beat raw: {p_up:.2} vs {p_raw:.2} dB"
    );
}

#[test]
fn neural_dsl_keys_and_upscale_caps() {
    let scene_opts = SceneOptions::default();
    // DSL render keys wire through.
    let dsl_scene = format!("render {{ neural true; upscale 2; }}\n{SCENE}");
    let out = render(&dsl_scene, &scene_opts, &opts(2)).unwrap();
    assert!(out.compiled.render.neural);
    assert_eq!(out.compiled.render.upscale, 2);
    assert_eq!(out.framebuffer.rays, 48 * 32 * 2);

    // DSL upscale outside 1|2 is a scene diagnostic, not a panic.
    let bad_dsl = format!("render {{ upscale 3; }}\n{SCENE}");
    let err = render(&bad_dsl, &scene_opts, &opts(2)).unwrap_err();
    assert!(
        err.diagnostics().iter().any(|d| d.code == "SCN005"),
        "expected SCN005, got {:?}",
        err.diagnostics()
    );

    // Facade upscale outside 1|2 is a typed usage error (exit 5).
    let mut bad_opts = opts(2);
    bad_opts.upscale = Some(3);
    let err = render(SCENE, &scene_opts, &bad_opts).unwrap_err();
    assert_eq!(err.exit_code(), 5);
    assert!(err.diagnostics().iter().any(|d| d.code == "SCN005"));

    // Neural off by default: plain render is untouched.
    let plain = render(SCENE, &scene_opts, &opts(2)).unwrap();
    assert!(!plain.compiled.render.neural);
    assert_eq!(plain.compiled.render.upscale, 1);
}
