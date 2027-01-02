#![forbid(unsafe_code)]

use serde_json::Value;
use std::process::Command;

const EXAMPLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/cornell.umbra");
const MECHANICAL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/mechanical.umbra"
);

fn run_cli(args: &[&str]) -> (i32, Value) {
    let out = Command::new(env!("CARGO_BIN_EXE_umbra"))
        .args(args)
        .output()
        .unwrap();
    let code = out.status.code().unwrap_or(-1);
    let text = String::from_utf8_lossy(&out.stdout);
    let json: Value = serde_json::from_str(text.trim()).unwrap_or_else(|e| {
        panic!(
            "expected JSON on stdout for {args:?}, got {text:?}: {e}; stderr={}",
            String::from_utf8_lossy(&out.stderr)
        )
    });
    (code, json)
}

#[test]
fn check_and_info_report_valid_scene() {
    let (code, v) = run_cli(&["check", EXAMPLE, "--json"]);
    assert_eq!(code, 0);
    assert_eq!(v["schema"], "umbra/report/v1");
    // Phase D: Cornell wall corners interpenetrate 0.05m; that surfaces
    // as SCN008 warnings, so status is "warning", not a clean "ok".
    assert_eq!(v["status"], "warning");
    assert!(v["scene"]["triangles"].as_u64().unwrap() > 100);
    let (code, v) = run_cli(&["info", EXAMPLE, "--json"]);
    assert_eq!(code, 0);
    assert_eq!(v["scene"]["camera"], "main");
}

#[test]
fn render_preview_is_deterministic() {
    let out1 = std::env::temp_dir().join("umbra_cli_preview_1.png");
    let out2 = std::env::temp_dir().join("umbra_cli_preview_2.png");
    let (a, v1) = run_cli(&[
        "render",
        EXAMPLE,
        "--preview",
        "-o",
        out1.to_str().unwrap(),
        "--json",
    ]);
    let (b, v2) = run_cli(&[
        "render",
        EXAMPLE,
        "--preview",
        "-o",
        out2.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(a, 0);
    assert_eq!(b, 0);
    assert_eq!(v1["render"]["output_sha256"], v2["render"]["output_sha256"]);
    assert_eq!(v1["render"]["width"], 480);
    assert_eq!(v1["render"]["samples"], 16);
    let _ = std::fs::remove_file(&out1);
    let _ = std::fs::remove_file(&out2);
}

#[test]
fn stable_exit_codes() {
    let (code, v) = run_cli(&["check", "does_not_exist.umbra", "--json"]);
    assert_eq!(code, 3);
    assert_eq!(v["exit_code"], 3);
    assert_eq!(v["diagnostics"][0]["code"], "IO001");

    let bad = std::env::temp_dir().join("umbra_cli_bad.umbra");
    std::fs::write(&bad, "render { widht 640; }").unwrap();
    let (code, v) = run_cli(&["check", bad.to_str().unwrap(), "--json"]);
    assert_eq!(code, 2);
    assert_eq!(v["diagnostics"][0]["code"], "DSL002");
    let _ = std::fs::remove_file(&bad);

    let (code, v) = run_cli(&[
        "render",
        EXAMPLE,
        "--preview",
        "--backend",
        "bogus",
        "--json",
    ]);
    assert_eq!(code, 5);
    assert_eq!(v["exit_code"], 5);
}

#[test]
fn cornell_golden_and_thread_determinism() {
    let out1 = std::env::temp_dir().join("umbra_cli_golden_mt.png");
    let out2 = std::env::temp_dir().join("umbra_cli_golden_st.png");
    let (a, v1) = run_cli(&[
        "render",
        EXAMPLE,
        "--preview",
        "-o",
        out1.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(a, 0);
    assert_eq!(
        v1["render"]["output_sha256"],
        "ff62aa1c095bf6536d4737d383298db769a70767f0973e2f47a53fdf19bf6d27" // Phase D: grouped emissive-mesh light sampling changes the Cornell bulb draw sequence
    );

    let st_out = Command::new(env!("CARGO_BIN_EXE_umbra"))
        .env("RAYON_NUM_THREADS", "1")
        .args([
            "render",
            EXAMPLE,
            "--preview",
            "-o",
            out2.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(st_out.status.code(), Some(0));
    let v2: Value = serde_json::from_slice(&st_out.stdout).unwrap();
    assert_eq!(v1["render"]["output_sha256"], v2["render"]["output_sha256"]);

    let _ = std::fs::remove_file(&out1);
    let _ = std::fs::remove_file(&out2);
}

#[test]
fn mechanical_example_checks_and_renders() {
    let (code, v) = run_cli(&["check", MECHANICAL, "--json"]);
    assert_eq!(code, 0);
    // Phase D: assembled parts interpenetrate; SCN008 warnings surface
    // in top-level diagnostics, so status is "warning" (exit still 0).
    assert_eq!(v["status"], "warning");
    assert!(v["scene"]["triangles"].as_u64().unwrap() > 1000);

    let out = std::env::temp_dir().join("umbra_cli_mechanical.png");
    let (code, r) = run_cli(&[
        "render",
        MECHANICAL,
        "--preview",
        "-o",
        out.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, 0);
    assert_eq!(r["render"]["width"], 480);
    assert!(out.exists());
    let _ = std::fs::remove_file(&out);
}

#[test]
fn export_glb_and_import_roundtrip_via_cli() {
    let dir = std::env::temp_dir().join("umbra_cli_gltf_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let glb = dir.join("mechanical.glb");
    let (code, exp) = run_cli(&[
        "export",
        MECHANICAL,
        "--format",
        "glb",
        "-o",
        glb.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, 0);
    assert_eq!(exp["command"], "export");
    assert_eq!(exp["export"]["format"], "glb");
    assert!(exp["export"]["bytes"].as_u64().unwrap() > 100);
    assert!(glb.exists());

    let wrapper = dir.join("imported_scene.umbra");
    std::fs::write(
        &wrapper,
        r#"
        import "mechanical.glb" as mech;
        camera main { pos [2.2, 1.8, 3.0]; target [0, 0.35, 0]; fov 38; }
        instance "mech" { pos [0, 0, 0]; }
        light sun { type directional; direction [-1, -1, -1]; power 2.0; }
        "#,
    )
    .unwrap();

    let (code, chk) = run_cli(&["check", wrapper.to_str().unwrap(), "--json"]);
    assert_eq!(code, 0, "check failed: {chk}");
    assert!(chk["scene"]["triangles"].as_u64().unwrap() > 1000);

    let out = dir.join("imported_preview.png");
    let (code, rnd) = run_cli(&[
        "render",
        wrapper.to_str().unwrap(),
        "--preview",
        "-o",
        out.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, 0, "render failed: {rnd}");
    assert!(out.exists());

    let escaped = dir.join("escape.umbra");
    std::fs::write(
        &escaped,
        r#"
        import "../secret.glb" as bad;
        camera main { pos [0, 1, 3]; target [0, 0, 0]; }
        part "p" { mesh box 1 1 1; }
        light sun { type directional; direction [0, -1, 0]; power 1; }
        "#,
    )
    .unwrap();
    let (code, esc_rep) = run_cli(&["check", escaped.to_str().unwrap(), "--json"]);
    assert_eq!(code, 1);
    assert_eq!(esc_rep["diagnostics"][0]["code"], "IO005");

    let (code, fmt_rep) = run_cli(&["export", MECHANICAL, "--format", "bogusfmt", "--json"]);
    assert_eq!(code, 5);
    assert_eq!(fmt_rep["diagnostics"][0]["code"], "IO004");

    let (code, lim_rep) = run_cli(&["render", EXAMPLE, "--width", "99999", "--json"]);
    assert_eq!(code, 1);
    assert_eq!(lim_rep["diagnostics"][0]["code"], "SCN005");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn export_and_import_obj_and_stl_plus_textures_via_cli() {
    let dir = std::env::temp_dir().join("umbra_cli_phase12_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Export mechanical assembly to OBJ and STL
    let obj_path = dir.join("mech.obj");
    let (code, exp_obj) = run_cli(&[
        "export",
        MECHANICAL,
        "--format",
        "obj",
        "-o",
        obj_path.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, 0, "obj export failed: {exp_obj}");
    assert_eq!(exp_obj["export"]["format"], "obj");
    assert!(obj_path.exists());
    assert!(dir.join("mech.mtl").exists());

    let stl_path = dir.join("mech.stl");
    let (code, exp_stl) = run_cli(&[
        "export",
        MECHANICAL,
        "--format",
        "stl",
        "-o",
        stl_path.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, 0, "stl export failed: {exp_stl}");
    assert_eq!(exp_stl["export"]["format"], "stl");
    assert!(stl_path.exists());

    // 2. Write tiny PNG textures (albedo, roughness, normal)
    let albedo = dir.join("albedo.png");
    let rough = dir.join("rough.png");
    let normal = dir.join("normal.png");
    let pixels_albedo = vec![240u8, 60, 40, 40, 220, 60, 240, 60, 40, 40, 220, 60];
    let pixels_rough = vec![80u8, 80, 80, 180, 180, 180, 80, 80, 80, 180, 180, 180];
    let pixels_normal = vec![128u8, 128, 255, 160, 128, 230, 96, 128, 230, 128, 128, 255];
    umbra::write_png_rgb(albedo.to_str().unwrap(), 2, 2, &pixels_albedo).unwrap();
    umbra::write_png_rgb(rough.to_str().unwrap(), 2, 2, &pixels_rough).unwrap();
    umbra::write_png_rgb(normal.to_str().unwrap(), 2, 2, &pixels_normal).unwrap();

    // 3. Scene importing OBJ, STL, and PNG texture slots
    let scene_path = dir.join("phase12.umbra");
    std::fs::write(
        &scene_path,
        r#"
        import "mech.obj" as mech_obj;
        import "mech.stl" as mech_stl;
        camera main { pos [0, 2.2, 4.5]; target [0, 0.4, 0]; fov 42; }
        material tex_mat {
            base_texture "albedo.png";
            roughness_texture "rough.png";
            normal_texture "normal.png";
        }
        part "floor" { mesh plane 10; material tex_mat; }
        instance "mech_obj" { pos [-1.2, 0, 0]; scale [0.7, 0.7, 0.7]; }
        instance "mech_stl" { pos [1.2, 0, 0]; scale [0.7, 0.7, 0.7]; material tex_mat; }
        light sun { type directional; direction [-0.5, -1.0, -0.4]; power 3.0; }
        "#,
    )
    .unwrap();

    let out_png = dir.join("phase12_preview.png");
    let (code, rep) = run_cli(&[
        "render",
        scene_path.to_str().unwrap(),
        "--preview",
        "-o",
        out_png.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, 0, "phase 1.2 render failed: {rep}");
    assert!(out_png.exists());

    // 4. Reject escaping texture paths
    let bad_tex = dir.join("bad_tex.umbra");
    std::fs::write(
        &bad_tex,
        r#"
        camera main { pos [0, 1, 3]; target [0, 0, 0]; }
        material m { base_texture "../secret.png"; }
        part "p" { mesh plane 4; material m; }
        light sun { type directional; direction [0, -1, 0]; power 2; }
        "#,
    )
    .unwrap();
    let (code, bad_rep) = run_cli(&["check", bad_tex.to_str().unwrap(), "--json"]);
    assert_eq!(code, 1);
    assert_eq!(bad_rep["diagnostics"][0]["code"], "IO005");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn animation_frame_and_frames_sequence_render_deterministically() {
    let dir = std::env::temp_dir().join("umbra_anim_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let scene_path = dir.join("anim.umbra");
    std::fs::write(
        &scene_path,
        r#"
        camera main { pos [0, 1.5, 5]; target [0, 0.5, 0]; fov 42; }
        material floor_mat { base [0.7, 0.7, 0.7]; }
        material hero_mat { base [0.9, 0.2, 0.15]; metallic 0.3; roughness 0.25; }
        part "floor" { mesh plane 12; material floor_mat; }
        part "hero" { mesh box 1 1 1; material hero_mat; pos [-1.5, 0.5, 0]; }
        animate "hero" {
            interpolation linear;
            pos 0 [-1.5, 0.5, 0];
            pos 2 [1.5, 0.5, 0];
            rot 0 [0, 0, 0];
            rot 2 [0, 90, 0];
        }
        light sun { type directional; direction [-0.4, -1.0, -0.3]; power 3.0; }
        "#,
    )
    .unwrap();

    let f0 = dir.join("single_0.png");
    let f2 = dir.join("single_2.png");
    let (c0, r0) = run_cli(&[
        "render",
        scene_path.to_str().unwrap(),
        "--width",
        "120",
        "--height",
        "80",
        "--samples",
        "4",
        "--frame",
        "0",
        "-o",
        f0.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c0, 0, "{r0}");
    let (c2, r2) = run_cli(&[
        "render",
        scene_path.to_str().unwrap(),
        "--width",
        "120",
        "--height",
        "80",
        "--samples",
        "4",
        "--frame",
        "2",
        "-o",
        f2.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c2, 0, "{r2}");
    assert_ne!(r0["render"]["output_sha256"], r2["render"]["output_sha256"]);

    let seq_base = dir.join("seq.png");
    let (cs, rs) = run_cli(&[
        "render",
        scene_path.to_str().unwrap(),
        "--width",
        "120",
        "--height",
        "80",
        "--samples",
        "4",
        "--frames",
        "0:2",
        "-o",
        seq_base.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cs, 0, "{rs}");
    let frames = rs["render"]["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0]["output_sha256"], r0["render"]["output_sha256"]);
    assert_eq!(frames[2]["output_sha256"], r2["render"]["output_sha256"]);
    assert!(dir.join("seq_0001.png").exists());

    let (c_bad1, r_bad1) = run_cli(&[
        "render",
        scene_path.to_str().unwrap(),
        "--frames",
        "5:2",
        "--json",
    ]);
    assert_eq!(c_bad1, 5);
    assert_eq!(r_bad1["diagnostics"][0]["code"], "SCN005");

    let (c_bad2, r_bad2) = run_cli(&[
        "render",
        scene_path.to_str().unwrap(),
        "--frames",
        "0:5000",
        "--json",
    ]);
    assert_eq!(c_bad2, 5);
    assert_eq!(r_bad2["diagnostics"][0]["code"], "SCN005");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gpu_and_gpu_raster_backends_render_or_fail_cleanly() {
    for backend in ["gpu", "gpu-raster"] {
        let out = std::env::temp_dir().join(format!("umbra_cli_{backend}.png"));
        let _ = std::fs::remove_file(&out);
        let (code, rep) = run_cli(&[
            "render",
            EXAMPLE,
            "--width",
            "64",
            "--height",
            "48",
            "--samples",
            "4",
            "--backend",
            backend,
            "-o",
            out.to_str().unwrap(),
            "--json",
        ]);
        assert!(
            code == 0 || code == 4,
            "unexpected exit code {code} for {backend}: {rep}"
        );
        if code == 0 {
            assert_eq!(rep["render"]["backend"], backend);
            assert!(out.exists());
        } else {
            assert_eq!(rep["diagnostics"][0]["code"], "RND003");
        }
        let _ = std::fs::remove_file(&out);
    }
}

#[test]
fn csg_modeling_manifold_check_3mf_export_and_preview_work() {
    let dir = std::env::temp_dir().join("umbra_phase2_mech");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let scene_path = dir.join("bracket.umbra");
    std::fs::write(
        &scene_path,
        r#"
        camera main { pos [0, 2.5, 4.2]; target [0.3, 0.5, 0]; fov 42; }
        material steel {
            metallic 0.85;
            roughness 0.28;
            node base noise 6.0 [0.78, 0.80, 0.84] [0.60, 0.63, 0.68];
            node bump noise 12.0 0.02;
        }
        part "floor" { mesh plane 10; pos [0, -0.01, 0]; }
        part "bore" { mesh box 0.6 2.0 0.6; pos [0.5, 0.6, 0.0]; visible false; }
        part "plate" {
            mesh box 1.8 0.8 1.2;
            pos [0.3, 0.4, 0.0];
            subtract "bore";
            bevel 0.04;
            manifold true;
            check_self_intersection true;
            material steel;
        }
        light sun { type directional; direction [-0.5, -1.0, -0.4]; power 3.0; }
        "#,
    )
    .unwrap();

    let out_3mf = dir.join("bracket.3mf");
    let (ce, re) = run_cli(&[
        "export",
        scene_path.to_str().unwrap(),
        "--format",
        "3mf",
        "-o",
        out_3mf.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(ce, 0, "3mf export failed: {re}");
    assert_eq!(re["export"]["format"], "3mf");
    assert!(out_3mf.exists());

    let out_png = dir.join("bracket_preview.png");
    let (cr, rr) = run_cli(&[
        "render",
        scene_path.to_str().unwrap(),
        "--preview",
        "-o",
        out_png.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cr, 0, "render failed: {rr}");
    assert!(out_png.exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn usd_export_and_import_roundtrip_via_cli() {
    let dir = std::env::temp_dir().join("umbra_usd_cli_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let usda = dir.join("mech.usda");
    let usdc = dir.join("mech.usdc");
    let (ca, ra) = run_cli(&[
        "export",
        MECHANICAL,
        "--format",
        "usda",
        "-o",
        usda.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(ca, 0, "{ra}");
    assert!(usda.exists());

    let (cc, rc) = run_cli(&[
        "export",
        MECHANICAL,
        "--format",
        "usdc",
        "-o",
        usdc.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cc, 0, "{rc}");
    assert!(usdc.exists());

    let scene = dir.join("roundtrip_usd.umbra");
    std::fs::write(
        &scene,
        r#"
        import "mech.usda" as part_a;
        import "mech.usdc" as part_c;
        camera main { pos [0, 2.0, 5.0]; target [0, 0.3, 0]; }
        instance "part_a" { pos [-1.2, 0, 0]; }
        instance "part_c" { pos [1.2, 0, 0]; }
        light sun { type directional; direction [-0.4, -1.0, -0.3]; power 3; }
        "#,
    )
    .unwrap();
    let (ci, ri) = run_cli(&["check", scene.to_str().unwrap(), "--json"]);
    assert_eq!(ci, 0, "{ri}");
    assert!(ri["scene"]["triangles"].as_u64().unwrap() > 100);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase3_raster_rig_plugin_pack_and_batch_work() {
    let dir = std::env::temp_dir().join("umbra_phase3_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let rig_scene = dir.join("rigged.umbra");
    std::fs::write(
        &rig_scene,
        r#"
        camera main { pos [0, 1.5, 4.5]; target [0, 1.0, 0]; }
        skeleton spine {
            bone root none [0, 0, 0] [0, 0, 0];
            bone tip root [0, 1.2, 0] [0, 0, 0];
        }
        part "stalk" {
            mesh cylinder 0.25 2.0;
            pos [0, 1.0, 0];
            skeleton spine;
            skin auto;
            morph bend [0.4, 0, 0];
        }
        animate "spine.tip" { rot 0 [0, 0, 0]; rot 10 [0, 0, 60]; }
        animate "stalk" { morph bend 0 0.0; morph bend 10 1.0; }
        light sun { type directional; direction [-0.4, -1.0, -0.3]; power 3.0; }
        "#,
    )
    .unwrap();

    let out_raster = dir.join("raster.png");
    let (cr, rr) = run_cli(&[
        "render",
        rig_scene.to_str().unwrap(),
        "--width",
        "96",
        "--height",
        "64",
        "--backend",
        "raster",
        "--frame",
        "10",
        "--post-pass",
        "bloom",
        "--post-pass",
        "vignette",
        "-o",
        out_raster.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cr, 0, "{rr}");
    assert_eq!(rr["render"]["backend"], "raster");
    assert!(out_raster.exists());

    let pkg_path = dir.join("rigged.upkg");
    let (cp, rp) = run_cli(&[
        "pack",
        rig_scene.to_str().unwrap(),
        "-o",
        pkg_path.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cp, 0, "{rp}");
    assert!(pkg_path.exists());
    let unpacked = dir.join("unpacked");
    let ru =
        umbra::verify_and_unpack(pkg_path.to_str().unwrap(), unpacked.to_str().unwrap()).unwrap();
    assert_eq!(ru.bundle_sha256, rp["package"]["bundle_sha256"]);

    let batch_dir = dir.join("batch_out");
    let (cb, rb) = run_cli(&[
        "batch",
        EXAMPLE,
        rig_scene.to_str().unwrap(),
        "--width",
        "64",
        "--height",
        "48",
        "--samples",
        "2",
        "-o",
        batch_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cb, 0, "{rb}");
    assert_eq!(rb["batch"]["count"], 2);
    assert!(batch_dir.join("cornell.png").exists());
    assert!(batch_dir.join("rigged.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase4_sky_fog_dispersion_restir_and_formats_work() {
    let dir = std::env::temp_dir().join("umbra_phase4_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let scene = dir.join("prism_sky.umbra");
    std::fs::write(
        &scene,
        r#"
        camera main { pos [0, 1.5, 4.5]; target [0, 0.5, 0]; fov 42; }
        material prism { base [0.96, 0.98, 1.0]; roughness 0.04; ior 1.52; transmission 0.95; dispersion 0.7; }
        material floor { base [0.75, 0.75, 0.78]; roughness 0.7; }
        part "ground" { mesh plane 12; material floor; }
        part "gem" { mesh sphere 0.55; material prism; pos [0, 0.55, 0]; }
        light p1 { type point; pos [-2, 2.5, 1]; power 40; }
        light p2 { type point; pos [2, 2.5, 1]; power 40; }
        environment { sky true; sun_direction [0.4, 0.6, 0.3]; turbidity 2.5; fog_density 0.02; }
        "#,
    )
    .unwrap();

    let out_png = dir.join("sky.png");
    let (cr, rr) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--width",
        "80",
        "--height",
        "60",
        "--samples",
        "6",
        "--restir",
        "-o",
        out_png.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cr, 0, "{rr}");
    assert!(out_png.exists());

    for (fmt, ext) in [("ply", "ply"), ("fbx", "fbx"), ("abc", "abc")] {
        let out_asset = dir.join(format!("mesh.{ext}"));
        let (ce, re) = run_cli(&[
            "export",
            MECHANICAL,
            "--format",
            fmt,
            "-o",
            out_asset.to_str().unwrap(),
            "--json",
        ]);
        assert_eq!(ce, 0, "export {fmt} failed: {re}");
        assert!(out_asset.exists());
    }

    let imp_scene = dir.join("import_phase4.umbra");
    std::fs::write(
        &imp_scene,
        r#"
        import "mesh.ply" as m_ply;
        import "mesh.fbx" as m_fbx;
        import "mesh.abc" as m_abc;
        camera main { pos [0, 2.0, 5.5]; target [0, 0.4, 0]; }
        instance "m_ply" { pos [-1.5, 0, 0]; }
        instance "m_fbx" { pos [0.0, 0, 0]; }
        instance "m_abc" { pos [1.5, 0, 0]; }
        light sun { type directional; direction [0, -1, 0]; power 3; }
        "#,
    )
    .unwrap();
    let (cc, rc) = run_cli(&["check", imp_scene.to_str().unwrap(), "--json"]);
    assert_eq!(cc, 0, "phase 4 format roundtrip check failed: {rc}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v1_workflows_external_gltf_cpu_only_and_anim_repeatability() {
    let dir = std::env::temp_dir().join("umbra_v1_workflow_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Construct a realistic standalone glTF 2.0 asset (separate .bin + hierarchical parent/child + TEXCOORD_0 + normals + KHR_materials_emissive_strength)
    let mut bin = Vec::new();
    let tri_verts = [
        [0.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [0.0, 0.0, 0.5],
    ];
    let tri_norms = [
        [0.0f32, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ];
    let tri_uvs = [[0.0f32, 0.0], [1.0, 0.0], [0.5, 1.0], [0.5, 0.5]];
    let indices = [0u16, 1, 2, 0, 1, 3, 1, 2, 3, 2, 0, 3];
    for p in tri_verts {
        for f in p {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let norm_off = bin.len();
    for n in tri_norms {
        for f in n {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let uv_off = bin.len();
    for uv in tri_uvs {
        for f in uv {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let idx_off = bin.len();
    for idx in indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    std::fs::write(dir.join("external_asset.bin"), &bin).unwrap();

    let gltf_json = serde_json::json!({
        "asset": { "version": "2.0", "generator": "ExternalDCC-v1" },
        "buffers": [{ "uri": "external_asset.bin", "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": norm_off },
            { "buffer": 0, "byteOffset": norm_off, "byteLength": uv_off - norm_off },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": idx_off - uv_off },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": bin.len() - idx_off }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5123, "count": 12, "type": "SCALAR" }
        ],
        "materials": [{
            "name": "BeaconMat",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.9, 0.45, 0.15, 1.0],
                "metallicFactor": 0.2,
                "roughnessFactor": 0.35
            },
            "emissiveFactor": [0.5, 0.25, 0.05],
            "extensions": { "KHR_materials_emissive_strength": { "emissiveStrength": 2.0 } }
        }],
        "meshes": [{
            "name": "TetraBeacon",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                "indices": 3,
                "material": 0
            }]
        }],
        "nodes": [
            { "name": "RigRoot", "translation": [0.0, 0.2, 0.0], "children": [1] },
            { "name": "Beacon", "mesh": 0, "rotation": [0.0, 0.3826834, 0.0, 0.9238795] }
        ],
        "scenes": [{ "nodes": [0] }]
    });
    std::fs::write(
        dir.join("external_asset.gltf"),
        serde_json::to_string_pretty(&gltf_json).unwrap(),
    )
    .unwrap();

    // 2. Import -> model/CSG -> animate -> check -> CPU single-thread & multi-thread deterministic render -> repeatable --frames 0:2
    let scene_path = dir.join("workflow.umbra");
    std::fs::write(
        &scene_path,
        r#"
        import "external_asset.gltf" as ext;
        camera main { pos [0, 1.8, 4.5]; target [0, 0.5, 0]; fov 45; }
        material alloy { base [0.75, 0.78, 0.82]; metallic 0.8; roughness 0.25; }
        part "floor" { mesh plane 10; }
        part "hole" { mesh box 0.4 2.0 0.4; pos [-1.0, 0.4, 0.0]; visible false; }
        part "mount" { mesh box 1.2 0.6 1.0; pos [-1.0, 0.3, 0.0]; subtract "hole"; bevel 0.03; manifold true; material alloy; }
        instance "ext" { pos [0.8, 0.0, 0.0]; }
        animate "ext" {
            interpolation linear;
            pos 0 [0.8, 0.0, 0.0];
            pos 2 [1.4, 0.3, 0.0];
        }
        light sun { type directional; direction [-0.4, -1.0, -0.3]; power 3.0; }
        "#,
    )
    .unwrap();

    let (cc, rc) = run_cli(&["check", scene_path.to_str().unwrap(), "--json"]);
    assert_eq!(cc, 0, "workflow check failed: {rc}");

    // Export .glb and validate binary GLB container spec strictly (header, chunk alignment, accessors, KHR extensions)
    let glb_out = dir.join("workflow.glb");
    let (cg, rg) = run_cli(&[
        "export",
        scene_path.to_str().unwrap(),
        "--format",
        "glb",
        "-o",
        glb_out.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cg, 0, "glb export failed: {rg}");
    let glb_bytes = std::fs::read(&glb_out).unwrap();
    assert_eq!(&glb_bytes[0..4], b"glTF");
    assert_eq!(u32::from_le_bytes(glb_bytes[4..8].try_into().unwrap()), 2);
    assert_eq!(
        u32::from_le_bytes(glb_bytes[8..12].try_into().unwrap()) as usize,
        glb_bytes.len()
    );
    let json_len = u32::from_le_bytes(glb_bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!(&glb_bytes[16..20], b"JSON");
    assert_eq!(json_len % 4, 0);
    let doc: Value = serde_json::from_slice(&glb_bytes[20..20 + json_len]).unwrap();
    assert_eq!(doc["asset"]["version"], "2.0");
    assert!(doc["extensionsUsed"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e == "KHR_lights_punctual"));

    // Verify USDA structure
    let usda_out = dir.join("workflow.usda");
    let (cu, _) = run_cli(&[
        "export",
        scene_path.to_str().unwrap(),
        "--format",
        "usda",
        "-o",
        usda_out.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cu, 0);
    let usda_text = std::fs::read_to_string(&usda_out).unwrap();
    assert!(usda_text.starts_with("#usda 1.0"));
    assert!(usda_text.contains("UsdPreviewSurface"));

    // CPU-only determinism across RAYON_NUM_THREADS=1 vs default threads
    let cpu_mt = dir.join("cpu_mt.png");
    let cpu_st = dir.join("cpu_st.png");
    let (cm, rm) = run_cli(&[
        "render",
        scene_path.to_str().unwrap(),
        "--width",
        "96",
        "--height",
        "64",
        "--samples",
        "4",
        "--backend",
        "cpu",
        "-o",
        cpu_mt.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cm, 0, "{rm}");
    let st_out = Command::new(env!("CARGO_BIN_EXE_umbra"))
        .env("RAYON_NUM_THREADS", "1")
        .args([
            "render",
            scene_path.to_str().unwrap(),
            "--width",
            "96",
            "--height",
            "64",
            "--samples",
            "4",
            "--backend",
            "cpu",
            "-o",
            cpu_st.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(st_out.status.code(), Some(0));
    let rs: Value = serde_json::from_slice(&st_out.stdout).unwrap();
    assert_eq!(rm["render"]["output_sha256"], rs["render"]["output_sha256"]);

    // Repeatable animation sequence --frames 0:2 across two runs
    let seq1 = dir.join("seq1.png");
    let seq2 = dir.join("seq2.png");
    let (c1, r1) = run_cli(&[
        "render",
        scene_path.to_str().unwrap(),
        "--width",
        "80",
        "--height",
        "60",
        "--samples",
        "2",
        "--frames",
        "0:2",
        "-o",
        seq1.to_str().unwrap(),
        "--json",
    ]);
    let (c2, r2) = run_cli(&[
        "render",
        scene_path.to_str().unwrap(),
        "--width",
        "80",
        "--height",
        "60",
        "--samples",
        "2",
        "--frames",
        "0:2",
        "-o",
        seq2.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c1, 0);
    assert_eq!(c2, 0);
    let f1 = r1["render"]["frames"].as_array().unwrap();
    let f2 = r2["render"]["frames"].as_array().unwrap();
    assert_eq!(f1.len(), 3);
    for idx in 0..3 {
        assert_eq!(f1[idx]["output_sha256"], f2[idx]["output_sha256"]);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn usda_and_glb_reverse_roundtrip_preserves_lights_and_materials() {
    let dir = std::env::temp_dir().join("umbra_reverse_roundtrip_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mech_glb = dir.join("mech.glb");
    let mech_usda = dir.join("mech.usda");
    assert_eq!(
        run_cli(&[
            "export",
            MECHANICAL,
            "--format",
            "glb",
            "-o",
            mech_glb.to_str().unwrap(),
            "--json"
        ])
        .0,
        0
    );
    assert_eq!(
        run_cli(&[
            "export",
            MECHANICAL,
            "--format",
            "usda",
            "-o",
            mech_usda.to_str().unwrap(),
            "--json"
        ])
        .0,
        0
    );

    let re_glb = dir.join("re_glb.umbra");
    std::fs::write(
        &re_glb,
        r#"
        import "mech.glb" as mech;
        camera main { pos [2.2, 1.8, 3.0]; target [0.0, 0.35, 0.0]; fov 38; }
        instance "mech" {}
        "#,
    )
    .unwrap();
    let (cg, rg) = run_cli(&["check", re_glb.to_str().unwrap(), "--json"]);
    assert_eq!(cg, 0, "GLB reverse import check failed: {rg}");
    assert_eq!(
        rg["scene"]["lights"], 2,
        "GLB roundtrip should preserve 2 lights"
    );

    let re_usda = dir.join("re_usda.umbra");
    std::fs::write(
        &re_usda,
        r#"
        import "mech.usda" as mech;
        camera main { pos [2.2, 1.8, 3.0]; target [0.0, 0.35, 0.0]; fov 38; }
        instance "mech" {}
        "#,
    )
    .unwrap();
    let (cu, ru) = run_cli(&["check", re_usda.to_str().unwrap(), "--json"]);
    assert_eq!(cu, 0, "USDA reverse import check failed: {ru}");
    assert_eq!(
        ru["scene"]["lights"], 2,
        "USDA roundtrip should preserve 2 lights"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn spec_and_spatial_plus_strict_render_oracle_work() {
    let (spec_code, spec_v) = run_cli(&["spec", "--json"]);
    assert_eq!(spec_code, 0);
    assert_eq!(spec_v["schema"], "umbra/spec/v1");
    assert!(spec_v["tokens_est"].as_u64().unwrap() < 900);
    assert!(spec_v["spec"].as_str().unwrap().contains("camera <name>"));

    // Valid scene passes strict render and returns spatial + quality telemetry.
    let dir = std::env::temp_dir().join("umbra_p1_oracle_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let valid_png = dir.join("valid_strict.png");
    let (code, v) = run_cli(&[
        "render",
        EXAMPLE,
        "--preview",
        "--strict",
        "-o",
        valid_png.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, 0, "valid cornell strict render failed: {v}");
    assert!(v["scene"]["audit"]["visible_hero_parts"].as_u64().unwrap() >= 2);
    assert_eq!(v["render"]["quality"]["strict_passed"], true);
    assert_eq!(v["render"]["quality"]["non_finite_pixels"], 0);
    assert!(v["render"]["quality"]["luma_p50"].as_f64().unwrap() > 0.05);

    // Intersecting + near-miss + floating parts show up in check audit JSON.
    let spatial_scene = dir.join("spatial.umbra");
    std::fs::write(
        &spatial_scene,
        r#"
        camera main { pos [0, 1.5, 5]; target [0, 0.5, 0]; }
        material m { base [0.7, 0.7, 0.7]; }
        part "floor"   { mesh plane 8; material m; }
        part "a"       { mesh box 1 1 1; material m; pos [0, 0.5, 0]; }
        part "b"       { mesh box 1 1 1; material m; pos [0.5, 0.5, 0]; }
        part "near"    { mesh box 1 1 1; material m; pos [1.505, 0.5, 0]; }
        part "floater" { mesh box 0.4 0.4 0.4; material m; pos [-2, 1.5, 0]; }
        light sun { type directional; direction [0, -1, 0]; power 2; }
        "#,
    )
    .unwrap();
    let (c_chk, r_chk) = run_cli(&["check", spatial_scene.to_str().unwrap(), "--json"]);
    assert_eq!(c_chk, 0);
    let issues = r_chk["scene"]["audit"]["issues"].as_array().unwrap();
    assert!(
        issues.iter().any(|i| i["kind"] == "penetration"),
        "expected penetration issue: {issues:?}"
    );
    assert!(
        issues.iter().any(|i| i["kind"] == "near_miss"),
        "expected near_miss issue: {issues:?}"
    );
    assert!(
        issues.iter().any(|i| i["kind"] == "floating"),
        "expected floating issue: {issues:?}"
    );
    // Strict check rejects penetration.
    let (c_strict, _) = run_cli(&[
        "check",
        spatial_scene.to_str().unwrap(),
        "--strict",
        "--json",
    ]);
    assert_eq!(c_strict, 1);

    // Pitch-black scene fails render --strict with RND005.
    let dark_scene = dir.join("dark.umbra");
    std::fs::write(
        &dark_scene,
        r#"
        camera main { pos [0, 1.5, 4]; target [0, 0.5, 0]; }
        material m { base [0.8, 0.8, 0.8]; }
        part "box" { mesh box 1 1 1; material m; pos [0, 0.5, 0]; }
        light l { type point; pos [0, 2, 0]; power 0; }
        environment { color [0, 0, 0]; strength 0; }
        "#,
    )
    .unwrap();
    let dark_png = dir.join("dark.png");
    let (c_dark, r_dark) = run_cli(&[
        "render",
        dark_scene.to_str().unwrap(),
        "--width",
        "64",
        "--height",
        "48",
        "--samples",
        "4",
        "--strict",
        "-o",
        dark_png.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c_dark, 1, "expected strict black failure: {r_dark}");
    assert_eq!(r_dark["render"]["quality"]["strict_passed"], false);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn priority2_vars_alignment_and_exposure_work() {
    let dir = std::env::temp_dir().join("umbra_p2_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let scene = dir.join("stacked.umbra");
    std::fs::write(
        &scene,
        r#"
        let base_w = 2.0;
        let base_h = 0.4;
        camera main { pos [0, 1.8, 4.5]; target [0, 0.8, 0]; fov 42; }
        material m { base [0.75, 0.75, 0.75]; roughness 0.8; }
        part "floor" { mesh plane 10; material m; }
        part "plinth" { mesh box base_w base_h base_w; ground true; material m; }
        part "pillar" { mesh cylinder 0.35 base_h*3.0; on "plinth.top"; material m; }
        light sun { type directional; direction [-0.3, -1.0, -0.4]; power 3.0; }
        "#,
    )
    .unwrap();

    let (chk_code, chk_v) = run_cli(&["check", scene.to_str().unwrap(), "--strict", "--json"]);
    assert_eq!(chk_code, 0, "stacked scene failed strict check: {chk_v}");

    let low_ev = dir.join("low_ev.png");
    let high_ev = dir.join("high_ev.png");
    let raster_ev = dir.join("raster_ev.png");
    let (c_lo, r_lo) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--width",
        "80",
        "--height",
        "60",
        "--samples",
        "8",
        "--exposure",
        "-2.0",
        "-o",
        low_ev.to_str().unwrap(),
        "--json",
    ]);
    let (c_hi, r_hi) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--width",
        "80",
        "--height",
        "60",
        "--samples",
        "8",
        "--exposure",
        "2.0",
        "-o",
        high_ev.to_str().unwrap(),
        "--json",
    ]);
    let (c_ra, r_ra) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--width",
        "80",
        "--height",
        "60",
        "--backend",
        "raster",
        "--exposure",
        "2.0",
        "-o",
        raster_ev.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c_lo, 0);
    assert_eq!(c_hi, 0);
    assert_eq!(c_ra, 0);
    assert!(
        r_hi["render"]["quality"]["mean_luminance"]
            .as_f64()
            .unwrap()
            > r_lo["render"]["quality"]["mean_luminance"]
                .as_f64()
                .unwrap()
                + 0.25,
        "exposure +2 vs -2 should clearly brighten output: lo={r_lo} hi={r_hi}"
    );
    assert!((r_ra["render"]["exposure"].as_f64().unwrap() - 2.0).abs() < 1e-4);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn schema_flag() {
    let (code, v) = run_cli(&["--schema", "--json"]);
    assert_eq!(code, 0);
    assert_eq!(v["schema"], "umbra/report/v1");
}

#[test]
fn mcp_stdio_and_warm_worker_modes_work() {
    use std::io::Write;
    use std::process::Stdio;

    let dir = std::env::temp_dir().join(format!("umbra_mcp_worker_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let script = r#"
        camera main { pos [0, 1.4, 3.8]; target [0, 0.5, 0]; fov 45; }
        material m { base [0.85, 0.35, 0.2]; roughness 0.4; }
        material g { base [0.5, 0.5, 0.5]; roughness 0.8; }
        part floor { mesh plane 8 8; material g; }
        part box_a { mesh box 1 1 1; material m; ground true; }
        light sun { type directional; direction [-0.5, -1.0, -0.4]; power 3.5; }
    "#;

    // 1. Real stdio MCP JSON-RPC 2.0 session
    let mcp_png = dir.join("mcp.png");
    let mcp_glb = dir.join("mcp.glb");
    let mcp_story = dir.join("mcp_story.png");
    let mcp_seq = dir.join("mcp_seq.png");
    let mut mcp_child = std::process::Command::new(env!("CARGO_BIN_EXE_umbra"))
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = mcp_child.stdin.as_mut().unwrap();
        let reqs = vec![
            serde_json::json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
            serde_json::json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
            serde_json::json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"umbra_spec","arguments":{}}}),
            serde_json::json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"umbra_check","arguments":{"script":script,"strict":true}}}),
            serde_json::json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"umbra_render","arguments":{"script":script,"out_path":mcp_png,"width":64,"height":48,"samples":4,"backend":"cpu"}}}),
            serde_json::json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"umbra_export","arguments":{"script":script,"format":"glb","out_path":mcp_glb}}}),
            serde_json::json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"umbra_storyboard","arguments":{"script":script,"start_frame":0,"end_frame":10,"count":4,"width":48,"height":32,"samples":2,"backend":"cpu","out_path":mcp_story}}}),
            serde_json::json!({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"umbra_render_sequence","arguments":{"script":script,"start_frame":0,"end_frame":1,"width":48,"height":32,"samples":2,"backend":"cpu","out_path":mcp_seq}}}),
        ];
        for r in reqs {
            writeln!(stdin, "{r}").unwrap();
        }
    }
    let mcp_out = mcp_child.wait_with_output().unwrap();
    assert!(mcp_out.status.success());
    let mcp_lines: Vec<serde_json::Value> = String::from_utf8_lossy(&mcp_out.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(mcp_lines.len(), 8);
    let response = |id| {
        mcp_lines
            .iter()
            .find(|line| line["id"] == id)
            .unwrap_or_else(|| panic!("missing MCP response for id {id}"))
    };
    assert_eq!(response(1)["result"]["serverInfo"]["name"], "umbra");
    let tools = response(2)["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 7); // Phase D added umbra_movie
    for id in 3..=8 {
        let line = response(id);
        assert_eq!(
            line["result"]["isError"],
            serde_json::json!(false),
            "MCP call {id} returned error: {line}"
        );
    }
    // Phase D: render (id 5) and storyboard (id 7) return MCP image blocks.
    for id in [5, 7] {
        let content = response(id)["result"]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2, "request {id}: {content:?}");
        assert_eq!(content[1]["type"], "image");
        assert_eq!(content[1]["mimeType"], "image/png");
        assert!(content[1]["data"].as_str().unwrap().len() > 100);
    }
    assert!(mcp_png.exists());
    assert!(mcp_glb.exists());
    assert!(mcp_story.exists());
    assert!(dir.join("mcp_seq_0000.png").exists());
    assert!(dir.join("mcp_seq_0001.png").exists());

    // 2. Persistent stdio warm worker session (sequential requests + malformed recovery + quit)
    let w_png1 = dir.join("w1.png");
    let w_png2 = dir.join("w2.png");
    let w_glb = dir.join("w.glb");
    let w_story = dir.join("w_story.png");
    let backend_choice = if umbra::GpuPathTracer::is_available() {
        "gpu"
    } else {
        "cpu"
    };
    let mut worker_child = std::process::Command::new(env!("CARGO_BIN_EXE_umbra"))
        .arg("worker")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = worker_child.stdin.as_mut().unwrap();
        writeln!(stdin, "{}", serde_json::json!({"cmd":"spec"})).unwrap();
        writeln!(stdin, "{{bad json").unwrap();
        writeln!(
            stdin,
            "{}",
            serde_json::json!({"cmd":"check","script":script,"strict":true})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            serde_json::json!({"cmd":"render","script":script,"width":64,"height":48,"samples":16,"backend":backend_choice,"out":w_png1})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            serde_json::json!({"cmd":"render","script":script,"width":64,"height":48,"samples":16,"backend":backend_choice,"exposure":1.0,"out":w_png2})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            serde_json::json!({"cmd":"export","script":script,"format":"glb","out":w_glb})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            serde_json::json!({"cmd":"storyboard","script":script,"frames":"0:10","count":4,"width":48,"height":32,"samples":2,"backend":"cpu","out":w_story})
        )
        .unwrap();
        writeln!(stdin, "{}", serde_json::json!({"cmd":"quit"})).unwrap();
    }
    let w_out = worker_child.wait_with_output().unwrap();
    assert!(w_out.status.success());
    let w_lines: Vec<serde_json::Value> = String::from_utf8_lossy(&w_out.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(w_lines.len(), 8);
    assert_eq!(w_lines[0]["schema"], "umbra/spec/v1");
    assert_eq!(w_lines[1]["exit_code"], 5);
    assert_eq!(w_lines[2]["status"], "ok");
    assert_eq!(w_lines[3]["render"]["backend"], backend_choice);
    assert_eq!(w_lines[4]["render"]["backend"], backend_choice);
    assert_eq!(w_lines[5]["export"]["format"], "glb");
    assert_eq!(w_lines[6]["render"]["columns"], 2);
    assert_eq!(w_lines[7]["cmd"], "quit");
    assert!(w_png1.exists() && w_png2.exists() && w_glb.exists() && w_story.exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_sequence_reports_progress_and_cancels_with_recovery_data() {
    use std::io::{BufRead, BufReader, Write};
    use std::path::PathBuf;
    use std::process::Stdio;

    let dir = std::env::temp_dir().join(format!("umbra_mcp_cancel_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("frame.png");
    let script = r#"
        render { width 160; height 90; samples 4; seed 2; }
        camera main { pos [0, 1.4, 3.8]; target [0, 0.5, 0]; fov 45; }
        material m { base [0.85, 0.35, 0.2]; roughness 0.4; }
        part box_a { mesh box 1 1 1; material m; ground true; }
        animate box_a { pos 0 [0, 0.5, 0]; pos 1000 [2, 0.5, 0]; }
        light sun { type directional; direction [-0.5, -1.0, -0.4]; power 3.5; }
    "#;
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_umbra"))
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    writeln!(
        stdin,
        "{}",
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 41,
            "method": "tools/call",
            "params": {
                "name": "umbra_render_sequence",
                "_meta": { "progressToken": "render-job-41" },
                "arguments": {
                    "script": script,
                    "start_frame": 0,
                    "end_frame": 999,
                    "width": 160,
                    "height": 90,
                    "samples": 4,
                    "backend": "raster",
                    "out_path": out
                }
            }
        })
    )
    .unwrap();
    let progress = loop {
        let mut line = String::new();
        assert_ne!(
            stdout.read_line(&mut line).unwrap(),
            0,
            "MCP server closed early"
        );
        let message: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
        if message["method"] == "notifications/progress" {
            break message;
        }
    };
    assert_eq!(progress["params"]["progressToken"], "render-job-41");
    assert!(progress["params"]["progress"].as_u64().unwrap() >= 1);
    writeln!(
        stdin,
        "{}",
        serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": { "requestId": 41, "reason": "test cancellation" }
        })
    )
    .unwrap();

    let cancelled = loop {
        let mut line = String::new();
        assert_ne!(
            stdout.read_line(&mut line).unwrap(),
            0,
            "MCP server closed before cancellation response"
        );
        let message: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
        if message["id"] == 41 {
            break message;
        }
    };
    assert_eq!(cancelled["error"]["code"], -32800);
    let partial = &cancelled["error"]["data"]["partial_result"];
    assert_eq!(partial["cancelled"], true);
    assert!(!partial["frames"].as_array().unwrap().is_empty());
    assert!(partial["frames"].as_array().unwrap().len() < 1000);
    let first_frame = partial["frames"][0]["output"].as_str().unwrap();
    assert!(PathBuf::from(first_frame).exists());

    drop(stdin);
    assert!(child.wait().unwrap().success());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m1_storyboard_easing_tracking_light_material_anim_work() {
    let dir = std::env::temp_dir().join(format!("umbra_m1_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let scene = dir.join("m1_scene.umbra");
    std::fs::write(
        &scene,
        r#"
        camera main { pos [0, 1.5, 4.5]; track "hero"; fov 42; }
        material floor_mat { base [0.5, 0.5, 0.5]; roughness 0.85; }
        material hero_mat { base [0.2, 0.5, 0.9]; emission [0.2, 0.3, 0.9]; emission_strength 0.5; }
        part floor { mesh plane 12 12; material floor_mat; }
        part hero { mesh sphere 0.5; material hero_mat; ground true; }
        light key { type point; pos [0, 3, 2]; power 40; }
        animate hero { interpolation bounce; pos 0 [-1.2, 0.5, 0]; pos 12 [1.2, 0.5, 0]; }
        animate hero_mat { interpolation smooth; base 0 [0.2, 0.5, 0.9]; base 12 [0.95, 0.25, 0.1]; emission_strength 0 0.2; emission_strength 12 2.5; }
        animate key { interpolation ease_out; pos 0 [-1, 3, 2]; pos 12 [1, 3.5, 2]; power 0 25; power 12 90; }
        "#,
    )
    .unwrap();

    let story_png = dir.join("story.png");
    let (code, v) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--frames",
        "0:12",
        "--storyboard",
        "6",
        "--width",
        "64",
        "--height",
        "48",
        "--samples",
        "2",
        "-o",
        story_png.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, 0, "storyboard CLI failed: {v}");
    assert_eq!(v["render"]["columns"], 3);
    assert_eq!(v["render"]["rows"], 2);
    assert_eq!(v["render"]["width"], 192);
    assert_eq!(v["render"]["height"], 96);
    assert_eq!(v["render"]["tiles"].as_array().unwrap().len(), 6);
    assert!(story_png.exists());

    // Without --frames, --storyboard must fail cleanly with exit 5.
    let (bad_code, _) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--storyboard",
        "4",
        "--json",
    ]);
    assert_eq!(bad_code, 5);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m2_subdiv_tube_taper_bend_cyclorama_opacity_and_ground_fade_work() {
    let dir = std::env::temp_dir().join(format!("umbra_m2_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let cove_scene = dir.join("m2_cove.umbra");
    std::fs::write(
        &cove_scene,
        r#"
        camera main { pos [0, 1.8, 5.5]; target [0, 0.7, 0]; fov 44; }
        material cove_m  { base [0.82, 0.82, 0.84]; roughness 0.85; }
        material sub_m   { base [0.25, 0.65, 0.92]; roughness 0.28; }
        material veil_m  { base [0.95, 0.35, 0.2]; roughness 0.3; opacity 0.4; }
        part studio { mesh cyclorama 10 5 1.8; material cove_m; }
        part orb    { mesh box 1 1 1; subdiv 2; material sub_m; ground true; }
        part horn   { mesh cylinder 0.25 1.8; taper 0.2; bend 55; material sub_m; ground true; pos [-1.6, 0, 0]; }
        part tentacle { mesh tube 0.09 [[1.2, 0.1, 0], [1.6, 0.8, 0.3], [2.1, 1.2, -0.2]]; material sub_m; }
        part screen { mesh box 1.1 1.0 0.15; material veil_m; pos [0, 0.6, 1.2]; }
        light key { type area; shape rect [3, 2]; pos [0, 4.2, 2.5]; rot [-55, 0, 0]; power 160; }
        "#,
    )
    .unwrap();
    let (chk_code, chk_v) = run_cli(&["check", cove_scene.to_str().unwrap(), "--strict", "--json"]);
    assert_eq!(chk_code, 0, "M2 studio scene failed strict check: {chk_v}");

    let cove_png = dir.join("m2_cove.png");
    let (r_code, r_v) = run_cli(&[
        "render",
        cove_scene.to_str().unwrap(),
        "--width",
        "80",
        "--height",
        "60",
        "--samples",
        "4",
        "-o",
        cove_png.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(r_code, 0, "M2 cove render failed: {r_v}");
    assert!(cove_png.exists());

    let fade_scene = dir.join("m2_fade.umbra");
    std::fs::write(
        &fade_scene,
        r#"
        camera main { pos [0, 1.5, 4.5]; target [0, 0.6, 0]; fov 44; }
        material m { base [0.65, 0.65, 0.65]; roughness 0.8; }
        part floor { mesh plane 20; material m; }
        part orb { mesh box 1 1 1; subdiv 2; material m; ground true; }
        light sun { type directional; direction [-0.4, -1.0, -0.5]; power 3.0; }
        environment { sky true; sun_direction [0.3, 0.6, 0.4]; turbidity 2.5; ground_fade 8.0; }
        "#,
    )
    .unwrap();
    let fade_png = dir.join("m2_fade.png");
    let (f_code, f_v) = run_cli(&[
        "render",
        fade_scene.to_str().unwrap(),
        "--width",
        "80",
        "--height",
        "60",
        "--samples",
        "4",
        "--exposure",
        "-1.0",
        "-o",
        fade_png.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(f_code, 0, "M2 ground_fade render failed: {f_v}");
    assert!(fade_png.exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m3_shutter_motion_blur_and_mp4_contract_work() {
    let dir = std::env::temp_dir().join(format!("umbra_m3_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let scene = dir.join("m3_motion.umbra");
    std::fs::write(
        &scene,
        r#"
        render { width 64; height 48; samples 8; fps 30; }
        camera main { pos [0, 1.4, 4.5]; target [0, 0.6, 0]; fov 45; }
        material floor_m { base [0.55, 0.55, 0.55]; roughness 0.8; }
        material mover_m { base [0.95, 0.35, 0.2]; roughness 0.3; }
        part floor { mesh plane 14; material floor_m; }
        part mover { mesh box 0.8 0.8 0.8; material mover_m; pos [-1.8, 0.4, 0]; }
        light sun { type directional; direction [-0.4, -1.0, -0.4]; power 3.0; }
        animate mover { pos 0 [-1.8, 0.4, 0]; pos 2 [1.8, 0.4, 0]; }
        "#,
    )
    .unwrap();

    let sharp_png = dir.join("sharp.png");
    let blur_png = dir.join("blur.png");
    let (cs, rs) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--frame",
        "0",
        "--shutter",
        "0",
        "-o",
        sharp_png.to_str().unwrap(),
        "--json",
    ]);
    let (cb, rb) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--frame",
        "0",
        "--shutter",
        "0.75",
        "-o",
        blur_png.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cs, 0, "sharp failed: {rs}");
    assert_eq!(cb, 0, "blur failed: {rb}");
    assert_ne!(rb["render"]["output_sha256"], rs["render"]["output_sha256"]);

    // Invalid shutter/fps rejected cleanly with exit 5 SCN005.
    assert_eq!(
        run_cli(&[
            "render",
            scene.to_str().unwrap(),
            "--shutter",
            "1.5",
            "--json"
        ])
        .0,
        5
    );
    assert_eq!(
        run_cli(&["render", scene.to_str().unwrap(), "--fps", "0", "--json"]).0,
        5
    );

    let mp4 = dir.join("out.mp4");
    let (cm, rm) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--frames",
        "0:2",
        "--fps",
        "24",
        "-o",
        mp4.to_str().unwrap(),
        "--json",
    ]);
    if umbra::ffmpeg_available() {
        assert_eq!(cm, 0, "mp4 render failed: {rm}");
        assert!(mp4.exists());
    } else {
        assert_eq!(cm, 3, "expected clean IO003 without ffmpeg: {rm}");
        assert_eq!(rm["diagnostics"][0]["code"], "IO003");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn step1_audio_overlays_and_muxed_mp4_work() {
    let dir = std::env::temp_dir().join(format!("umbra_step1_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Generate a real external WAV clip inside sandboxed scene dir.
    let wav_clip = dir.join("bell.wav");
    let clip_samples: Vec<[f32; 2]> = (0..12_000)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            let env = (-t * 10.0).exp();
            let s = (2.0 * std::f32::consts::PI * 660.0 * t).sin() * env * 0.5;
            [s, s]
        })
        .collect();
    umbra::write_wav_pcm16(&wav_clip.to_string_lossy(), 48_000, &clip_samples).unwrap();

    let scene = dir.join("film.umbra");
    std::fs::write(
        &scene,
        r#"
        render { width 96; height 64; samples 2; fps 24; bpm 120; }
        camera main { pos [0, 1.2, 4.0]; target [0, 0.5, 0]; fov 45; }
        material floor_m { base [0.45, 0.45, 0.5]; roughness 0.8; }
        material hero_m { base [0.2, 0.7, 0.95]; roughness 0.25; }
        part floor { mesh plane 10; material floor_m; }
        part hero { mesh sphere 0.55; material hero_m; ground true; }
        light sun { type directional; direction [-0.4, -1.0, -0.4]; power 3.0; }
        animate hero { interpolation bounce; pos 0 [-1.0, 0.55, 0]; pos 12 [1.0, 0.55, 0]; }
        audio bed { type synth; synth pad; beat 0; duration 1.0; gain 0.45; }
        audio ding { type clip; path "bell.wav"; beat 1; gain 0.9; pan 0.2; }
        overlay title { type title; text "ACT I"; color [1, 1, 1]; start_frame 0; end_frame 6; size 2; }
        overlay sub { type subtitle; text "Bounce"; start_frame 4; end_frame 12; align bottom; }
        overlay scope { type bars; size 2.39; }
        overlay open_fade { type fade; start_frame 0; end_frame 4; }
        "#,
    )
    .unwrap();

    let wav_out = dir.join("mix.wav");
    let (cw, rw) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--frames",
        "0:11",
        "-o",
        wav_out.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cw, 0, "wav mix failed: {rw}");
    assert!(wav_out.exists());
    assert!(rw["render"]["audio_lufs"].as_f64().unwrap() > -25.0);

    if umbra::ffmpeg_available() {
        let mp4 = dir.join("film.mp4");
        let (cm, rm) = run_cli(&[
            "render",
            scene.to_str().unwrap(),
            "--frames",
            "0:11",
            "--fps",
            "24",
            "-o",
            mp4.to_str().unwrap(),
            "--json",
        ]);
        assert_eq!(cm, 0, "muxed mp4 failed: {rm}");
        assert!(mp4.exists());
        assert!(rm["render"]["audio_lufs"].as_f64().is_some());

        // Verify via ffprobe that both H.264 video and AAC audio streams are present!
        let probe = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name",
                "-of",
                "json",
                mp4.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(probe.status.success());
        let txt = String::from_utf8_lossy(&probe.stdout);
        assert!(txt.contains("video"), "missing video stream: {txt}");
        assert!(txt.contains("audio"), "missing audio stream: {txt}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn step2_sdf_physics_particles_gpu_and_cpu_work() {
    let dir = std::env::temp_dir().join(format!("umbra_step2_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let scene = dir.join("step2.umbra");
    std::fs::write(
        &scene,
        r#"
        render { width 96; height 64; samples 4; fps 24; }
        camera main { pos [0, 2.2, 6.2]; target [0, 0.9, 0]; fov 45; }
        material floor_m { base [0.45, 0.45, 0.5]; roughness 0.8; }
        material sdf_m { base [0.2, 0.78, 0.72]; roughness 0.25; }
        material ball_m { base [0.95, 0.45, 0.15]; roughness 0.2; metallic 0.3; }
        material spark_m { base [1.0, 0.8, 0.25]; emission [1.0, 0.7, 0.2]; emission_strength 5.0; }
        part floor { mesh plane 14 14; material floor_m; }
        part creature {
            mesh sdf 24 sphere [0,0,0] 0.5 smooth_union 0.2 capsule [0,0,0] [0.7,0.5,0] 0.24 smooth_sub 0.08 box [0,0,0.45] [0.25,0.2,0.2];
            material sdf_m;
            pos [-1.8, 0.65, 0];
            manifold true;
        }
        part drop_a { mesh sphere 0.35; material ball_m; pos [0.0, 2.6, 0.0]; physics dynamic; restitution 0.75; velocity [0.6, 0, 0]; }
        part drop_b { mesh sphere 0.35; material ball_m; pos [0.55, 0.35, 0.0]; physics dynamic; restitution 0.75; }
        emitter fountain { shape tetra; size 0.04; material spark_m; pos [1.8, 0.15, 0]; dir [0, 1, 0]; spread 28; speed 4.2; rate 48; count 40; lifetime 20; }
        light sun { type directional; direction [-0.4, -1.0, -0.4]; power 3.2; }
        "#,
    )
    .unwrap();

    let (chk_code, chk_v) = run_cli(&["check", scene.to_str().unwrap(), "--strict", "--json"]);
    assert_eq!(chk_code, 0, "step2 strict check failed: {chk_v}");

    let f0 = dir.join("f0.png");
    let f18 = dir.join("f18.png");
    let (c0, r0) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--frame",
        "0",
        "--backend",
        "cpu",
        "-o",
        f0.to_str().unwrap(),
        "--json",
    ]);
    let (c18, r18) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--frame",
        "18",
        "--backend",
        "cpu",
        "-o",
        f18.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c0, 0, "frame 0 failed: {r0}");
    assert_eq!(c18, 0, "frame 18 failed: {r18}");
    assert!(f0.exists() && f18.exists());
    assert_ne!(
        r0["render"]["output_sha256"],
        r18["render"]["output_sha256"]
    );

    if umbra::GpuPathTracer::is_available() {
        let g18 = dir.join("g18.png");
        let (cg, rg) = run_cli(&[
            "render",
            scene.to_str().unwrap(),
            "--frame",
            "18",
            "--backend",
            "gpu",
            "--denoise",
            "-o",
            g18.to_str().unwrap(),
            "--json",
        ]);
        assert_eq!(cg, 0, "gpu step2 render failed: {rg}");
        assert!(g18.exists());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn step3_ik_track_squash_and_gpu_temporal_denoise_work() {
    let dir = std::env::temp_dir().join(format!("umbra_step3_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let scene = dir.join("step3.umbra");
    std::fs::write(
        &scene,
        r#"
        render { width 96; height 64; samples 6; fps 24; denoise true; shutter 0.35; bpm 120; }
        camera main { pos [0, 2.0, 6.4]; target [0, 1.0, 0]; fov 45; }
        material floor_m { base [0.5, 0.5, 0.52]; roughness 0.85; }
        material bot_m   { base [0.3, 0.65, 0.9]; roughness 0.3; }
        material orb_m   { base [0.95, 0.55, 0.15]; roughness 0.25; }
        skeleton arm_skel {
            bone upper none [0, 0, 0] [0, 0, 0];
            bone lower upper [0, 1.0, 0] [0, 0, 0];
            bone hand lower [0, 1.0, 0] [0, 0, 0];
            ik reach upper lower hand [0, 0, 1];
        }
        part floor { mesh plane 14 14; material floor_m; }
        part arm {
            mesh cylinder 0.16 2.0;
            material bot_m;
            pos [-1.0, 0.0, 0.0];
            skeleton arm_skel;
            skin auto;
            morph squish squash -0.3;
            morph bulge [0.18, 0.0, 0.0] [0, 1.0, 0] 0.6;
        }
        part orb { mesh sphere 0.25; material orb_m; pos [1.1, 0.8, 0.8]; }
        part head { mesh box 0.45 0.45 0.5; material orb_m; pos [0, 1.4, -0.5]; track "orb"; }
        animate arm_skel.reach { pos 0 [0, 2.0, 0]; pos 4 [1.0, 1.2, 0.6]; }
        animate arm { morph squish 0 0.0; morph squish 4 1.0; morph bulge 0 0.0; morph bulge 4 1.0; }
        animate orb { pos 0 [1.1, 0.8, 0.8]; pos 4 [-0.4, 1.5, 1.0]; }
        audio beat_sfx { type synth; synth chime; frame 0; duration 0.4; freq 440; gain 0.5; }
        overlay label { type title; text "STEP3 OK"; start_frame 0; end_frame 4; align bottom; }
        light key { type area; shape rect [2.5, 2.5]; pos [1.5, 4.0, 2.5]; track "head"; power 90; }
        "#,
    )
    .unwrap();

    let (chk_code, chk_v) = run_cli(&["check", scene.to_str().unwrap(), "--strict", "--json"]);
    assert_eq!(chk_code, 0, "step3 strict check failed: {chk_v}");

    // CPU sequence verifies determinism + overlaid animated frames.
    let cpu_seq_out = dir.join("cpu_{frame}.png");
    let (cc, rc) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "--frames",
        "0:2",
        "--backend",
        "cpu",
        "-o",
        cpu_seq_out.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cc, 0, "cpu step3 sequence failed: {rc}");
    let frames_arr = rc["render"]["frames"].as_array().unwrap();
    assert_eq!(frames_arr.len(), 3);
    assert_ne!(
        frames_arr[0]["output_sha256"],
        frames_arr[2]["output_sha256"]
    );

    if umbra::GpuPathTracer::is_available() {
        let gpu_seq_out = dir.join("gpu_{frame}.png");
        let (cg, rg) = run_cli(&[
            "render",
            scene.to_str().unwrap(),
            "--frames",
            "0:3",
            "--backend",
            "gpu",
            "--denoise",
            "--shutter",
            "0.35",
            "-o",
            gpu_seq_out.to_str().unwrap(),
            "--json",
        ]);
        assert_eq!(cg, 0, "gpu temporal step3 sequence failed: {rg}");
        let gframes = rg["render"]["frames"].as_array().unwrap();
        assert_eq!(gframes.len(), 4);
        assert_ne!(gframes[0]["output_sha256"], gframes[3]["output_sha256"]);
    }

    if umbra::ffmpeg_available() && umbra::GpuPathTracer::is_available() {
        let mp4_out = dir.join("step3_showcase.mp4");
        let (cm, rm) = run_cli(&[
            "render",
            scene.to_str().unwrap(),
            "--frames",
            "0:4",
            "--backend",
            "gpu",
            "--denoise",
            "-o",
            mp4_out.to_str().unwrap(),
            "--json",
        ]);
        assert_eq!(cm, 0, "gpu mp4 step3 render failed: {rm}");
        assert!(mp4_out.exists());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn step4_neural_cli_flags_work() {
    // Adapted from the Step 4 source test. Difference vs source: CPU
    // `--neural` now runs real CPU inference with the embedded weights
    // (not an À-Trous fallback), and `--backend gpu` without an adapter
    // falls back to that same CPU path instead of failing.
    let dir = std::env::temp_dir().join("umbra_step4_neural_cli");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let cornell =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/cornell.umbra");
    let cornell = cornell.to_str().unwrap();

    // Invalid upscale: typed usage error, exit 5.
    let (bad_code, bad_v) = run_cli(&["render", cornell, "--upscale", "3", "--json"]);
    assert_eq!(
        bad_code, 5,
        "expected usage exit 5 for --upscale 3: {bad_v}"
    );
    assert_eq!(bad_v["diagnostics"][0]["code"], "SCN005");

    // CPU neural 1x: real inference, deterministic across runs.
    let cpu_out = dir.join("cpu_neural.png");
    let cpu_args = [
        "render",
        cornell,
        "--backend",
        "cpu",
        "--neural",
        "--width",
        "64",
        "--height",
        "48",
        "--samples",
        "2",
        "-o",
        cpu_out.to_str().unwrap(),
        "--json",
    ];
    let (cc, rc) = run_cli(&cpu_args);
    assert_eq!(cc, 0, "cpu neural failed: {rc}");
    assert_eq!(rc["render"]["neural"], true);
    assert_eq!(rc["render"]["upscale"], 1);
    assert_eq!(rc["render"]["backend"], "cpu");
    assert_eq!(rc["render"]["rays"], 64 * 48 * 2);
    assert!(cpu_out.exists());
    let (cc2, rc2) = run_cli(&cpu_args);
    assert_eq!(cc2, 0, "cpu neural rerun failed: {rc2}");
    assert_eq!(
        rc["render"]["output_sha256"], rc2["render"]["output_sha256"],
        "cpu neural must be deterministic"
    );

    // --upscale 2 without --neural implies neural; quarter rays.
    let up_out = dir.join("cpu_upscale2.png");
    let (cu, ru) = run_cli(&[
        "render",
        cornell,
        "--backend",
        "cpu",
        "--upscale",
        "2",
        "--width",
        "64",
        "--height",
        "48",
        "--samples",
        "2",
        "-o",
        up_out.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cu, 0, "cpu upscale 2 failed: {ru}");
    assert_eq!(ru["render"]["neural"], true);
    assert_eq!(ru["render"]["upscale"], 2);
    assert_eq!(ru["render"]["rays"], 32 * 24 * 2);
    assert_eq!(ru["render"]["width"], 64);
    assert!(up_out.exists());

    // --upscale 1 alone does not enable neural.
    let one_out = dir.join("cpu_upscale1.png");
    let (c1, r1) = run_cli(&[
        "render",
        cornell,
        "--backend",
        "cpu",
        "--upscale",
        "1",
        "--width",
        "64",
        "--height",
        "48",
        "--samples",
        "2",
        "-o",
        one_out.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c1, 0, "cpu upscale 1 failed: {r1}");
    assert_eq!(r1["render"]["neural"], false);
    assert_eq!(r1["render"]["upscale"], 1);

    // --backend gpu --neural: GPU inference when an adapter exists,
    // CPU inference fallback otherwise; never a panic, always exit 0.
    let gpu_out = dir.join("gpu_neural.png");
    let (cg, rg) = run_cli(&[
        "render",
        cornell,
        "--backend",
        "gpu",
        "--neural",
        "--width",
        "64",
        "--height",
        "48",
        "--samples",
        "2",
        "-o",
        gpu_out.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(cg, 0, "gpu-requested neural failed: {rg}");
    assert_eq!(rg["render"]["neural"], true);
    let backend = rg["render"]["backend"].as_str().unwrap_or("");
    assert!(
        backend == "gpu" || backend == "cpu",
        "unexpected backend {backend}: {rg}"
    );
    if !umbra::GpuPathTracer::is_available() {
        assert_eq!(backend, "cpu", "no adapter must fall back to CPU: {rg}");
    }
    assert!(gpu_out.exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn limit_fixes_single_wav_movie_progress_resume_and_report_caps() {
    let dir = std::env::temp_dir().join(format!("umbra_cli_limit_fixes_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("shot.umbra");
    std::fs::write(
        &scene,
        r#"scene "audio_shot" {
            render { width 64; height 36; samples 2; fps 12; bpm 120; seed 5; }
            camera main { pos [0, 1.0, 4.0]; target [0, 0.5, 0]; fov 40; }
            material m { base [0.3, 0.5, 0.8]; roughness 0.4; }
            part box1 { mesh box 1 1 1; material m; ground true; }
            light sun { type directional; direction [-0.3, -1.0, -0.4]; power 3; }
            audio bed { type synth; synth pad; beat 0; duration 1.0; gain 0.8; }
            environment { color [0.05, 0.05, 0.08]; strength 1.0; }
        }"#,
    )
    .unwrap();

    // Single-render WAV (previously IO003).
    let wav = dir.join("mix.wav");
    let (code, v) = run_cli(&[
        "render",
        scene.to_str().unwrap(),
        "-o",
        wav.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, 0, "single wav failed: {v}");
    assert!(wav.exists() && std::fs::metadata(&wav).unwrap().len() > 44);
    assert!(v["render"]["audio_lufs"].as_f64().unwrap() > -24.0);

    // Movie: progress on stderr (structured in JSON mode), stdout
    // stays one report; --resume reuses frames on the second run.
    let movie = dir.join("film.movie");
    std::fs::write(
        &movie,
        r#"movie "Audio Test" {
            fps 12; width 64; height 36; samples 2;
            shot "one" { scene "shot.umbra"; frames 0..5;
                dialogue "Hero" at 0.1 for 0.4 "Hello!"; }
        }"#,
    )
    .unwrap();
    let mp4 = dir.join("film.mp4");
    let run_movie = |extra: &[&str]| {
        let mut args = vec![
            "movie",
            movie.to_str().unwrap(),
            "-o",
            mp4.to_str().unwrap(),
            "--backend",
            "raster",
            "--json",
        ];
        args.extend_from_slice(extra);
        let out = Command::new(env!("CARGO_BIN_EXE_umbra"))
            .args(&args)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        let json: Value = serde_json::from_str(stdout.trim())
            .unwrap_or_else(|e| panic!("movie stdout not one JSON report: {stdout:?}: {e}"));
        (out.status.code().unwrap_or(-1), json, stderr)
    };
    let (code, v, stderr) = run_movie(&[]);
    assert_eq!(code, 0, "movie failed: {v} stderr={stderr}");
    assert_eq!(v["movie"]["total_frames"], 6);
    assert_eq!(v["movie"]["resumed_frames"], 0);
    assert!(v["movie"]["audio_lufs"].as_f64().unwrap() > -24.0);
    let progress_lines: Vec<Value> = stderr
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .filter(|j: &Value| j["schema"] == "umbra/progress/v1")
        .collect();
    assert_eq!(progress_lines.len(), 6, "progress events: {stderr}");
    assert_eq!(progress_lines[5]["frames_done"], 6);

    let (code, v, stderr) = run_movie(&["--resume"]);
    assert_eq!(code, 0, "movie resume failed: {v} stderr={stderr}");
    assert_eq!(v["movie"]["resumed_frames"], 6);

    // Report caps: many overlapping parts stay a small report with
    // explicit totals instead of hundreds of warnings.
    let pile = dir.join("pile.umbra");
    let mut src = String::from(
        "scene \"pile\" { render { width 64; height 36; samples 1; } \
         camera main { pos [0, 2, 8]; target [0, 0.5, 0]; fov 40; } \
         material m { base [0.8,0.8,0.8]; roughness 0.9; } \
         part \"floor\" { mesh plane 20; material m; }\n",
    );
    for i in 0..40 {
        src.push_str(&format!(
            "part \"b{i}\" {{ mesh box 1 1 1; material m; pos [{}, 0.5, 0]; }}\n",
            i as f32 * 0.01
        ));
    }
    src.push_str("light key { type directional; direction [-0.5,-1,-0.5]; power 3; } }");
    std::fs::write(&pile, src).unwrap();
    let (code, v) = run_cli(&["check", pile.to_str().unwrap(), "--json"]);
    assert_eq!(code, 0);
    assert!(v["diagnostics"].as_array().unwrap().len() <= 22);
    assert!(v["diagnostics_total"].as_u64().unwrap() <= 22);
    assert_eq!(v["diagnostics_truncated"], 0);
    let audit = &v["scene"]["audit"];
    assert!(audit["issues"].as_array().unwrap().len() <= 50);
    assert!(audit["issues_total"].as_u64().unwrap() > 50);
    assert!(audit["issues_truncated"].as_u64().unwrap() > 0);
    assert!(audit["penetration_total"].as_u64().unwrap() > 100);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn json_contract_holds_on_cli_misuse() {
    // No command + --json: exactly one report object, exit 5.
    let (code, v) = run_cli(&["--json"]);
    assert_eq!(code, 5);
    assert_eq!(v["schema"], "umbra/report/v1");
    assert_eq!(v["status"], "error");
    // Bad flag + --json: one report object, clap exit 2.
    let (code, v) = run_cli(&["check", EXAMPLE, "--bogus-flag", "--json"]);
    assert_eq!(code, 2, "{v}");
    assert_eq!(v["schema"], "umbra/report/v1");
    // --help + --json stays machine-readable.
    let (code, v) = run_cli(&["--help", "--json"]);
    assert_eq!(code, 0, "{v}");
    assert_eq!(v["schema"], "umbra/report/v1");
    // Non-JSON misuse still prints human help on stdout.
    let out = Command::new(env!("CARGO_BIN_EXE_umbra")).output().unwrap();
    assert_eq!(out.status.code(), Some(5));
    assert!(String::from_utf8_lossy(&out.stdout).contains("Usage"));
}

#[test]
fn mcp_and_worker_reject_truncated_numbers_and_unify_errors() {
    use std::io::Write;
    use std::process::Stdio;
    // MCP: width 2^32+64 must error (not become 64), bare {"error"} gone,
    // invalid JSON-RPC envelope rejected, valid ping still answered.
    let mut child = Command::new(env!("CARGO_BIN_EXE_umbra"))
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let script = "scene \"t\" { camera main { pos [0,1,4]; target [0,0,0]; } part \"b\" { mesh box 1 1 1; } }";
    let lines = [
        serde_json::json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"umbra_render","arguments":{"script":script,"width":4294967360u64}}}),
        serde_json::json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"nope","arguments":{}}}),
        serde_json::json!({"id":3,"method":"ping"}),
        serde_json::json!({"jsonrpc":"2.0","id":4,"method":"ping"}),
    ];
    {
        let stdin = child.stdin.as_mut().unwrap();
        for l in &lines {
            writeln!(stdin, "{l}").unwrap();
        }
    }
    drop(child.stdin.take());
    let out = child.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let msgs: Vec<Value> = text
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    assert_eq!(msgs.len(), 4, "{text}");
    let by_id = |id: u64| msgs.iter().find(|m| m["id"] == id).unwrap().clone();
    let r1 = by_id(1);
    assert_eq!(r1["result"]["isError"], true, "{r1}");
    let payload: Value =
        serde_json::from_str(r1["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(payload["schema"], "umbra/report/v1", "{payload}");
    assert!(payload.get("error").is_none(), "{payload}");
    let r2 = by_id(2);
    let payload2: Value =
        serde_json::from_str(r2["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(payload2["schema"], "umbra/report/v1", "{payload2}");
    assert_eq!(by_id(3)["error"]["code"], -32600);
    assert!(by_id(4)["result"].is_object());

    // Worker: same truncation rejected with report shape.
    let mut child = Command::new(env!("CARGO_BIN_EXE_umbra"))
        .arg("worker")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            serde_json::json!({"cmd":"render","script":script,"width":4294967360u64})
        )
        .unwrap();
        writeln!(stdin, "{}", serde_json::json!({"cmd":"quit"})).unwrap();
    }
    drop(child.stdin.take());
    let out = child.wait_with_output().unwrap();
    let first = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .unwrap()
        .to_string();
    let v: Value = serde_json::from_str(&first).unwrap();
    assert_eq!(v["schema"], "umbra/report/v1", "{v}");
    assert_eq!(v["status"], "error", "{v}");
}
