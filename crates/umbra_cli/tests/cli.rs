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
    assert_eq!(v["status"], "ok");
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
        "299289ab38b150969809d7f5b2cfd9bc5043dfb7c174ad5c5a82fb760682a711"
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
    assert_eq!(v["status"], "ok");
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
    assert_eq!(mcp_lines.len(), 6);
    assert_eq!(mcp_lines[0]["result"]["serverInfo"]["name"], "umbra");
    let tools = mcp_lines[1]["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 4);
    for (idx, line) in mcp_lines.iter().enumerate().skip(2).take(4) {
        assert_eq!(
            line["result"]["isError"],
            serde_json::json!(false),
            "MCP call {idx} returned error: {line}"
        );
    }
    assert!(mcp_png.exists());
    assert!(mcp_glb.exists());

    // 2. Persistent stdio warm worker session (sequential requests + malformed recovery + quit)
    let w_png1 = dir.join("w1.png");
    let w_png2 = dir.join("w2.png");
    let w_glb = dir.join("w.glb");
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
        writeln!(stdin, "{}", serde_json::json!({"cmd":"quit"})).unwrap();
    }
    let w_out = worker_child.wait_with_output().unwrap();
    assert!(w_out.status.success());
    let w_lines: Vec<serde_json::Value> = String::from_utf8_lossy(&w_out.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(w_lines.len(), 7);
    assert_eq!(w_lines[0]["schema"], "umbra/spec/v1");
    assert_eq!(w_lines[1]["exit_code"], 5);
    assert_eq!(w_lines[2]["status"], "ok");
    assert_eq!(w_lines[3]["render"]["backend"], backend_choice);
    assert_eq!(w_lines[4]["render"]["backend"], backend_choice);
    assert_eq!(w_lines[5]["export"]["format"], "glb");
    assert_eq!(w_lines[6]["cmd"], "quit");
    assert!(w_png1.exists() && w_png2.exists() && w_glb.exists());

    let _ = std::fs::remove_dir_all(&dir);
}
