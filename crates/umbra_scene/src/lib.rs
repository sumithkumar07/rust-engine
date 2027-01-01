//! Scene graph, DSL-to-scene building, animation evaluation, and
//! compilation to the render-ready form.
//!
//! The implementation is split into focused modules; this root
//! re-exports the same public API as before the split:
//! - `types`: scene/compiled data types
//! - `build` / `build_mesh` / `build_rig`: DSL document -> `SceneGraph`
//! - `animate`: frame evaluation (animation, physics, emitters, tracking)
//! - `read_media` / `read_look`: DSL readers for settings/audio/overlay
//!   and materials/cameras/lights
//! - `compile`: validation + `CompiledScene` construction
//! - `audit`, `character`, `material_nodes`, `physics`, `rigging`:
//!   pre-existing focused modules

#![forbid(unsafe_code)]

pub mod audit;
pub mod character;
pub mod material_nodes;
pub mod physics;
pub mod rigging;

mod animate;
mod build;
mod build_mesh;
mod build_rig;
mod compile;
mod read_look;
mod read_media;
mod types;

pub use animate::evaluate_at_frame;
pub use build::{build_from_document, build_from_document_with_loader};
pub use compile::{compile, validate};
pub use types::{
    AreaShape, AssetLoader, AudioTrack, AudioTrackKind, Camera, CompiledNode, CompiledScene,
    EmitterTriangle, Environment, ImportedBundle, ImportedPart, Interpolation, Light, LightKind,
    Material, Node, NodeAnimation, NodeKind, OverlayAlign, OverlayKind, OverlaySpec,
    RenderSettings, SceneGraph, SceneStats, Texture, Tonemap, Trs,
};
pub use umbra_geom::Triangle;

// Shared crate-internal imports, re-exported so each module can simply
// `use crate::*;` (the code was one file before the split).
pub(crate) use animate::*;
pub(crate) use build::*;
pub(crate) use build_mesh::*;
pub(crate) use build_rig::*;
pub(crate) use compile::*;
pub(crate) use read_look::*;
pub(crate) use read_media::*;

pub(crate) use std::collections::HashMap;
pub(crate) use std::path::PathBuf;
pub(crate) use std::sync::Arc;

pub(crate) use material_nodes::{ColorStop, MaterialGraph, NodeSlot, NoiseKind, ShaderNodeOp};
pub(crate) use physics::{
    compute_physics_collider, evaluate_emitter_instances, simulate_physics_at_frame, EmitterSpec,
    ParticleInstance, PhysInputBody, PhysicsMode, PhysicsProps,
};
pub(crate) use rigging::{
    compute_auto_skin_weights, deform_skinned_morph_mesh, mat3_to_quat, solve_two_bone_ik, Bone,
    IkChain, MorphTarget, Skeleton, SkinWeights,
};
pub(crate) use umbra_dsl::{
    Diagnostic, Document, Entry, Severity, Span, Statement, StatementKind, Value,
};
pub(crate) use umbra_geom::{
    csg::{csg_op, CsgOp},
    make_primitive,
    modeling::{
        array_linear, array_radial, bend_mesh, bevel_mesh, extrude_polygon, mirror_mesh,
        revolve_profile, subdiv_mesh, sweep_spline_tube, taper_mesh,
    },
    repair::{repair_mesh, validate_mesh_extended, weld_vertices},
    sdf::{polygonize_sdf, SdfOp, SdfShape, SdfTerm},
    validate_mesh, Blas, Bvh, Mesh, Primitive, Tlas, TlasInstance,
};
pub(crate) use umbra_math::{Aabb, Mat4, Quat, Vec2, Vec3};

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: &str = r#"
        scene "Test" {
            render { width 320; height 240; samples 8; seed 42; tonemap "agx"; }
            camera main { pos [0, 1, 3]; target [0, 1, 0]; fov 42; }
            material white { base [0.8, 0.8, 0.8]; roughness 0.9; }
            material lamp { emission [10.0, 9.0, 8.0]; }
            part "floor" { mesh plane 6; material white; }
            part "bulb" { mesh box 1.0 0.05 1.0; material lamp; pos [0, 2.9, 0]; }
            environment { color [0.02, 0.02, 0.025]; strength 1.0; }
        }
    "#;

    #[test]
    fn builds_validates_and_compiles() {
        let doc = umbra_dsl::parse(SRC).unwrap();
        let (graph, mut diags) = build_from_document(&doc);
        diags.extend(validate(&graph));
        assert!(
            diags.iter().all(|d| d.severity != Severity::Error),
            "{diags:?}"
        );
        let scene = compile(&graph).unwrap();
        assert_eq!(scene.stats.nodes, 3);
        assert!(scene.stats.materials >= 2);
        assert!(scene.stats.triangles > 0);
        // Phase D: the emissive box's 12 triangles group into ONE
        // mesh light (was 12 per-triangle lights).
        assert_eq!(scene.stats.lights, 1);
        assert!(scene.lights.iter().all(|l| l.radiance.max_elem() > 0.0));
        assert_eq!(scene.render.width, 320);
        assert_eq!(scene.render.samples, 8);
    }

    #[test]
    fn missing_material_is_reported() {
        let src = r#"
            camera main { pos [0, 1, 3]; target [0, 1, 0]; }
            material white { base [0.8, 0.8, 0.8]; }
            part "floor" { mesh plane 6; material missing; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, mut diags) = build_from_document(&doc);
        diags.extend(validate(&graph));
        assert!(diags.iter().any(|d| d.code == "SCN001"));
    }

    #[test]
    fn cornell_bounds_and_visibility_are_valid() {
        let src = include_str!("../../../examples/cornell.umbra");
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let scene = compile(&graph).unwrap();
        assert!(
            scene.bounds.min.y >= -1e-5,
            "unexpected negative y bound: {:?}",
            scene.bounds
        );
        let cam = &scene.camera;
        for (nx, ny, expected_mat) in [
            (-0.18f32, -0.2f32, 1u32), // tallbox (white)
            (0.0, 0.0, 1),             // back wall (white)
            (0.17, -0.25, 4),          // sphere (gold)
            (-0.65, 0.0, 2),           // left wall (red)
            (0.65, 0.0, 3),            // right wall (green)
        ] {
            let ray = cam.ray(nx, ny, 480.0 / 270.0);
            let hit = scene
                .bvh
                .intersect(&scene.triangles, ray, f32::MAX)
                .unwrap_or_else(|| panic!("expected hit at ({nx}, {ny})"));
            assert_eq!(
                scene.triangles[hit.tri_id as usize].material_id, expected_mat,
                "wrong material hit at ({nx}, {ny})"
            );
        }
        let up_hit = scene
            .bvh
            .intersect(
                &scene.triangles,
                umbra_math::Ray::new(Vec3::new(0.0, 1.0, 0.0), Vec3::Y),
                f32::MAX,
            )
            .expect("expected upward ray to hit ceiling bulb");
        assert_eq!(scene.triangles[up_hit.tri_id as usize].material_id, 5);
    }

    #[test]
    fn instance_camera_up_and_rgba_base_work() {
        let src = r#"
            camera main { pos [0, 1, 4]; target [0, 1, 0]; up [1, 0, 0]; fov 40; }
            material glass { base [0.2, 0.6, 0.9, 0.4]; roughness 0.1; }
            part "bolt" { mesh cylinder 0.1 0.4; material glass; pos [-1, 0.2, 0]; }
            instance "bolt" { pos [1, 0.2, 0]; }
            light sun { type directional; direction [0, -1, 0]; power 2.0; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let scene = compile(&graph).unwrap();
        assert!((scene.camera.up - Vec3::X).length() < 1e-5);
        assert!((scene.materials[1].opacity - 0.4).abs() < 1e-5);
        assert_eq!(scene.stats.nodes, 4);
        assert!(scene.stats.triangles > 100);
    }

    #[test]
    fn animation_evaluates_pos_slerp_step_camera_and_is_idempotent() {
        let src = r#"
            camera main { pos [0, 1, 5]; target [0, 0, 0]; fov 40; }
            part "spinner" { mesh box 1; pos [0, 0, 0]; rot [0, 0, 0]; }
            part "stepper" { mesh box 1; pos [0, 0, 0]; scale [1, 1, 1]; }
            animate "spinner" {
                interpolation linear;
                pos 0 [0, 0, 0];
                pos 10 [10, 0, 0];
                rot 0 [0, -170, 0];
                rot 10 [0, 170, 0];
            }
            animate "stepper" {
                interpolation step;
                scale 0 [1, 1, 1];
                scale 10 [3, 3, 3];
            }
            animate main {
                interpolation linear;
                pos 0 [0, 1, 5];
                pos 10 [2, 3, 5];
                target 0 [0, 0, 0];
                target 10 [1, 1, 0];
                fov 0 40;
                fov 10 60;
            }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (mut graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        assert!(validate(&graph).is_empty());

        // Out-of-order evaluation checks idempotence from base TRS/camera.
        evaluate_at_frame(&mut graph, 10.0);
        evaluate_at_frame(&mut graph, 5.0);
        let spinner = graph.nodes.iter().find(|n| n.name == "spinner").unwrap();
        assert!((spinner.local_trs.translation - Vec3::new(5.0, 0.0, 0.0)).length() < 1e-4);
        // SLERP between -170 and +170 deg around Y goes through +/-180 deg at midpoint.
        let forward = spinner.transform.transform_vec(Vec3::Z).normalize();
        assert!(
            (forward - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-3,
            "SLERP should take shortest path across +/-180 deg, got {forward:?}"
        );

        let stepper = graph.nodes.iter().find(|n| n.name == "stepper").unwrap();
        assert!((stepper.local_trs.scale - Vec3::ONE).length() < 1e-5);
        evaluate_at_frame(&mut graph, 10.0);
        let stepper = graph.nodes.iter().find(|n| n.name == "stepper").unwrap();
        assert!((stepper.local_trs.scale - Vec3::splat(3.0)).length() < 1e-5);

        evaluate_at_frame(&mut graph, 5.0);
        let cam = match graph.nodes[graph.active_camera.unwrap()].kind {
            NodeKind::Camera(c) => c,
            _ => unreachable!(),
        };
        assert!((cam.pos - Vec3::new(1.0, 2.0, 5.0)).length() < 1e-4);
        assert!((cam.fov_y - 50.0).abs() < 1e-4);

        // Returning to frame 0 restores exact base values.
        evaluate_at_frame(&mut graph, 0.0);
        let spinner = graph.nodes.iter().find(|n| n.name == "spinner").unwrap();
        assert!(spinner.local_trs.translation.length() < 1e-5);
    }

    #[test]
    fn animation_undefined_target_emits_scn001() {
        let src = r#"
            camera main { pos [0, 1, 5]; target [0, 0, 0]; }
            part "floor" { mesh plane 4; }
            animate "ghost" { pos 0 [0, 0, 0]; pos 10 [1, 0, 0]; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, mut diags) = build_from_document(&doc);
        diags.extend(validate(&graph));
        assert!(diags.iter().any(|d| d.code == "SCN001"));
    }

    #[test]
    fn phase2_modeling_csg_and_material_nodes_compile_cleanly() {
        let src = r#"
            camera main { pos [0, 2.2, 4.5]; target [0, 0.5, 0]; }
            material marble {
                roughness 0.35;
                node base marble 4.0 [0.9, 0.88, 0.85] [0.2, 0.25, 0.3];
                node roughness noise 6.0 0.15 0.65;
                node bump noise 8.0 0.04;
            }
            part "cutter" {
                mesh box 0.8 2.0 0.8;
                pos [0.25, 0.5, 0.25];
                visible false;
            }
            part "bracket" {
                mesh extrude 0.8 [0, 0, 1.5, 0, 1.5, 0.5, 0.5, 0.5, 0.5, 1.5, 0, 1.5];
                subtract "cutter";
                weld 0.0002;
                manifold true;
                material marble;
                pos [-0.5, 0.0, 0.0];
            }
            part "knob" {
                mesh lathe 16 [0.2, 0.0, 0.4, 0.15, 0.3, 0.5, 0.15, 0.7];
                material marble;
                pos [1.8, 0.0, 0.0];
            }
            part "chamfer" {
                mesh box 0.8 0.8 0.8;
                bevel 0.08;
                material marble;
                pos [-1.8, 0.4, 0.0];
            }
            light sun { type directional; direction [-0.4, -1.0, -0.3]; power 3.0; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, mut diags) = build_from_document(&doc);
        diags.extend(validate(&graph));
        let errors: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        assert!(errors.is_empty(), "{errors:?}");
        let compiled = compile(&graph).unwrap();
        assert!(compiled.stats.triangles > 60);
        assert!(compiled.materials[1].graph.is_some());
    }

    #[test]
    fn skeletal_rigging_and_morph_targets_animate_cleanly() {
        let src = r#"
            camera main { pos [0, 1.5, 4]; target [0, 1.0, 0]; }
            skeleton arm {
                bone root none [0, 0, 0] [0, 0, 0];
                bone upper root [0, 1.0, 0] [0, 0, 0];
            }
            part "limb" {
                mesh box 0.4 2.0 0.4;
                pos [0, 1.0, 0];
                skeleton arm;
                skin auto;
                morph swell [0.5, 0.0, 0.0];
            }
            animate "arm.upper" {
                interpolation linear;
                rot 0 [0, 0, 0];
                rot 10 [0, 0, 90];
            }
            animate "limb" {
                morph swell 0 0.0;
                morph swell 10 1.0;
            }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (mut graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        assert!(validate(&graph).is_empty());

        evaluate_at_frame(&mut graph, 0.0);
        let b0 = compile(&graph).unwrap().bounds;
        evaluate_at_frame(&mut graph, 10.0);
        let b10 = compile(&graph).unwrap().bounds;
        assert!(
            (b0.max - b10.max).length() > 0.25,
            "skeletal bend + morph should deform mesh bounds between frame 0 and 10"
        );
    }

    #[test]
    fn top_level_light_respects_pos_and_rot() {
        let src = r#"
            camera main { pos [0, 1.5, 4]; target [0, 0.5, 0]; }
            material white { base [0.8, 0.8, 0.8]; roughness 0.9; }
            part "floor" { mesh plane 4; material white; }
            light key  { type area; shape rect [2.0, 2.0]; pos [2.6, 4.4, 2.8]; rot [-55, 35, 0]; power 120; }
            light bulb { type point; pos [-1.2, 2.5, 0.75]; power 40; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let compiled = compile(&graph).unwrap();
        assert_eq!(compiled.lights.len(), 2);

        let key = &compiled.lights[0];
        assert!((key.position - Vec3::new(2.6, 4.4, 2.8)).length() < 1e-4);
        match &key.kind {
            LightKind::Area { normal, .. } => {
                assert!(
                    (*normal - Vec3::new(0.0, 0.0, -1.0)).length() > 0.1,
                    "key light normal should reflect rot [-55, 35, 0], got {normal:?}"
                );
            }
            other => panic!("expected area light, got {other:?}"),
        }

        let bulb = &compiled.lights[1];
        assert!((bulb.position - Vec3::new(-1.2, 2.5, 0.75)).length() < 1e-4);
    }

    #[test]
    fn undefined_reference_hints_are_sorted() {
        let src = r#"
            camera main { pos [0, 1.5, 4]; target [0, 0.5, 0]; }
            material zeta  { base [0.1, 0.1, 0.1]; }
            material alpha { base [0.9, 0.9, 0.9]; }
            material mango { base [0.8, 0.5, 0.1]; }
            material brass { base [0.9, 0.7, 0.2]; }
            material glass { base [0.9, 0.9, 1.0]; }
            part "zeta_part"  { mesh box 1 1 1; material missing_mat; }
            part "alpha_part" { mesh box 1 1 1; material alpha; pos [2, 0, 0]; }
            part "floor"      { mesh plane 4; material alpha; }
            instance "missing_part" { pos [0, 1, 0]; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (_, diags) = build_from_document(&doc);
        let mat_hint = diags
            .iter()
            .find(|d| d.message.contains("undefined material"))
            .and_then(|d| d.hint.as_deref())
            .expect("expected missing material hint");
        assert_eq!(
            mat_hint,
            "available materials: alpha, brass, default, glass, mango, zeta"
        );

        let inst_hint = diags
            .iter()
            .find(|d| d.message.contains("undefined part or asset"))
            .and_then(|d| d.hint.as_deref())
            .expect("expected missing part hint");
        assert_eq!(
            inst_hint,
            "available parts/imports: alpha_part, floor, zeta_part"
        );
    }

    #[test]
    fn ground_and_on_alignment_stack_cleanly_with_exposure() {
        let src = r#"
            render { exposure 0.5; }
            camera main { pos [0, 2, 6]; target [0, 1, 0]; exposure 1.0; }
            material m { base [0.8, 0.8, 0.8]; }
            part "base" { mesh box 2 0.4 2; rot [0, 15, 0]; ground true; material m; }
            part "top"  { mesh box 0.6 1.0 0.6; on "base.top"; material m; }
            part "side" { mesh box 0.5 0.5 0.5; on "base.right" 0.2; material m; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let compiled = compile(&graph).unwrap();
        assert!((compiled.render.exposure - 1.5).abs() < 1e-4);

        let audit = crate::audit::audit_scene(&compiled, 1.33);
        let b_base = &audit.parts[0];
        let b_top = &audit.parts[1];
        let b_side = &audit.parts[2];
        assert!(
            b_base.bbox_min[1].abs() < 1e-4,
            "base={:?}",
            b_base.bbox_min
        );
        assert!(
            (b_top.bbox_min[1] - b_base.bbox_max[1]).abs() < 1e-4,
            "top should sit flush on base: top={:?} base={:?}",
            b_top.bbox_min,
            b_base.bbox_max
        );
        assert!(
            (b_side.bbox_min[0] - (b_base.bbox_max[0] + 0.2)).abs() < 1e-4,
            "side gap should match 0.2m: side={:?} base={:?}",
            b_side.bbox_min,
            b_base.bbox_max
        );
    }

    #[test]
    fn easing_light_material_animation_and_tracking_work() {
        let src = r#"
            camera main { pos [0, 2, 6]; track "hero"; }
            material glow { base [0.2, 0.4, 0.8]; emission [1.0, 0.5, 0.1]; emission_strength 1.0; roughness 0.8; }
            part hero { mesh box 1 1 1; material glow; pos [0, 0.5, 0]; }
            light spot_key { type area; shape rect [1, 1]; pos [0, 4, 2]; track "hero"; power 20; color [1, 1, 1]; }
            animate hero {
                interpolation ease_in;
                pos 0 [0, 0.5, 0];
                pos 10 [4, 0.5, 0];
            }
            animate glow {
                interpolation smooth;
                emission_strength 0 1.0;
                emission_strength 10 5.0;
                roughness 0 0.8;
                roughness 10 0.2;
            }
            animate spot_key {
                interpolation ease_out;
                power 0 20.0;
                power 10 100.0;
                color 0 [1, 1, 1];
                color 10 [1, 0.4, 0.2];
            }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (mut graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");

        evaluate_at_frame(&mut graph, 5.0);
        let c5 = compile(&graph).unwrap();
        // EaseIn at t=0.5 gives u^3 = 0.125 -> hero.x = 0.5; tracked camera forward points right (+x).
        assert!(
            c5.camera.forward.x > 0.05,
            "camera should track moving hero: {:?}",
            c5.camera.forward
        );
        // Material animated at t=0.5 (smooth => 0.5): emission_strength = 3.0, roughness = 0.5.
        let g5 = c5.materials.iter().find(|m| m.name == "glow").unwrap();
        assert!((g5.emission_strength - 3.0).abs() < 1e-4);
        assert!((g5.roughness - 0.5).abs() < 1e-4);
        // Area light tracked & EaseOut power (1 - 0.5^3 = 0.875) -> power = 90.0.
        let lt = c5.lights.iter().find(|l| l.name == "spot_key").unwrap();
        assert!((lt.power - 90.0).abs() < 1e-3, "power={}", lt.power);

        evaluate_at_frame(&mut graph, 10.0);
        let c10 = compile(&graph).unwrap();
        let g10 = c10.materials.iter().find(|m| m.name == "glow").unwrap();
        assert!(c10.camera.forward.x > c5.camera.forward.x);
        assert!((g10.emission_strength - 5.0).abs() < 1e-4);
    }

    #[test]
    fn bpm_audio_and_overlay_compile_cleanly() {
        let src = r#"
            render { fps 24; bpm 120; }
            camera main { pos [0, 1, 4]; target [0, 0.5, 0]; }
            part box1 { mesh box 1 1 1; ground true; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
            audio intro_hit { type synth; synth boom; beat 2; duration 1.5; gain 0.9; pan -0.25; }
            overlay opening { type title; text "UMBRA FILM"; start_beat 0; end_beat 4; fade 6; size 3; }
            overlay scope { type bars; size 2.39; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let compiled = compile(&graph).unwrap();
        assert_eq!(compiled.audio_tracks.len(), 1);
        // 120 BPM = 2 beats/sec = 12 frames/beat at 24 fps -> beat 2 = frame 24.
        assert!((compiled.audio_tracks[0].start_frame - 24.0).abs() < 1e-3);
        assert_eq!(compiled.overlays.len(), 2);
        assert!((compiled.overlays[0].end_frame - 48.0).abs() < 1e-3);
    }

    #[test]
    fn step2_sdf_physics_and_particles_work() {
        let src = r#"
            render { width 64; height 48; samples 2; fps 24; }
            camera main { pos [0, 2.0, 6.0]; target [0, 0.8, 0]; }
            material matte { base [0.6, 0.6, 0.65]; roughness 0.8; }
            material ball_m { base [0.9, 0.35, 0.2]; roughness 0.25; }
            material spark_m { base [1.0, 0.7, 0.2]; emission [1.0, 0.6, 0.1]; emission_strength 4.0; }
            part floor { mesh plane 12 12; material matte; }
            part blob {
                mesh sdf 24 sphere [0,0,0] 0.55 smooth_union 0.2 capsule [0,0,0] [0.7,0.4,0] 0.25;
                material matte;
                pos [-2.0, 0.6, 0];
            }
            part ball {
                mesh sphere 0.4;
                material ball_m;
                pos [0, 3.0, 0];
                physics dynamic;
                mass 2.0;
                restitution 0.7;
            }
            emitter sparks {
                shape tetra;
                size 0.04;
                material spark_m;
                pos [1.8, 0.2, 0];
                dir [0, 1, 0];
                spread 30;
                speed 4.0;
                rate 40;
                count 48;
                lifetime 20;
            }
            light sun { type directional; direction [-0.4, -1.0, -0.4]; power 3.0; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (mut graph, diags) = build_from_document(&doc);
        let errs: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        assert!(errs.is_empty(), "{errs:?}");

        evaluate_at_frame(&mut graph, 0.0);
        let y0 = graph
            .nodes
            .iter()
            .find(|n| n.name == "ball")
            .unwrap()
            .local_trs
            .translation
            .y;
        evaluate_at_frame(&mut graph, 16.0);
        let c16 = compile(&graph).unwrap();
        let y16 = graph
            .nodes
            .iter()
            .find(|n| n.name == "ball")
            .unwrap()
            .local_trs
            .translation
            .y;
        assert!(
            y16 < y0,
            "dynamic ball should fall under gravity: y0={y0}, y16={y16}"
        );
        assert!(
            y16 >= 0.4 - 1e-3,
            "dynamic ball must collide with floor plane: y16={y16}"
        );
        assert!(!graph.particle_instances.is_empty());
        assert!(c16.use_tlas);
        assert!(c16.tlas.instances.len() > 5);
    }

    #[test]
    fn step3a_ik_track_region_morph_squash_and_blas_cache_work() {
        let src = r#"
            camera main { pos [0, 1.5, 6]; target [0, 1.0, 0]; }
            material m { base [0.7, 0.7, 0.75]; roughness 0.4; }
            skeleton arm_skel {
                bone upper none [0, 0, 0] [0, 0, 0];
                bone lower upper [0, 1.0, 0] [0, 0, 0];
                bone hand lower [0, 1.0, 0] [0, 0, 0];
                ik reach upper lower hand [0, 0, 1];
            }
            part arm {
                mesh cylinder 0.15 2.0;
                material m;
                skeleton arm_skel;
                skin auto;
                morph squash_m squash -0.35;
                morph pinch_m [0.25, 0.0, 0.0] [0, 0.5, 0] 0.6;
            }
            part target_ball { mesh sphere 0.2; material m; pos [1.4, 1.2, 0.8]; }
            part head { mesh box 0.4 0.4 0.5; material m; pos [0, 2.2, 0]; track "target_ball"; }
            part static_floor { mesh box 4 0.2 4; material m; pos [0, -0.1, 0]; }
            animate arm_skel.reach { pos 0 [0, 2.0, 0]; pos 10 [1.2, 1.0, 0.5]; }
            animate arm {
                morph squash_m 0 0.0;
                morph squash_m 10 1.0;
                morph pinch_m 0 0.0;
                morph pinch_m 10 1.0;
            }
            light sun { type directional; direction [-0.4, -1, -0.4]; power 3; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (mut graph, diags) = build_from_document(&doc);
        let errs: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        assert!(errs.is_empty(), "{errs:?}");

        // Static mesh has cached BLAS; rigged/morphed arm mesh stays uncached.
        assert!(graph.cached_blases.iter().any(|c| c.is_some()));

        evaluate_at_frame(&mut graph, 0.0);
        let b0 = graph
            .meshes
            .iter()
            .zip(graph.cached_blases.iter())
            .find_map(|(m, c)| if c.is_none() { Some(m.bounds()) } else { None })
            .unwrap();
        evaluate_at_frame(&mut graph, 10.0);
        let b10 = graph
            .meshes
            .iter()
            .zip(graph.cached_blases.iter())
            .find_map(|(m, c)| if c.is_none() { Some(m.bounds()) } else { None })
            .unwrap();
        assert!((b10.max.x - b0.max.x).abs() > 0.1 || (b10.max.y - b0.max.y).abs() > 0.1);

        // Tracked head node aims local +Z toward target_ball (+X, +Z).
        let head = graph.nodes.iter().find(|n| n.name == "head").unwrap();
        let head_fwd = head.transform.transform_vec(Vec3::Z).normalize();
        assert!(
            head_fwd.x > 0.4,
            "tracked head +Z should face +X target: {head_fwd:?}"
        );

        let _ = compile(&graph).unwrap();
    }
}
