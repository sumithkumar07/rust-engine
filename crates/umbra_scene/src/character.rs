//! Phase B character system: biped rig preset, clip library as data, and
//! clip placement expansion into ordinary [`NodeAnimation`] bone tracks.
//!
//! DSL surface (additive; existing scenes unchanged):
//! ```text
//! character "robot" { height 1.9; pos [-2.6, 0, 0]; rot [0, 90, 0]; }
//! part "arm_r" { mesh box 0.14 0.65 0.16; material metal;
//!                attach "robot.shoulder_r"; pos [0, -0.32, 0]; }
//! play "robot" { clip walk; from 0; to 59; speed 1.0; move [3.0, 0, 0]; }
//! play "robot" { clip wave; from 60; to 83; crossfade 6; }
//! ```
//! A `character` creates a skeleton with the standard biped joints below.
//! Parts/groups `attach`ed to `<character>.<joint>` pivot at that joint.
//! `play` placements expand deterministically to per-frame bone keyframes
//! evaluated by the existing animate machinery, so check/audit/determinism
//! are untouched. Diagnostics use the `CHR*` namespace.

use std::collections::BTreeMap;

use umbra_dsl::{Diagnostic, Span, Statement};
use umbra_math::Vec3;

use crate::rigging::{Bone, Skeleton};
use crate::{Interpolation, NodeAnimation};

/// Standard biped joints, parents before children.
pub const BIPED_JOINTS: &[&str] = &[
    "root",
    "hips",
    "spine",
    "chest",
    "neck",
    "head",
    "shoulder_l",
    "elbow_l",
    "wrist_l",
    "shoulder_r",
    "elbow_r",
    "wrist_r",
    "hip_l",
    "knee_l",
    "ankle_l",
    "hip_r",
    "knee_r",
    "ankle_r",
];

/// Built-in clip names.
pub const CLIP_NAMES: &[&str] = &["idle", "walk", "wave", "point", "lift", "look_at"];

#[derive(Clone, Debug)]
pub struct BipedProportions {
    pub height: f32,
    pub leg: f32,
    pub arm: f32,
    pub shoulder_width: f32,
    pub hip_width: f32,
}

impl Default for BipedProportions {
    fn default() -> Self {
        Self {
            height: 1.8,
            leg: 0.85,
            arm: 0.65,
            shoulder_width: 0.46,
            hip_width: 0.30,
        }
    }
}

fn bone(name: &str, parent: Option<usize>, pos: Vec3) -> Bone {
    Bone {
        name: name.to_string(),
        parent,
        rest_pos: pos,
        rest_rot_deg: Vec3::ZERO,
        inv_bind: umbra_math::Mat4::IDENTITY,
        local_pos: pos,
        local_rot_deg: Vec3::ZERO,
        local_rot_quat: None,
        global_pos: Vec3::ZERO,
    }
}

/// Build the standard biped skeleton. `pos`/`rot_deg` place the root in the
/// scene; proportions scale segment lengths (meters). The character faces
/// +Z at rest; rotate the root (e.g. `rot [0, 90, 0]`) to face +X.
pub fn biped_skeleton(name: &str, props: &BipedProportions, pos: Vec3, rot_deg: Vec3) -> Skeleton {
    let h = props.height.max(0.2);
    let leg = props.leg.clamp(0.1, h * 0.8);
    let arm = props.arm.max(0.1);
    let upper_arm = arm * 0.55;
    let forearm = arm * 0.45;
    let thigh = leg * 0.52;
    let shin = leg - thigh;
    let torso = (h - leg).max(0.2);
    let hips_y = leg;
    let spine_y = torso * 0.22;
    let chest_y = torso * 0.30;
    let neck_y = torso * 0.26;
    let head_y = torso * 0.22;
    let sw = props.shoulder_width.max(0.05) * 0.5;
    let hw = props.hip_width.max(0.05) * 0.5;
    // indices follow BIPED_JOINTS order
    let mut bones = vec![
        bone("root", None, pos),
        bone("hips", Some(0), Vec3::new(0.0, hips_y, 0.0)),
        bone("spine", Some(1), Vec3::new(0.0, spine_y, 0.0)),
        bone("chest", Some(2), Vec3::new(0.0, chest_y, 0.0)),
        bone("neck", Some(3), Vec3::new(0.0, neck_y, 0.0)),
        bone("head", Some(4), Vec3::new(0.0, head_y, 0.0)),
        bone("shoulder_l", Some(3), Vec3::new(-sw, neck_y * 0.7, 0.0)),
        bone("elbow_l", Some(6), Vec3::new(0.0, -upper_arm, 0.0)),
        bone("wrist_l", Some(7), Vec3::new(0.0, -forearm, 0.0)),
        bone("shoulder_r", Some(3), Vec3::new(sw, neck_y * 0.7, 0.0)),
        bone("elbow_r", Some(9), Vec3::new(0.0, -upper_arm, 0.0)),
        bone("wrist_r", Some(10), Vec3::new(0.0, -forearm, 0.0)),
        bone("hip_l", Some(1), Vec3::new(-hw, 0.0, 0.0)),
        bone("knee_l", Some(12), Vec3::new(0.0, -thigh, 0.0)),
        bone("ankle_l", Some(13), Vec3::new(0.0, -shin, 0.0)),
        bone("hip_r", Some(1), Vec3::new(hw, 0.0, 0.0)),
        bone("knee_r", Some(15), Vec3::new(0.0, -thigh, 0.0)),
        bone("ankle_r", Some(16), Vec3::new(0.0, -shin, 0.0)),
    ];
    bones[0].rest_rot_deg = rot_deg;
    // Phase B clips + Step 3 IK coexist: standard 2-bone chains so an
    // agent can also drive limbs by target (animate "<char>.arm_r" pos).
    let ik = |n: &str, u: usize, l: usize, e: usize, pole: Vec3| crate::rigging::IkChain {
        name: n.to_string(),
        upper_bone: u,
        lower_bone: l,
        end_bone: e,
        pole,
    };
    let ik_chains = vec![
        ik("arm_l", 6, 7, 8, Vec3::new(0.0, 0.0, -1.0)),
        ik("arm_r", 9, 10, 11, Vec3::new(0.0, 0.0, -1.0)),
        ik("leg_l", 12, 13, 14, Vec3::new(0.0, 0.0, 1.0)),
        ik("leg_r", 15, 16, 17, Vec3::new(0.0, 0.0, 1.0)),
    ];
    let mut skel = Skeleton {
        name: name.to_string(),
        bones,
        ik_chains,
    };
    skel.recompute_bind_poses();
    // recompute_bind_poses resets local_rot_deg from rest; keep root rotation.
    skel.bones[0].local_rot_deg = rot_deg;
    skel
}

/// Read a `character "name" { height ..; leg ..; arm ..; shoulder_width ..;
/// hip_width ..; pos [..]; rot [..]; }` statement into a biped skeleton.
pub fn read_character(stmt: &Statement, errors: &mut Vec<Diagnostic>) -> Skeleton {
    let mut props = BipedProportions::default();
    let mut pos = Vec3::ZERO;
    let mut rot = Vec3::ZERO;
    for e in &stmt.entries {
        match e.key.as_str() {
            "height" | "leg" | "arm" | "shoulder_width" | "hip_width" => {
                let Some(v) = e.value.as_number() else {
                    errors.push(
                        Diagnostic::error(
                            "CHR006",
                            format!("invalid value for '{}'", e.key),
                            e.span,
                        )
                        .with_hint("expected a positive number (meters)"),
                    );
                    continue;
                };
                if v <= 0.0 || !v.is_finite() {
                    errors.push(Diagnostic::error(
                        "CHR006",
                        format!("'{}' must be > 0, got {v}", e.key),
                        e.span,
                    ));
                    continue;
                }
                match e.key.as_str() {
                    "height" => props.height = v,
                    "leg" => props.leg = v,
                    "arm" => props.arm = v,
                    "shoulder_width" => props.shoulder_width = v,
                    _ => props.hip_width = v,
                }
            }
            "pos" | "rot" => match e.value.as_vec3() {
                Some(v) => {
                    if e.key == "pos" {
                        pos = Vec3::new(v[0], v[1], v[2]);
                    } else {
                        rot = Vec3::new(v[0], v[1], v[2]);
                    }
                }
                None => errors.push(
                    Diagnostic::error("CHR006", format!("invalid value for '{}'", e.key), e.span)
                        .with_hint("expected vec3 [x, y, z]"),
                ),
            },
            _ => {}
        }
    }
    biped_skeleton(stmt.name.as_deref().unwrap_or_default(), &props, pos, rot)
}

/// One clip placement from a `play` statement.
#[derive(Clone, Debug)]
pub struct ClipPlacement {
    pub character: String,
    pub clip: String,
    pub from: f32,
    pub to: f32,
    pub speed: f32,
    pub amplitude: f32,
    pub crossfade: f32,
    pub move_by: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub span: Span,
}

/// A sampled pose: joint rotation offsets (degrees) plus hips bob offset.
#[derive(Clone, Debug, Default)]
pub struct Pose {
    pub rot: BTreeMap<&'static str, Vec3>,
    pub hips_offset: Vec3,
}

impl Pose {
    fn set(&mut self, joint: &'static str, rot: Vec3) {
        self.rot.insert(joint, rot);
    }
    fn blend(&self, other: &Pose, t: f32) -> Pose {
        let mut out = Pose {
            hips_offset: self.hips_offset + (other.hips_offset - self.hips_offset) * t,
            ..Default::default()
        };
        for j in BIPED_JOINTS {
            let a = self.rot.get(j).copied().unwrap_or(Vec3::ZERO);
            let b = other.rot.get(j).copied().unwrap_or(Vec3::ZERO);
            out.rot.insert(j, a + (b - a) * t);
        }
        out
    }
}

/// Clip metadata: natural duration in frames at speed 1, looping.
pub fn clip_duration(clip: &str) -> Option<(f32, bool)> {
    Some(match clip {
        "idle" => (48.0, true),
        "walk" => (24.0, true),
        "wave" => (24.0, true),
        "point" => (24.0, false),
        "lift" => (36.0, false),
        "look_at" => (24.0, false),
        _ => return None,
    })
}

/// Sample a clip pose. `phase` is in clip cycles (1.0 = one full loop /
/// one full non-looping action); `amplitude` scales joint excursions.
pub fn sample_clip(clip: &str, phase: f32, amplitude: f32, yaw: f32, pitch: f32) -> Pose {
    let a = amplitude;
    let mut p = Pose::default();
    let tau = std::f32::consts::TAU;
    match clip {
        "idle" => {
            let s = (phase * tau).sin();
            p.set("chest", Vec3::new(2.0 * a * s, 0.0, 0.0));
            p.set("shoulder_l", Vec3::new(0.0, 0.0, -4.0 - 2.0 * a * s));
            p.set("shoulder_r", Vec3::new(0.0, 0.0, 4.0 + 2.0 * a * s));
            p.set("elbow_l", Vec3::new(-8.0, 0.0, 0.0));
            p.set("elbow_r", Vec3::new(-8.0, 0.0, 0.0));
            p.set(
                "head",
                Vec3::new(0.0, 6.0 * a * (phase * tau * 0.5).sin(), 0.0),
            );
            p.hips_offset = Vec3::new(0.0, 0.01 * a * s, 0.0);
        }
        "walk" => {
            let s = (phase * tau).sin();
            let c = (phase * tau).cos();
            let swing = 32.0 * a;
            p.set("hip_l", Vec3::new(swing * s, 0.0, 0.0));
            p.set("hip_r", Vec3::new(-swing * s, 0.0, 0.0));
            // knees bend while the leg swings forward (sin derivative > 0 side)
            p.set("knee_l", Vec3::new(38.0 * a * (-c).max(0.0), 0.0, 0.0));
            p.set("knee_r", Vec3::new(38.0 * a * c.max(0.0), 0.0, 0.0));
            p.set("ankle_l", Vec3::new(-12.0 * a * s, 0.0, 0.0));
            p.set("ankle_r", Vec3::new(12.0 * a * s, 0.0, 0.0));
            p.set("shoulder_l", Vec3::new(-24.0 * a * s, 0.0, -5.0));
            p.set("shoulder_r", Vec3::new(24.0 * a * s, 0.0, 5.0));
            p.set("elbow_l", Vec3::new(-18.0 - 8.0 * a * s, 0.0, 0.0));
            p.set("elbow_r", Vec3::new(-18.0 + 8.0 * a * s, 0.0, 0.0));
            p.set("spine", Vec3::new(4.0, 5.0 * a * s, 0.0));
            p.set("chest", Vec3::new(2.0, -6.0 * a * s, 0.0));
            p.set("head", Vec3::new(0.0, 3.0 * a * s, 0.0));
            p.hips_offset = Vec3::new(0.0, 0.035 * a * (phase * tau * 2.0).sin().abs(), 0.0);
        }
        "wave" => {
            let raise = smoothstep((phase * 1.5).min(1.0));
            let wiggle = (phase * tau * 2.0).sin();
            p.set(
                "shoulder_r",
                Vec3::new(0.0, 0.0, 155.0 * raise * a.min(1.2)),
            );
            p.set("elbow_r", Vec3::new(0.0, 0.0, 28.0 * a * wiggle * raise));
            p.set("shoulder_l", Vec3::new(0.0, 0.0, -5.0));
            p.set("elbow_l", Vec3::new(-10.0, 0.0, 0.0));
            p.set("head", Vec3::new(0.0, 0.0, -6.0 * raise));
            p.set("chest", Vec3::new(0.0, 0.0, -3.0 * raise));
        }
        "point" => {
            let raise = smoothstep(phase.clamp(0.0, 1.0));
            p.set("shoulder_r", Vec3::new(-88.0 * raise * a, 0.0, 4.0));
            p.set("elbow_r", Vec3::new(-4.0 * raise, 0.0, 0.0));
            p.set("shoulder_l", Vec3::new(0.0, 0.0, -5.0));
            p.set("head", Vec3::new(0.0, -10.0 * raise, 0.0));
            p.set("chest", Vec3::new(0.0, -8.0 * raise, 0.0));
        }
        "lift" => {
            // crouch -> lift overhead -> hold: envelope over the action
            let u = phase.clamp(0.0, 1.0);
            let crouch = (u * std::f32::consts::PI).sin();
            let raise = smoothstep(((u - 0.25) / 0.5).clamp(0.0, 1.0));
            p.set("hip_l", Vec3::new(-38.0 * crouch * a, 0.0, 0.0));
            p.set("hip_r", Vec3::new(-38.0 * crouch * a, 0.0, 0.0));
            p.set("knee_l", Vec3::new(52.0 * crouch * a, 0.0, 0.0));
            p.set("knee_r", Vec3::new(52.0 * crouch * a, 0.0, 0.0));
            p.set("ankle_l", Vec3::new(-16.0 * crouch * a, 0.0, 0.0));
            p.set("ankle_r", Vec3::new(-16.0 * crouch * a, 0.0, 0.0));
            p.set(
                "spine",
                Vec3::new(22.0 * crouch * a - 6.0 * raise, 0.0, 0.0),
            );
            let arm = -30.0 * crouch - 125.0 * raise;
            p.set("shoulder_l", Vec3::new(arm * a, 0.0, -8.0));
            p.set("shoulder_r", Vec3::new(arm * a, 0.0, 8.0));
            p.set("elbow_l", Vec3::new(-14.0, 0.0, 0.0));
            p.set("elbow_r", Vec3::new(-14.0, 0.0, 0.0));
            p.set("head", Vec3::new(-14.0 * raise, 0.0, 0.0));
            p.hips_offset = Vec3::new(0.0, -0.16 * crouch * a, 0.0);
        }
        "look_at" => {
            let u = smoothstep(phase.clamp(0.0, 1.0));
            p.set("neck", Vec3::new(pitch * 0.4 * u, yaw * 0.4 * u, 0.0));
            p.set("head", Vec3::new(pitch * 0.6 * u, yaw * 0.6 * u, 0.0));
            p.set("chest", Vec3::new(0.0, yaw * 0.15 * u, 0.0));
            p.set("shoulder_l", Vec3::new(0.0, 0.0, -4.0));
            p.set("shoulder_r", Vec3::new(0.0, 0.0, 4.0));
        }
        _ => {}
    }
    p
}

fn smoothstep(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Parse a `play "character" { clip walk; from 0; to 59; ... }` statement.
pub fn read_placement(stmt: &Statement, errors: &mut Vec<Diagnostic>) -> Option<ClipPlacement> {
    let mut pl = ClipPlacement {
        character: stmt.name.clone().unwrap_or_default(),
        clip: String::new(),
        from: 0.0,
        to: 0.0,
        speed: 1.0,
        amplitude: 1.0,
        crossfade: 0.0,
        move_by: Vec3::ZERO,
        yaw: 30.0,
        pitch: 0.0,
        span: stmt.span,
    };
    let mut have_from = false;
    let mut have_to = false;
    for e in &stmt.entries {
        match e.key.as_str() {
            "clip" => {
                if let Some(s) = e.value.as_str() {
                    pl.clip = s.to_string();
                }
            }
            "from" | "to" | "speed" | "amplitude" | "crossfade" | "yaw" | "pitch" => {
                let Some(v) = e.value.as_number() else {
                    errors.push(
                        Diagnostic::error(
                            "CHR006",
                            format!("invalid value for '{}'", e.key),
                            e.span,
                        )
                        .with_hint("expected a number"),
                    );
                    continue;
                };
                match e.key.as_str() {
                    "from" => {
                        pl.from = v;
                        have_from = true;
                    }
                    "to" => {
                        pl.to = v;
                        have_to = true;
                    }
                    "speed" => pl.speed = v,
                    "amplitude" => pl.amplitude = v,
                    "crossfade" => pl.crossfade = v,
                    "yaw" => pl.yaw = v,
                    _ => pl.pitch = v,
                }
            }
            "move" => match e.value.as_vec3() {
                Some(v) => pl.move_by = Vec3::new(v[0], v[1], v[2]),
                None => errors.push(
                    Diagnostic::error("CHR006", "invalid value for 'move'", e.span).with_hint(
                        "expected vec3 [dx, dy, dz] root translation over the placement",
                    ),
                ),
            },
            _ => {}
        }
    }
    if pl.clip.is_empty() {
        errors.push(
            Diagnostic::error("CHR002", "play is missing a clip", stmt.span)
                .with_hint(format!("available clips: {}", CLIP_NAMES.join(", "))),
        );
        return None;
    }
    if !have_from || !have_to || pl.to < pl.from {
        errors.push(
            Diagnostic::error(
                "CHR006",
                format!(
                    "play '{}' needs from <= to (got {}..={})",
                    pl.clip, pl.from, pl.to
                ),
                stmt.span,
            )
            .with_hint("e.g. play \"robot\" { clip walk; from 0; to 59; }"),
        );
        return None;
    }
    if pl.speed <= 0.0 || !pl.speed.is_finite() {
        errors.push(Diagnostic::error(
            "CHR006",
            format!("play speed must be > 0, got {}", pl.speed),
            stmt.span,
        ));
        return None;
    }
    Some(pl)
}

fn pose_at(pl: &ClipPlacement, frame: f32) -> Pose {
    let (dur, looping) = clip_duration(&pl.clip).unwrap_or((24.0, true));
    let local = (frame - pl.from).max(0.0) * pl.speed;
    let phase = if looping {
        local / dur
    } else {
        (local / dur).min(1.0)
    };
    sample_clip(&pl.clip, phase, pl.amplitude, pl.yaw, pl.pitch)
}

/// Expand placements for all characters into bone [`NodeAnimation`] tracks.
/// Validates character/clip existence, overlap, and foot-slide; appends
/// diagnostics. Deterministic: same input -> same keyframes.
pub fn expand_placements(
    placements: &[ClipPlacement],
    skeletons: &[Skeleton],
    errors: &mut Vec<Diagnostic>,
) -> Vec<NodeAnimation> {
    let mut out = Vec::new();
    // group by character, preserving statement order within a character
    let mut by_char: BTreeMap<&str, Vec<&ClipPlacement>> = BTreeMap::new();
    for pl in placements {
        by_char.entry(pl.character.as_str()).or_default().push(pl);
    }
    for (char_name, mut pls) in by_char {
        let Some(skel) = skeletons.iter().find(|s| s.name == char_name) else {
            for pl in &pls {
                errors.push(
                    Diagnostic::error(
                        "CHR001",
                        format!("undefined character '{char_name}' in play"),
                        pl.span,
                    )
                    .with_hint("declare it first: character \"name\" { height 1.8; }"),
                );
            }
            continue;
        };
        pls.sort_by(|a, b| a.from.total_cmp(&b.from));
        let mut valid: Vec<&ClipPlacement> = Vec::new();
        for pl in pls {
            if clip_duration(&pl.clip).is_none() {
                errors.push(
                    Diagnostic::error("CHR002", format!("unknown clip '{}'", pl.clip), pl.span)
                        .with_hint(format!("available clips: {}", CLIP_NAMES.join(", "))),
                );
                continue;
            }
            if let Some(prev) = valid.last() {
                if pl.from <= prev.to {
                    errors.push(
                        Diagnostic::error(
                            "CHR004",
                            format!(
                                "overlapping clips on '{char_name}': '{}' ({}..={}) overlaps '{}' ({}..={})",
                                pl.clip, pl.from, pl.to, prev.clip, prev.from, prev.to
                            ),
                            pl.span,
                        )
                        .with_hint("sequence clips back to back and use crossfade for blending"),
                    );
                    continue;
                }
            }
            // foot-slide: walk stride vs root translation
            if pl.clip == "walk" {
                let leg = skel
                    .bones
                    .iter()
                    .find(|b| b.name == "hips")
                    .map(|b| b.rest_pos.y)
                    .unwrap_or(0.85);
                let cycles = (pl.to - pl.from + 1.0) * pl.speed / 24.0;
                let stride = 2.0 * leg * (32.0f32.to_radians() * pl.amplitude).sin();
                let expected = cycles * 2.0 * stride;
                let moved = Vec3::new(pl.move_by.x, 0.0, pl.move_by.z).length();
                if moved > 0.01 && expected > 0.01 {
                    let ratio = moved / expected;
                    if !(0.65..=1.5).contains(&ratio) {
                        errors.push(
                            Diagnostic::warning(
                                "CHR005",
                                format!(
                                    "possible foot slide on '{char_name}': walk expects ~{expected:.2} m of root travel, move gives {moved:.2} m"
                                ),
                                pl.span,
                            )
                            .with_hint("adjust move, speed, or amplitude so stride matches travel"),
                        );
                    }
                }
            }
            valid.push(pl);
        }
        if valid.is_empty() {
            continue;
        }
        // per-joint key tracks, one key per frame
        let mut rot_tracks: BTreeMap<&'static str, Vec<(f32, Vec3)>> = BTreeMap::new();
        let mut hips_track: Vec<(f32, Vec3)> = Vec::new();
        let mut root_track: Vec<(f32, Vec3)> = Vec::new();
        let hips_rest = skel
            .bones
            .iter()
            .find(|b| b.name == "hips")
            .map(|b| b.rest_pos)
            .unwrap_or(Vec3::ZERO);
        let root_rest = skel
            .bones
            .iter()
            .find(|b| b.name == "root")
            .map(|b| b.rest_pos)
            .unwrap_or(Vec3::ZERO);
        let mut root_offset = Vec3::ZERO;
        for (i, pl) in valid.iter().enumerate() {
            let start = pl.from.round() as i64;
            let end = pl.to.round() as i64;
            for f in start..=end {
                let frame = f as f32;
                let mut pose = pose_at(pl, frame);
                if i > 0 && pl.crossfade > 0.0 {
                    let into = frame - pl.from;
                    if into < pl.crossfade {
                        let prev = valid[i - 1];
                        let prev_pose = pose_at(prev, prev.to + into);
                        let t = smoothstep((into + 1.0) / (pl.crossfade + 1.0));
                        pose = prev_pose.blend(&pose, t);
                    }
                }
                for j in BIPED_JOINTS {
                    if *j == "root" {
                        continue;
                    }
                    let rot = pose.rot.get(j).copied().unwrap_or(Vec3::ZERO);
                    rot_tracks.entry(j).or_default().push((frame, rot));
                }
                hips_track.push((frame, hips_rest + pose.hips_offset));
                let span = (pl.to - pl.from).max(1.0);
                let progress = ((frame - pl.from) / span).clamp(0.0, 1.0);
                root_track.push((frame, root_rest + root_offset + pl.move_by * progress));
            }
            root_offset += pl.move_by;
        }
        for (joint, keys) in rot_tracks {
            if keys.iter().all(|(_, r)| r.length_squared() < 1e-9) {
                continue;
            }
            out.push(NodeAnimation {
                target: format!("{char_name}.{joint}"),
                interpolation: Interpolation::Linear,
                pos: Vec::new(),
                rot: keys,
                scale: Vec::new(),
                cam_target: Vec::new(),
                fov: Vec::new(),
                power: Vec::new(),
                color: Vec::new(),
                base: Vec::new(),
                emission: Vec::new(),
                emission_strength: Vec::new(),
                roughness: Vec::new(),
                metallic: Vec::new(),
                opacity: Vec::new(),
                morphs: std::collections::HashMap::new(),
                span: valid[0].span,
            });
        }
        for (joint, keys) in [("hips", hips_track), ("root", root_track)] {
            out.push(NodeAnimation {
                target: format!("{char_name}.{joint}"),
                interpolation: Interpolation::Linear,
                pos: keys,
                rot: Vec::new(),
                scale: Vec::new(),
                cam_target: Vec::new(),
                fov: Vec::new(),
                power: Vec::new(),
                color: Vec::new(),
                base: Vec::new(),
                emission: Vec::new(),
                emission_strength: Vec::new(),
                roughness: Vec::new(),
                metallic: Vec::new(),
                opacity: Vec::new(),
                morphs: std::collections::HashMap::new(),
                span: valid[0].span,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn placement(clip: &str, from: f32, to: f32) -> ClipPlacement {
        ClipPlacement {
            character: "robot".into(),
            clip: clip.into(),
            from,
            to,
            speed: 1.0,
            amplitude: 1.0,
            crossfade: 0.0,
            move_by: Vec3::ZERO,
            yaw: 30.0,
            pitch: 0.0,
            span: Span::default(),
        }
    }

    #[test]
    fn biped_has_standard_joints_and_proportions() {
        let skel = biped_skeleton(
            "robot",
            &BipedProportions::default(),
            Vec3::ZERO,
            Vec3::ZERO,
        );
        let names: Vec<&str> = skel.bones.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(names, BIPED_JOINTS);
        let head = skel.bones.iter().find(|b| b.name == "head").unwrap();
        assert!(head.global_pos.y > 1.4 && head.global_pos.y < 1.9);
        let ankle = skel.bones.iter().find(|b| b.name == "ankle_l").unwrap();
        assert!(
            ankle.global_pos.y.abs() < 0.05,
            "ankle at ground: {}",
            ankle.global_pos.y
        );
    }

    #[test]
    fn clip_expansion_is_deterministic() {
        let skel = biped_skeleton(
            "robot",
            &BipedProportions::default(),
            Vec3::ZERO,
            Vec3::ZERO,
        );
        let pls = vec![placement("walk", 0.0, 47.0)];
        let mut e1 = Vec::new();
        let a = expand_placements(&pls, std::slice::from_ref(&skel), &mut e1);
        let mut e2 = Vec::new();
        let b = expand_placements(&pls, &[skel], &mut e2);
        assert!(e1.is_empty() && e2.is_empty());
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.target, y.target);
            assert_eq!(x.rot, y.rot);
            assert_eq!(x.pos, y.pos);
        }
        // walk actually swings hips legs in opposition
        let hip_l = a.iter().find(|t| t.target == "robot.hip_l").unwrap();
        let hip_r = a.iter().find(|t| t.target == "robot.hip_r").unwrap();
        assert!(hip_l.rot[6].1.x > 20.0 && hip_r.rot[6].1.x < -20.0);
    }

    #[test]
    fn unknown_character_clip_and_overlap_diagnostics() {
        let skel = biped_skeleton(
            "robot",
            &BipedProportions::default(),
            Vec3::ZERO,
            Vec3::ZERO,
        );
        let mut errs = Vec::new();
        let mut bad = placement("dance", 0.0, 10.0);
        expand_placements(
            std::slice::from_ref(&bad),
            std::slice::from_ref(&skel),
            &mut errs,
        );
        assert!(errs.iter().any(|d| d.code == "CHR002"));
        bad.character = "ghost".into();
        bad.clip = "walk".into();
        errs.clear();
        expand_placements(
            std::slice::from_ref(&bad),
            std::slice::from_ref(&skel),
            &mut errs,
        );
        assert!(errs.iter().any(|d| d.code == "CHR001"));
        errs.clear();
        let pls = vec![placement("walk", 0.0, 47.0), placement("wave", 40.0, 63.0)];
        expand_placements(&pls, &[skel], &mut errs);
        assert!(errs.iter().any(|d| d.code == "CHR004"));
    }

    #[test]
    fn crossfade_is_continuous() {
        let skel = biped_skeleton(
            "robot",
            &BipedProportions::default(),
            Vec3::ZERO,
            Vec3::ZERO,
        );
        let mut wave = placement("wave", 48.0, 71.0);
        wave.crossfade = 8.0;
        let pls = vec![placement("walk", 0.0, 47.0), wave];
        let mut errs = Vec::new();
        let tracks = expand_placements(&pls, &[skel], &mut errs);
        assert!(errs.is_empty(), "{errs:?}");
        let shoulder = tracks
            .iter()
            .find(|t| t.target == "robot.shoulder_r")
            .unwrap();
        // no pose jump larger than 25 degrees between consecutive frames
        for w in shoulder.rot.windows(2) {
            let d = (w[1].1 - w[0].1).length();
            assert!(d < 25.0, "jump {d} at frame {}", w[1].0);
        }
    }
}
