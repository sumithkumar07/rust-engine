//! Asset library (Phase C): reusable presets an agent drops into a scene
//! with one line instead of modeling from raw primitives every time.
//!
//! In scene DSL: `use robot as hero { pos [-1,0,0]; rot 90; scale 1.0; color [0.8,0.3,0.1]; }`
//! (`rot` is yaw degrees; all keys optional). Expansion happens in the
//! facade pipeline ([`expand_scene_assets`]) before parsing, so check,
//! render, export, MCP, and the movie layer all support it. Presets are
//! deterministic DSL fragments; material/part names are prefixed with the
//! instance name so several instances never collide. Part names use a
//! `<instance>__<part>` double-underscore marker so the spatial audit
//! can recognise intentional intra-asset contact (door seated in a
//! cottage wall, limbs at character joints) and not warn an asset
//! against itself. Characters declare a
//! Phase B `character` rig named after the instance, so
//! `play "hero" { clip walk; ... }` works immediately.

use crate::{Diagnostic, Span, UmbraError};

/// Every preset name, for spec/discovery. Keep sorted-ish by category.
pub const ASSET_PRESETS: &[&str] = &[
    "robot",
    "alien", // characters (rigged, play clips by instance name)
    "star",
    "tree",
    "cottage",
    "lamp",
    "rock",
    "signpost", // props
    "set_day",
    "set_night", // ground + sky + lighting rigs
];

#[derive(Clone, Debug)]
pub struct AssetParams {
    pub pos: [f32; 3],
    pub rot_y_deg: f32,
    pub scale: f32,
    pub color: Option<[f32; 3]>,
}

impl Default for AssetParams {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            rot_y_deg: 0.0,
            scale: 1.0,
            color: None,
        }
    }
}

fn f(v: f32) -> String {
    let s = format!("{v:.4}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}
fn v3(v: [f32; 3]) -> String {
    format!("[{}, {}, {}]", f(v[0]), f(v[1]), f(v[2]))
}

/// Generate the DSL fragment for one preset instance. The fragment is meant
/// to sit inside `scene "..." { ... }`.
pub fn asset_dsl(preset: &str, instance: &str, p: &AssetParams) -> Result<String, UmbraError> {
    let n = instance;
    let main = p.color.unwrap_or(match preset {
        "alien" => [0.35, 0.85, 0.45],
        "tree" => [0.08, 0.32, 0.16],
        "cottage" => [0.75, 0.62, 0.45],
        "rock" => [0.42, 0.42, 0.46],
        _ => [0.85, 0.35, 0.15],
    });
    let s = match preset {
        "robot" | "alien" => character_dsl(preset, n, p, main),
        "star" => format!(
            "material {n}_glow {{ emission [6.0, 4.2, 1.2]; }}\n\
             group \"{n}\" {{ pos {}; rot [0, {}, 0]; scale {};\n\
             part \"{n}__core\" {{ mesh sphere 0.22; material {n}_glow; subdiv 1; }}\n\
             part \"{n}__spike_v\" {{ mesh box 0.07 0.72 0.07; material {n}_glow; }}\n\
             part \"{n}__spike_h\" {{ mesh box 0.72 0.07 0.07; material {n}_glow; }} }}\n\
             light {n}_light {{ type point; pos {}; color [1.0, 0.8, 0.45]; power 10.0; }}\n",
            v3(p.pos), f(p.rot_y_deg), v3([p.scale, p.scale, p.scale]),
            v3([p.pos[0], p.pos[1] + 0.3 * p.scale, p.pos[2] + 0.4])
        ),
        "tree" => format!(
            "material {n}_trunk {{ base [0.25, 0.16, 0.10]; roughness 0.9; }}\n\
             material {n}_leaf {{ base {}; roughness 0.9; }}\n\
             group \"{n}\" {{ pos {}; rot [0, {}, 0]; scale {};\n\
             part \"{n}__trunk_p\" {{ mesh cylinder 0.09 0.8; material {n}_trunk; pos [0, 0.4, 0]; }}\n\
             part \"{n}__cone1\" {{ mesh cone 0.62 1.5; material {n}_leaf; pos [0, 1.35, 0]; }}\n\
             part \"{n}__cone2\" {{ mesh cone 0.45 1.1; material {n}_leaf; pos [0, 2.0, 0]; }} }}\n",
            v3(main), v3(p.pos), f(p.rot_y_deg), v3([p.scale, p.scale, p.scale])
        ),
        "cottage" => format!(
            "material {n}_wall {{ base {}; roughness 0.85; }}\n\
             material {n}_roof {{ base [0.55, 0.22, 0.14]; roughness 0.8; }}\n\
             material {n}_door {{ base [0.30, 0.18, 0.10]; roughness 0.9; }}\n\
             material {n}_window {{ emission [2.4, 1.7, 0.8]; }}\n\
             group \"{n}\" {{ pos {}; rot [0, {}, 0]; scale {};\n\
             part \"{n}__body\" {{ mesh box 1.8 1.3 1.5; material {n}_wall; pos [0, 0.65, 0]; }}\n\
             part \"{n}__roof_p\" {{ mesh cone 1.55 0.85; material {n}_roof; pos [0, 1.72, 0]; rot [0, 45, 0]; scale [1, 1, 0.82]; }}\n\
             part \"{n}__door_p\" {{ mesh box 0.42 0.85 0.06; material {n}_door; pos [-0.35, 0.43, 0.76]; }}\n\
             part \"{n}__win_p\" {{ mesh box 0.45 0.45 0.06; material {n}_window; pos [0.45, 0.8, 0.76]; }}\n\
             part \"{n}__chimney\" {{ mesh box 0.28 0.7 0.28; material {n}_door; pos [0.55, 1.95, -0.3]; }} }}\n",
            v3(main), v3(p.pos), f(p.rot_y_deg), v3([p.scale, p.scale, p.scale])
        ),
        "lamp" => format!(
            "material {n}_post {{ base [0.16, 0.16, 0.18]; metallic 0.7; roughness 0.45; }}\n\
             material {n}_bulb {{ emission [3.2, 2.4, 1.3]; }}\n\
             group \"{n}\" {{ pos {}; rot [0, {}, 0]; scale {};\n\
             part \"{n}__pole\" {{ mesh cylinder 0.045 1.9; material {n}_post; pos [0, 0.95, 0]; }}\n\
             part \"{n}__head\" {{ mesh sphere 0.17; material {n}_bulb; pos [0, 2.0, 0]; }}\n\
             part \"{n}__cap\" {{ mesh cone 0.3 0.25; material {n}_post; pos [0, 2.22, 0]; }} }}\n\
             light {n}_light {{ type point; pos {}; color [1.0, 0.85, 0.55]; power 12.0; }}\n",
            v3(p.pos), f(p.rot_y_deg), v3([p.scale, p.scale, p.scale]),
            v3([p.pos[0], p.pos[1] + 2.0 * p.scale, p.pos[2] + 0.3])
        ),
        "rock" => format!(
            "material {n}_stone {{ base {}; roughness 0.95; }}\n\
             group \"{n}\" {{ pos {}; rot [0, {}, 0]; scale {};\n\
             part \"{n}__main\" {{ mesh sphere 0.42; material {n}_stone; pos [0, 0.26, 0]; scale [1.15, 0.72, 0.9]; subdiv 1; }}\n\
             part \"{n}__small\" {{ mesh sphere 0.24; material {n}_stone; pos [0.42, 0.14, 0.18]; scale [1, 0.7, 1]; subdiv 1; }} }}\n",
            v3(main), v3(p.pos), f(p.rot_y_deg), v3([p.scale, p.scale, p.scale])
        ),
        "signpost" => format!(
            "material {n}_wood {{ base [0.38, 0.25, 0.14]; roughness 0.9; }}\n\
             material {n}_board {{ base {}; roughness 0.85; }}\n\
             group \"{n}\" {{ pos {}; rot [0, {}, 0]; scale {};\n\
             part \"{n}__pole\" {{ mesh cylinder 0.05 1.5; material {n}_wood; pos [0, 0.75, 0]; }}\n\
             part \"{n}__sign1\" {{ mesh box 0.85 0.2 0.05; material {n}_board; pos [0.28, 1.32, 0]; rot [0, 0, -4]; }}\n\
             part \"{n}__sign2\" {{ mesh box 0.7 0.2 0.05; material {n}_wood; pos [-0.22, 1.02, 0]; rot [0, 0, 5]; }} }}\n",
            v3(main), v3(p.pos), f(p.rot_y_deg), v3([p.scale, p.scale, p.scale])
        ),
        "set_day" => format!(
            "material {n}_ground {{ base {}; roughness 0.95; }}\n\
             part \"{n}__ground_p\" {{ mesh plane 40; material {n}_ground; pos {}; }}\n\
             light {n}_sun {{ type directional; direction [0.45, -1.0, -0.35]; color [1.0, 0.95, 0.85]; power 3.2; }}\n\
             light {n}_fill {{ type directional; direction [-0.6, -0.4, 0.8]; color [0.55, 0.65, 0.85]; power 0.7; }}\n\
             environment {{ color [0.35, 0.55, 0.85]; strength 0.55; }}\n",
            v3(p.color.unwrap_or([0.22, 0.42, 0.20])), v3(p.pos)
        ),
        "set_night" => format!(
            "material {n}_ground {{ base {}; roughness 0.95; }}\n\
             material {n}_moon {{ emission [1.6, 1.7, 1.9]; }}\n\
             part \"{n}__ground_p\" {{ mesh plane 40; material {n}_ground; pos {}; }}\n\
             part \"{n}__moon_p\" {{ mesh sphere 0.7; material {n}_moon; pos [-3.6, 3.8, -7]; }}\n\
             part \"{n}__star1\" {{ mesh sphere 0.05; material {n}_moon; pos [-1.6, 3.3, -6]; }}\n\
             part \"{n}__star2\" {{ mesh sphere 0.04; material {n}_moon; pos [0.8, 3.9, -6]; }}\n\
             part \"{n}__star3\" {{ mesh sphere 0.05; material {n}_moon; pos [2.8, 3.2, -6]; }}\n\
             light {n}_moonlight {{ type directional; direction [0.4, -1.0, -0.3]; color [0.75, 0.85, 1.0]; power 2.2; }}\n\
             environment {{ color [0.015, 0.025, 0.06]; strength 1.0; }}\n",
            v3(p.color.unwrap_or([0.10, 0.22, 0.16])), v3(p.pos)
        ),
        other => {
            return Err(UmbraError::Usage {
                diagnostics: vec![Diagnostic::error(
                    "AST001",
                    format!("unknown asset preset '{other}'"),
                    Span::default(),
                )
                .with_hint(format!("available presets: {}", ASSET_PRESETS.join(", ")))],
                scene: None,
            });
        }
    };
    Ok(s)
}

fn character_dsl(kind: &str, n: &str, p: &AssetParams, main: [f32; 3]) -> String {
    // Proportions: robot tall/blocky, alien small with a big head.
    let (height, leg, arm, shoulder, hip) = if kind == "alien" {
        (1.25, 0.45, 0.55, 0.52, 0.26)
    } else {
        (1.9, 0.8, 0.7, 0.92, 0.32)
    };
    let h = height * p.scale;
    let head = if kind == "alien" {
        format!(
            "part \"{n}__head\" {{ mesh sphere 0.34; material {n}_main; attach \"{n}.head\"; pos [0, 0.26, 0]; scale [1, 1.12, 0.95]; subdiv 1; }}\n\
             part \"{n}__eye_l\" {{ mesh sphere 0.085; material {n}_eye; attach \"{n}.head\"; pos [-0.15, 0.3, 0.29]; scale [1, 1.5, 0.6]; }}\n\
             part \"{n}__eye_r\" {{ mesh sphere 0.085; material {n}_eye; attach \"{n}.head\"; pos [0.15, 0.3, 0.29]; scale [1, 1.5, 0.6]; }}\n\
             part \"{n}__ant_l\" {{ mesh cylinder 0.018 0.34; material {n}_main; attach \"{n}.head\"; pos [-0.16, 0.72, 0]; rot [0, 0, 18]; }}\n\
             part \"{n}__ant_r\" {{ mesh cylinder 0.018 0.34; material {n}_main; attach \"{n}.head\"; pos [0.16, 0.72, 0]; rot [0, 0, -18]; }}\n\
             part \"{n}__ant_tip_l\" {{ mesh sphere 0.05; material {n}_glow; attach \"{n}.head\"; pos [-0.21, 0.88, 0]; }}\n\
             part \"{n}__ant_tip_r\" {{ mesh sphere 0.05; material {n}_glow; attach \"{n}.head\"; pos [0.21, 0.88, 0]; }}\n"
        )
    } else {
        format!(
            "part \"{n}__head\" {{ mesh box 0.58 0.5 0.5; material {n}_metal; attach \"{n}.head\"; pos [0, 0.16, 0]; }}\n\
             part \"{n}__eye_l\" {{ mesh sphere 0.07; material {n}_eye; attach \"{n}.head\"; pos [-0.14, 0.2, 0.26]; }}\n\
             part \"{n}__eye_r\" {{ mesh sphere 0.07; material {n}_eye; attach \"{n}.head\"; pos [0.14, 0.2, 0.26]; }}\n\
             part \"{n}__antenna\" {{ mesh cylinder 0.025 0.35; material {n}_metal; attach \"{n}.head\"; pos [0, 0.55, 0]; }}\n\
             part \"{n}__antenna_tip\" {{ mesh sphere 0.06; material {n}_glow; attach \"{n}.head\"; pos [0, 0.76, 0]; }}\n"
        )
    };
    let limb = if kind == "alien" {
        n.to_string() + "_main"
    } else {
        n.to_string() + "_metal"
    };
    format!(
        "material {n}_main {{ base {}; roughness 0.55; }}\n\
         material {n}_metal {{ base [0.55, 0.62, 0.70]; metallic 0.9; roughness 0.35; }}\n\
         material {n}_eye {{ emission [0.4, 2.2, 2.6]; }}\n\
         material {n}_glow {{ emission [6.0, 4.2, 1.2]; }}\n\
         character \"{n}\" {{ height {}; leg {}; arm {}; shoulder_width {}; hip_width {}; pos {}; rot [0, {}, 0]; }}\n\
         part \"{n}__pelvis\" {{ mesh box 0.5 0.3 0.38; material {n}_main; attach \"{n}.hips\"; pos [0, 0.06, 0]; scale {}; }}\n\
         part \"{n}__body\" {{ mesh box 0.66 0.66 0.46; material {n}_main; attach \"{n}.spine\"; pos [0, 0.32, 0]; scale {}; }}\n\
         {head}\
         part \"{n}__upper_arm_l\" {{ mesh box 0.13 0.38 0.15; material {limb}; attach \"{n}.shoulder_l\"; pos [0, -0.18, 0]; }}\n\
         part \"{n}__forearm_l\" {{ mesh box 0.11 0.32 0.13; material {limb}; attach \"{n}.elbow_l\"; pos [0, -0.15, 0]; }}\n\
         part \"{n}__upper_arm_r\" {{ mesh box 0.13 0.38 0.15; material {limb}; attach \"{n}.shoulder_r\"; pos [0, -0.18, 0]; }}\n\
         part \"{n}__forearm_r\" {{ mesh box 0.11 0.32 0.13; material {limb}; attach \"{n}.elbow_r\"; pos [0, -0.15, 0]; }}\n\
         part \"{n}__thigh_l\" {{ mesh box 0.16 0.42 0.19; material {limb}; attach \"{n}.hip_l\"; pos [0, -0.19, 0]; }}\n\
         part \"{n}__shin_l\" {{ mesh box 0.14 0.38 0.17; material {limb}; attach \"{n}.knee_l\"; pos [0, -0.18, 0]; }}\n\
         part \"{n}__foot_l\" {{ mesh box 0.16 0.09 0.28; material {n}_main; attach \"{n}.ankle_l\"; pos [0, -0.04, 0.06]; }}\n\
         part \"{n}__thigh_r\" {{ mesh box 0.16 0.42 0.19; material {limb}; attach \"{n}.hip_r\"; pos [0, -0.19, 0]; }}\n\
         part \"{n}__shin_r\" {{ mesh box 0.14 0.38 0.17; material {limb}; attach \"{n}.knee_r\"; pos [0, -0.18, 0]; }}\n\
         part \"{n}__foot_r\" {{ mesh box 0.16 0.09 0.28; material {n}_main; attach \"{n}.ankle_r\"; pos [0, -0.04, 0.06]; }}\n",
        v3(main), f(h), f(leg * p.scale), f(arm * p.scale),
        f(shoulder * p.scale), f(hip * p.scale), v3(p.pos), f(p.rot_y_deg),
        v3([p.scale, p.scale, p.scale]), v3([p.scale, p.scale, p.scale])
    )
}

/// Expand every `use <preset> as <name> { ... }` line in a scene source into
/// its preset DSL fragment. Lines without `use` pass through untouched, so
/// this is a no-op for existing scenes.
pub fn expand_scene_assets(source: &str) -> Result<String, UmbraError> {
    if source.len() > umbra_dsl::MAX_SOURCE_BYTES {
        return Err(usage(
            "AST003",
            format!(
                "scene source exceeds {} byte limit",
                umbra_dsl::MAX_SOURCE_BYTES
            ),
        ));
    }
    if !source.contains("use ") {
        return Ok(source.to_string());
    }
    let mut out = String::with_capacity(source.len());
    let mut expansions = 0usize;
    for (lineno, line) in source.lines().enumerate() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("use ") {
            expansions += 1;
            if expansions > 10_000 {
                return Err(usage(
                    "AST003",
                    "asset expansion exceeds 10,000 instances".into(),
                ));
            }
            out.push_str(&expand_use(rest).map_err(|mut e| {
                if let UmbraError::Usage { diagnostics, .. } = &mut e {
                    for d in diagnostics.iter_mut() {
                        d.span.line = lineno + 1;
                    }
                }
                e
            })?);
        } else {
            out.push_str(line);
            out.push('\n');
        }
        if out.len() > umbra_dsl::MAX_SOURCE_BYTES {
            return Err(usage(
                "AST003",
                "expanded scene exceeds source size limit".into(),
            ));
        }
    }
    Ok(out)
}

fn usage(code: &'static str, msg: String) -> UmbraError {
    UmbraError::Usage {
        diagnostics: vec![Diagnostic::error(code, msg, Span::default())
            .with_hint("syntax: use <preset> as <name> { pos [x,y,z]; rot <yaw-deg>; scale <s>; color [r,g,b]; }")],
        scene: None,
    }
}

fn expand_use(rest: &str) -> Result<String, UmbraError> {
    // use <preset> as <name> { key value; ... }
    let (head, body) = match rest.split_once('{') {
        Some((h, b)) => (h, b.trim_end().trim_end_matches('}')),
        None => (rest, ""),
    };
    let words: Vec<&str> = head.split_whitespace().collect();
    if words.len() != 3 || words[1] != "as" {
        return Err(usage(
            "AST002",
            format!("malformed asset use: 'use {rest}'"),
        ));
    }
    let (preset, instance) = (words[0], words[2]);
    if !instance
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_')
        || instance.is_empty()
    {
        return Err(usage(
            "AST002",
            format!("asset instance name '{instance}' must be alphanumeric/underscore"),
        ));
    }
    let mut params = AssetParams::default();
    for entry in body.split(';') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let (key, value) = entry
            .split_once(char::is_whitespace)
            .ok_or_else(|| usage("AST002", format!("malformed asset param '{entry}'")))?;
        let value = value.trim();
        let parse_vec = |v: &str| -> Result<[f32; 3], UmbraError> {
            let inner = v.trim().trim_start_matches('[').trim_end_matches(']');
            let nums: Vec<f32> = inner
                .split(',')
                .map(|s| s.trim().parse::<f32>())
                .collect::<Result<_, _>>()
                .map_err(|_| usage("AST002", format!("bad vector '{v}'")))?;
            nums.try_into()
                .map_err(|_| usage("AST002", format!("vector '{v}' needs 3 numbers")))
        };
        match key {
            "pos" => params.pos = parse_vec(value)?,
            "color" => params.color = Some(parse_vec(value)?),
            "rot" => {
                params.rot_y_deg = value
                    .parse()
                    .map_err(|_| usage("AST002", format!("bad rot '{value}'")))?
            }
            "scale" => {
                params.scale = value
                    .parse()
                    .map_err(|_| usage("AST002", format!("bad scale '{value}'")))?;
                if params.scale <= 0.0 {
                    return Err(usage("AST003", "asset scale must be positive".into()));
                }
            }
            other => {
                return Err(usage(
                    "AST002",
                    format!("unknown asset param '{other}' (pos, rot, scale, color)"),
                ))
            }
        }
    }
    if !params.pos.iter().all(|v| v.is_finite())
        || !params.rot_y_deg.is_finite()
        || !params.scale.is_finite()
        || params
            .color
            .is_some_and(|c| !c.iter().all(|v| v.is_finite()))
    {
        return Err(usage(
            "AST003",
            "asset pos/rot/scale/color must be finite".into(),
        ));
    }
    asset_dsl(preset, instance, &params)
}
