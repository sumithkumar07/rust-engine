//! Reading transforms, skeletons, rigs/morphs, and animation tracks
//! from DSL statements.

use crate::*;

pub(crate) fn read_trs(stmt: &Statement, errors: &mut Vec<Diagnostic>) -> Trs {
    Trs {
        translation: key_vec3(stmt, "pos", Vec3::ZERO, errors),
        rotation_deg: key_vec3(stmt, "rot", Vec3::ZERO, errors),
        rotation_quat: None,
        scale: key_vec3(stmt, "scale", Vec3::ONE, errors),
    }
}

pub(crate) fn read_skeleton(stmt: &Statement, errors: &mut Vec<Diagnostic>) -> Skeleton {
    let mut skel = Skeleton {
        name: stmt.name.clone().unwrap_or_default(),
        bones: Vec::new(),
        ik_chains: Vec::new(),
    };
    for e in &stmt.entries {
        if e.key != "bone" {
            continue;
        }
        let Some(items) = e.value.as_list() else {
            bad_value(e, "<name> <parent|none> [px,py,pz] [rx,ry,rz]", errors);
            continue;
        };
        if items.len() < 2 {
            bad_value(e, "<name> <parent|none> [px,py,pz] [rx,ry,rz]", errors);
            continue;
        }
        let bname = items[0].as_str().unwrap_or("bone").to_string();
        let pname = items[1].as_str().unwrap_or("none");
        let parent = if pname == "none" {
            None
        } else {
            skel.bones.iter().position(|b| b.name == pname)
        };
        let pos = items
            .get(2)
            .and_then(|v| v.as_vec3())
            .map(|v| Vec3::new(v[0], v[1], v[2]))
            .unwrap_or(Vec3::ZERO);
        let rot = items
            .get(3)
            .and_then(|v| v.as_vec3())
            .map(|v| Vec3::new(v[0], v[1], v[2]))
            .unwrap_or(Vec3::ZERO);
        skel.bones.push(Bone {
            name: bname,
            parent,
            rest_pos: pos,
            rest_rot_deg: rot,
            inv_bind: Mat4::IDENTITY,
            local_pos: pos,
            local_rot_deg: rot,
            local_rot_quat: None,
            global_pos: Vec3::ZERO,
        });
    }
    for e in &stmt.entries {
        if e.key != "ik" {
            continue;
        }
        let Some(items) = e.value.as_list() else {
            bad_value(
                e,
                "<chain_name> <upper_bone> <lower_bone> <end_bone> ([pole])",
                errors,
            );
            continue;
        };
        if items.len() < 4 {
            bad_value(
                e,
                "<chain_name> <upper_bone> <lower_bone> <end_bone> ([pole])",
                errors,
            );
            continue;
        }
        let cname = items[0].as_str().unwrap_or("ik").to_string();
        let uname = items[1].as_str().unwrap_or("");
        let lname = items[2].as_str().unwrap_or("");
        let ename = items[3].as_str().unwrap_or("");
        let upper_bone = skel.bones.iter().position(|b| b.name == uname);
        let lower_bone = skel.bones.iter().position(|b| b.name == lname);
        let end_bone = skel.bones.iter().position(|b| b.name == ename);
        match (upper_bone, lower_bone, end_bone) {
            (Some(u), Some(l), Some(end)) => {
                let pole = items
                    .get(4)
                    .and_then(|v| v.as_vec3())
                    .map(|p| Vec3::new(p[0], p[1], p[2]))
                    .unwrap_or(Vec3::new(0.0, 0.0, 1.0));
                skel.ik_chains.push(IkChain {
                    name: cname,
                    upper_bone: u,
                    lower_bone: l,
                    end_bone: end,
                    pole,
                });
            }
            _ => {
                errors.push(
                    Diagnostic::error(
                        "SCN001",
                        format!("ik chain '{cname}' references unknown bone(s) ({uname}, {lname}, {ename})"),
                        e.span,
                    )
                    .with_hint("define bones before referencing them in ik"),
                );
            }
        }
    }
    skel.recompute_bind_poses();
    skel
}

pub(crate) fn build_part_rig_and_morphs(
    stmt: &Statement,
    mesh: &Mesh,
    skeletons: &[Skeleton],
    errors: &mut Vec<Diagnostic>,
) -> (Option<SkinWeights>, Vec<MorphTarget>) {
    let mut skel_ref = None;
    let mut want_auto_skin = false;
    let mut morphs = Vec::new();
    let bounds = mesh.bounds();
    let min_y = bounds.min.y;
    let span_y = (bounds.max.y - min_y).max(1e-4);

    for e in &stmt.entries {
        match e.key.as_str() {
            "skeleton" => {
                if let Some(sname) = e.value.as_str() {
                    if let Some(idx) = skeletons.iter().position(|s| s.name == sname) {
                        skel_ref = Some(idx);
                    } else {
                        errors.push(Diagnostic::error(
                            "SCN001",
                            format!("undefined skeleton '{sname}'"),
                            e.span,
                        ));
                    }
                }
            }
            "skin" => {
                want_auto_skin = true;
            }
            "morph" => {
                if let Some(items) = e.value.as_list() {
                    if items.len() >= 2 {
                        let mname = items[0].as_str().unwrap_or("morph").to_string();
                        let (base_w, idx) = if items.len() >= 3 && items[1].as_number().is_some() {
                            (items[1].as_number().unwrap_or(0.0), 2usize)
                        } else {
                            (0.0, 1usize)
                        };
                        let cx = (bounds.min.x + bounds.max.x) * 0.5;
                        let cz = (bounds.min.z + bounds.max.z) * 0.5;
                        // Syntax A: `morph <name> ([w]) squash <factor>;`
                        if items.get(idx).and_then(|v| v.as_str()) == Some("squash") {
                            let factor = items
                                .get(idx + 1)
                                .and_then(|v| v.as_number())
                                .unwrap_or(-0.3);
                            let sy = (1.0 + factor).max(0.15);
                            let sxz = 1.0 / sy.sqrt();
                            let deltas = mesh
                                .positions
                                .iter()
                                .map(|p| {
                                    Vec3::new(
                                        (p.x - cx) * (sxz - 1.0),
                                        (p.y - min_y) * (sy - 1.0),
                                        (p.z - cz) * (sxz - 1.0),
                                    )
                                })
                                .collect();
                            morphs.push(MorphTarget {
                                name: mname,
                                deltas,
                                base_weight: base_w,
                                anim_weight: base_w,
                            });
                            continue;
                        }
                        if let Some(d) = items.get(idx).and_then(|v| v.as_vec3()) {
                            let delta = Vec3::new(d[0], d[1], d[2]);
                            // Syntax B: `morph <name> ([w]) [dx,dy,dz] squash;`
                            if items.get(idx + 1).and_then(|v| v.as_str()) == Some("squash") {
                                let sy = ((span_y + delta.y) / span_y).max(0.15);
                                let sxz = 1.0 / sy.sqrt();
                                let deltas = mesh
                                    .positions
                                    .iter()
                                    .map(|p| {
                                        let uy = ((p.y - min_y) / span_y).clamp(0.0, 1.0);
                                        Vec3::new(
                                            (p.x - cx) * (sxz - 1.0) + delta.x * uy,
                                            (p.y - min_y) * (sy - 1.0),
                                            (p.z - cz) * (sxz - 1.0) + delta.z * uy,
                                        )
                                    })
                                    .collect();
                                morphs.push(MorphTarget {
                                    name: mname,
                                    deltas,
                                    base_weight: base_w,
                                    anim_weight: base_w,
                                });
                                continue;
                            }
                            // Syntax C: `morph <name> ([w]) [dx,dy,dz] [cx,cy,cz] <radius>;`
                            if let (Some(c), Some(r)) = (
                                items.get(idx + 1).and_then(|v| v.as_vec3()),
                                items.get(idx + 2).and_then(|v| v.as_number()),
                            ) {
                                let center = Vec3::new(c[0], c[1], c[2]);
                                let inv_r = 1.0 / r.max(1e-4);
                                let deltas = mesh
                                    .positions
                                    .iter()
                                    .map(|p| {
                                        let t =
                                            (1.0 - (*p - center).length() * inv_r).clamp(0.0, 1.0);
                                        let w = t * t * (3.0 - 2.0 * t);
                                        delta * w
                                    })
                                    .collect();
                                morphs.push(MorphTarget {
                                    name: mname,
                                    deltas,
                                    base_weight: base_w,
                                    anim_weight: base_w,
                                });
                                continue;
                            }
                            // Syntax D: `morph <name> ([w]) [dx,dy,dz];` (Y-gradient)
                            let deltas = mesh
                                .positions
                                .iter()
                                .map(|p| delta * ((p.y - min_y) / span_y).clamp(0.0, 1.0))
                                .collect();
                            morphs.push(MorphTarget {
                                name: mname,
                                deltas,
                                base_weight: base_w,
                                anim_weight: base_w,
                            });
                            continue;
                        }
                    }
                }
                bad_value(e, "<name> [dx, dy, dz] ([cx,cy,cz] r | squash)", errors);
            }
            _ => {}
        }
    }

    let skin = if let Some(sidx) = skel_ref {
        let _ = want_auto_skin;
        Some(compute_auto_skin_weights(mesh, &skeletons[sidx], sidx))
    } else {
        None
    };
    (skin, morphs)
}

pub(crate) fn read_animation(
    stmt: &Statement,
    errors: &mut Vec<Diagnostic>,
) -> Option<NodeAnimation> {
    let target = stmt.name.clone().unwrap_or_default();
    let mut anim = NodeAnimation {
        target,
        interpolation: Interpolation::Linear,
        pos: Vec::new(),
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
        morphs: HashMap::new(),
        span: stmt.span,
    };
    for e in &stmt.entries {
        match e.key.as_str() {
            "interpolation" => match e.value.as_str() {
                Some("linear") => anim.interpolation = Interpolation::Linear,
                Some("step") => anim.interpolation = Interpolation::Step,
                Some("ease_in") => anim.interpolation = Interpolation::EaseIn,
                Some("ease_out") => anim.interpolation = Interpolation::EaseOut,
                Some("smooth" | "ease_in_out" | "cubic") => {
                    anim.interpolation = Interpolation::Smooth;
                }
                Some("bounce") => anim.interpolation = Interpolation::Bounce,
                _ => bad_value(
                    e,
                    "linear, step, ease_in, ease_out, smooth, or bounce",
                    errors,
                ),
            },
            "pos" | "rot" | "scale" | "target" | "color" | "base" | "emission" => {
                let Some(items) = e.value.as_list() else {
                    bad_value(e, "<frame> [x, y, z]", errors);
                    continue;
                };
                if items.len() != 2 {
                    bad_value(e, "<frame> [x, y, z]", errors);
                    continue;
                }
                let (Some(frame), Some(v)) = (items[0].as_number(), items[1].as_vec3()) else {
                    bad_value(e, "<frame> [x, y, z]", errors);
                    continue;
                };
                let vec = Vec3::new(v[0], v[1], v[2]);
                match e.key.as_str() {
                    "pos" => anim.pos.push((frame, vec)),
                    "rot" => anim.rot.push((frame, vec)),
                    "scale" => anim.scale.push((frame, vec)),
                    "target" => anim.cam_target.push((frame, vec)),
                    "color" => anim.color.push((frame, vec)),
                    "base" => anim.base.push((frame, vec)),
                    _ => anim.emission.push((frame, vec)),
                }
            }
            "fov" | "power" | "emission_strength" | "roughness" | "metallic" | "opacity" => {
                let Some(items) = e.value.as_list() else {
                    bad_value(e, "<frame> <number>", errors);
                    continue;
                };
                if items.len() != 2 {
                    bad_value(e, "<frame> <number>", errors);
                    continue;
                }
                let (Some(frame), Some(val)) = (items[0].as_number(), items[1].as_number()) else {
                    bad_value(e, "<frame> <number>", errors);
                    continue;
                };
                match e.key.as_str() {
                    "fov" => anim.fov.push((frame, val.clamp(1.0, 170.0))),
                    "power" => anim.power.push((frame, val.max(0.0))),
                    "emission_strength" => anim.emission_strength.push((frame, val.max(0.0))),
                    "roughness" => anim.roughness.push((frame, val.clamp(0.04, 1.0))),
                    "metallic" => anim.metallic.push((frame, val.clamp(0.0, 1.0))),
                    _ => anim.opacity.push((frame, val.clamp(0.0, 1.0))),
                }
            }
            "morph" => {
                let Some(items) = e.value.as_list() else {
                    bad_value(e, "<morph_name> <frame> <weight>", errors);
                    continue;
                };
                if items.len() != 3 {
                    bad_value(e, "<morph_name> <frame> <weight>", errors);
                    continue;
                }
                if let (Some(mname), Some(frame), Some(weight)) = (
                    items[0].as_str(),
                    items[1].as_number(),
                    items[2].as_number(),
                ) {
                    anim.morphs
                        .entry(mname.to_string())
                        .or_default()
                        .push((frame, weight));
                } else {
                    bad_value(e, "<morph_name> <frame> <weight>", errors);
                }
            }
            _ => {}
        }
    }
    for track in [
        &mut anim.pos,
        &mut anim.rot,
        &mut anim.scale,
        &mut anim.cam_target,
        &mut anim.color,
        &mut anim.base,
        &mut anim.emission,
    ] {
        track.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    for track in [
        &mut anim.fov,
        &mut anim.power,
        &mut anim.emission_strength,
        &mut anim.roughness,
        &mut anim.metallic,
        &mut anim.opacity,
    ] {
        track.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    for keys in anim.morphs.values_mut() {
        keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    Some(anim)
}
