//! Evaluating animation, physics, emitters, and tracking at a frame.

use crate::*;

pub fn evaluate_at_frame(graph: &mut SceneGraph, frame: f32) {
    if graph.base_materials.len() != graph.materials.len() {
        graph.base_materials = graph.materials.clone();
    } else {
        graph.materials = graph.base_materials.clone();
    }
    for skel in &mut graph.skeletons {
        skel.reset_to_rest();
    }
    for node in &mut graph.nodes {
        node.local_trs = node.base_trs;
        for m in &mut node.morphs {
            m.anim_weight = m.base_weight;
        }
        if let Some(base_cam) = node.base_camera {
            if let NodeKind::Camera(cam) = &mut node.kind {
                *cam = base_cam;
            }
        }
        if let Some(base_lt) = &node.base_light {
            if let NodeKind::Light(lt) = &mut node.kind {
                *lt = base_lt.clone();
            }
        }
    }
    let mut ik_solves: Vec<(usize, usize, Vec3)> = Vec::new();
    for anim in &graph.animations {
        if let Some((skel_name, bone_name)) = anim.target.split_once('.') {
            for (skel_idx, skel) in graph.skeletons.iter_mut().enumerate() {
                if skel.name != skel_name {
                    continue;
                }
                for bone in &mut skel.bones {
                    if bone.name != bone_name {
                        continue;
                    }
                    bone.local_pos =
                        sample_vec3_track(&anim.pos, frame, anim.interpolation, bone.local_pos);
                    if !anim.rot.is_empty() {
                        let (deg, q) = sample_rot_track(&anim.rot, frame, anim.interpolation);
                        bone.local_rot_deg = deg;
                        bone.local_rot_quat = Some(q);
                    }
                }
                if !anim.pos.is_empty() {
                    if let Some(ik_idx) = skel.ik_chains.iter().position(|ic| ic.name == bone_name)
                    {
                        let tgt =
                            sample_vec3_track(&anim.pos, frame, anim.interpolation, Vec3::ZERO);
                        ik_solves.push((skel_idx, ik_idx, tgt));
                    }
                }
            }
            continue;
        }
        for mat in &mut graph.materials {
            if mat.name != anim.target {
                continue;
            }
            mat.base = sample_vec3_track(&anim.base, frame, anim.interpolation, mat.base);
            if !anim.color.is_empty() {
                mat.base = sample_vec3_track(&anim.color, frame, anim.interpolation, mat.base);
            }
            mat.emission =
                sample_vec3_track(&anim.emission, frame, anim.interpolation, mat.emission);
            mat.emission_strength = sample_f32_track(
                &anim.emission_strength,
                frame,
                anim.interpolation,
                mat.emission_strength,
            )
            .max(0.0);
            mat.roughness =
                sample_f32_track(&anim.roughness, frame, anim.interpolation, mat.roughness)
                    .clamp(0.04, 1.0);
            mat.metallic =
                sample_f32_track(&anim.metallic, frame, anim.interpolation, mat.metallic)
                    .clamp(0.0, 1.0);
            mat.opacity = sample_f32_track(&anim.opacity, frame, anim.interpolation, mat.opacity)
                .clamp(0.0, 1.0);
        }
        for node in &mut graph.nodes {
            if node.name != anim.target {
                continue;
            }
            for (mname, keys) in &anim.morphs {
                if let Some(mt) = node.morphs.iter_mut().find(|m| &m.name == mname) {
                    mt.anim_weight =
                        sample_f32_track(keys, frame, anim.interpolation, mt.anim_weight);
                }
            }
            if let NodeKind::Camera(cam) = &mut node.kind {
                let new_pos = sample_vec3_track(&anim.pos, frame, anim.interpolation, cam.pos);
                let new_target =
                    sample_vec3_track(&anim.cam_target, frame, anim.interpolation, cam.target);
                let new_fov = sample_f32_track(&anim.fov, frame, anim.interpolation, cam.fov_y);
                if let Some(mut updated) = Camera::look_at(
                    new_pos,
                    new_target,
                    cam.hint_up,
                    new_fov,
                    cam.orthographic_size,
                ) {
                    updated.aperture = cam.aperture;
                    updated.auto_focus = cam.auto_focus;
                    if !cam.auto_focus {
                        updated.focus_distance = cam.focus_distance;
                    }
                    updated.exposure = cam.exposure;
                    *cam = updated;
                }
            } else {
                node.local_trs.translation = sample_vec3_track(
                    &anim.pos,
                    frame,
                    anim.interpolation,
                    node.local_trs.translation,
                );
                if !anim.rot.is_empty() {
                    let (deg, q) = sample_rot_track(&anim.rot, frame, anim.interpolation);
                    node.local_trs.rotation_deg = deg;
                    node.local_trs.rotation_quat = Some(q);
                }
                node.local_trs.scale =
                    sample_vec3_track(&anim.scale, frame, anim.interpolation, node.local_trs.scale);
                if let NodeKind::Light(lt) = &mut node.kind {
                    lt.power =
                        sample_f32_track(&anim.power, frame, anim.interpolation, lt.power).max(0.0);
                    lt.color = sample_vec3_track(&anim.color, frame, anim.interpolation, lt.color)
                        .max(Vec3::ZERO);
                    lt.radiance = compute_light_radiance(lt);
                }
            }
        }
    }
    for (skel_idx, ik_idx, tgt) in ik_solves {
        if let Some(skel) = graph.skeletons.get_mut(skel_idx) {
            solve_two_bone_ik(skel, ik_idx, tgt);
        }
    }
    if graph
        .nodes
        .iter()
        .any(|n| n.physics.mode == PhysicsMode::Dynamic)
    {
        let mut inputs = Vec::new();
        for (i, n) in graph.nodes.iter().enumerate() {
            if n.physics.mode != PhysicsMode::None && matches!(n.kind, NodeKind::Mesh(_, _)) {
                inputs.push(PhysInputBody {
                    node_idx: i,
                    // Bake from the authored base pose, not the keyframed
                    // pose at this frame: otherwise the initial conditions
                    // (and thus the whole trajectory) change per frame.
                    pos: n.base_trs.translation,
                    rot_deg: n.base_trs.rotation_deg,
                    scale: n.base_trs.scale,
                    props: n.physics,
                });
            }
        }
        let poses = graph.physics_cache.poses_at(
            &inputs,
            graph.environment.gravity,
            graph.render.fps,
            frame,
        );
        for (idx, pose) in poses {
            if let Some(n) = graph.nodes.get_mut(idx) {
                n.local_trs.translation = pose.translation;
                n.local_trs.rotation_quat = Some(pose.rotation);
            }
        }
    }
    if !graph.emitters.is_empty() {
        graph.particle_instances =
            evaluate_emitter_instances(&graph.emitters, graph.render.fps, frame);
    } else {
        graph.particle_instances.clear();
    }
    for node in &graph.nodes {
        if let (Some(base), NodeKind::Mesh(mesh_id, _)) = (&node.base_mesh, &node.kind) {
            if *mesh_id < graph.meshes.len() {
                graph.meshes[*mesh_id] = deform_skinned_morph_mesh(
                    base,
                    &node.morphs,
                    node.skin.as_ref(),
                    &graph.skeletons,
                );
            }
        }
    }
    ensure_static_blas_cache(graph);

    let has_mesh_group_tracks = graph
        .nodes
        .iter()
        .any(|n| n.track.is_some() && matches!(n.kind, NodeKind::Mesh(_, _) | NodeKind::Group));
    let saved_locals: Option<Vec<(Option<Camera>, Option<Light>)>> = if has_mesh_group_tracks {
        Some(
            graph
                .nodes
                .iter()
                .map(|n| match &n.kind {
                    NodeKind::Camera(c) => (Some(*c), None),
                    NodeKind::Light(l) => (None, Some(l.clone())),
                    _ => (None, None),
                })
                .collect(),
        )
    } else {
        None
    };

    recompute_world_transforms(graph, None);

    if has_mesh_group_tracks {
        let mut node_track_targets: Vec<(usize, Vec3)> = Vec::new();
        for (idx, node) in graph.nodes.iter().enumerate() {
            if !matches!(node.kind, NodeKind::Mesh(_, _) | NodeKind::Group) {
                continue;
            }
            let Some(target_name) = &node.track else {
                continue;
            };
            if let Some(target_pos) = find_node_world_center(graph, target_name) {
                node_track_targets.push((idx, target_pos));
            }
        }
        if !node_track_targets.is_empty() {
            for (idx, target_pos) in node_track_targets {
                let self_pos = graph.nodes[idx].transform.transform_point(Vec3::ZERO);
                let fwd = (target_pos - self_pos).normalize_or(Vec3::Z);
                let ref_up = if fwd.y.abs() > 0.99 { Vec3::X } else { Vec3::Y };
                let right = ref_up.cross(fwd).normalize_or(Vec3::X);
                let up = fwd.cross(right).normalize_or(Vec3::Y);
                let rot_mat = umbra_math::Mat3 {
                    m: [
                        right.x, right.y, right.z, up.x, up.y, up.z, fwd.x, fwd.y, fwd.z,
                    ],
                };
                let world_q = mat3_to_quat(rot_mat);
                let parent_q = match graph.nodes[idx].parent {
                    Some(p) if p < idx => mat3_to_quat(graph.nodes[p].transform.normal_matrix()),
                    _ => Quat {
                        x: 0.0,
                        y: 0.0,
                        z: 0.0,
                        w: 1.0,
                    },
                };
                let parent_inv = Quat {
                    x: -parent_q.x,
                    y: -parent_q.y,
                    z: -parent_q.z,
                    w: parent_q.w,
                };
                graph.nodes[idx].local_trs.rotation_quat =
                    Some(parent_inv.mul_quat(world_q).normalize());
            }
            recompute_world_transforms(graph, saved_locals.as_deref());
        }
    }

    // Orient any camera or light that uses `track "<node>"` toward the tracked target's world center.
    let mut track_targets: Vec<(usize, Vec3)> = Vec::new();
    for (idx, node) in graph.nodes.iter().enumerate() {
        let Some(target_name) = &node.track else {
            continue;
        };
        if let Some(target_pos) = find_node_world_center(graph, target_name) {
            track_targets.push((idx, target_pos));
        }
    }
    for (idx, target_pos) in track_targets {
        match &mut graph.nodes[idx].kind {
            NodeKind::Camera(cam) => {
                if let Some(mut aimed) = Camera::look_at(
                    cam.pos,
                    target_pos,
                    cam.hint_up,
                    cam.fov_y,
                    cam.orthographic_size,
                ) {
                    aimed.aperture = cam.aperture;
                    aimed.auto_focus = cam.auto_focus;
                    if !cam.auto_focus {
                        aimed.focus_distance = cam.focus_distance;
                    }
                    aimed.exposure = cam.exposure;
                    *cam = aimed;
                }
            }
            NodeKind::Light(lt) => {
                let aim = (target_pos - lt.position).normalize_or(-Vec3::Y);
                let onb = umbra_math::Onb::from_normal(-aim);
                match &mut lt.kind {
                    LightKind::Directional { direction, .. } => *direction = aim,
                    LightKind::Area { shape, normal } => {
                        *normal = aim;
                        match shape {
                            AreaShape::Rect { u, v, area } => {
                                let wu = u.length().max(1e-4);
                                let wv = v.length().max(1e-4);
                                *u = onb.tangent * wu;
                                *v = onb.bitangent * wv;
                                *area = wu * wv;
                            }
                            AreaShape::Disk { u, v, .. } => {
                                let ru = u.length().max(1e-4);
                                let rv = v.length().max(1e-4);
                                *u = onb.tangent * ru;
                                *v = onb.bitangent * rv;
                            }
                            AreaShape::Triangle { .. } | AreaShape::Mesh { .. } => {}
                        }
                    }
                    LightKind::Point { .. } => {}
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn recompute_world_transforms(
    graph: &mut SceneGraph,
    saved_locals: Option<&[(Option<Camera>, Option<Light>)]>,
) {
    let bone_globals: Vec<Vec<Mat4>> = graph
        .skeletons
        .iter()
        .map(|s| s.global_bone_matrices())
        .collect();
    for i in 0..graph.nodes.len() {
        let local = graph.nodes[i].local_trs.to_mat4();
        let parent_world = match graph.nodes[i].parent {
            Some(p) if p < i => graph.nodes[p].transform,
            _ => Mat4::IDENTITY,
        };
        let attach_world = graph.nodes[i].attach.as_ref().and_then(|att| {
            let (sname, bname) = att.split_once('.')?;
            let si = graph.skeletons.iter().position(|s| s.name == sname)?;
            let bi = graph.skeletons[si]
                .bones
                .iter()
                .position(|b| b.name == bname)?;
            bone_globals.get(si).and_then(|g| g.get(bi)).copied()
        });
        let world = match attach_world {
            // Rigid attachment (Phase B): pivot at the joint; local TRS is
            // the offset. Parent transform still applies.
            Some(bone_world) => parent_world * bone_world * local,
            None => parent_world * local,
        };
        graph.nodes[i].transform = world;
        let has_parent = graph.nodes[i].parent.is_some();
        if has_parent {
            if let NodeKind::Camera(cam) = &mut graph.nodes[i].kind {
                let local_cam = saved_locals
                    .and_then(|s| s.get(i))
                    .and_then(|(c, _)| *c)
                    .unwrap_or(*cam);
                cam.pos = world.transform_point(local_cam.pos);
                cam.forward = world.transform_vec(local_cam.forward).normalize();
                cam.right = world.transform_vec(local_cam.right).normalize();
                cam.up = world.transform_vec(local_cam.up).normalize();
            }
        }
        let has_base_light = graph.nodes[i].base_light.is_some();
        if let NodeKind::Light(lt) = &mut graph.nodes[i].kind {
            if has_base_light {
                let local_lt = saved_locals
                    .and_then(|s| s.get(i))
                    .and_then(|(_, l)| l.as_ref())
                    .unwrap_or(lt);
                *lt = transform_light(local_lt, world);
            }
        }
    }
}

pub(crate) fn ensure_static_blas_cache(graph: &mut SceneGraph) {
    let n = graph.meshes.len();
    if graph.cached_blases.len() != n {
        graph.cached_blases.resize(n, None);
    }
    let mut deformed = vec![false; n];
    for node in &graph.nodes {
        if node.base_mesh.is_some() {
            if let NodeKind::Mesh(mid, _) = node.kind {
                if mid < n {
                    deformed[mid] = true;
                }
            }
        }
    }
    for (mid, mesh) in graph.meshes.iter().enumerate() {
        if deformed[mid] {
            graph.cached_blases[mid] = None;
        } else if graph.cached_blases[mid].is_none() {
            graph.cached_blases[mid] = Some(Blas::from_mesh(mesh));
        }
    }
}

pub(crate) fn find_node_world_center(graph: &SceneGraph, name: &str) -> Option<Vec3> {
    let node = graph.nodes.iter().find(|n| n.name == name)?;
    if let NodeKind::Mesh(mid, _) = node.kind {
        if let Some(m) = graph.meshes.get(mid) {
            let b = m.bounds();
            if b.min.x <= b.max.x {
                return Some(node.transform.transform_point(b.center()));
            }
        }
    }
    Some(node.transform.transform_point(Vec3::ZERO))
}

pub(crate) fn sample_vec3_track(
    keys: &[(f32, Vec3)],
    frame: f32,
    interp: Interpolation,
    default: Vec3,
) -> Vec3 {
    if keys.is_empty() {
        return default;
    }
    if frame <= keys[0].0 || keys.len() == 1 {
        return keys[0].1;
    }
    let last = keys.len() - 1;
    if frame >= keys[last].0 {
        return keys[last].1;
    }
    for w in keys.windows(2) {
        let (f0, v0) = w[0];
        let (f1, v1) = w[1];
        if frame >= f0 && frame <= f1 {
            if interp == Interpolation::Step || (f1 - f0).abs() < 1e-6 {
                return v0;
            }
            let raw_t = ((frame - f0) / (f1 - f0)).clamp(0.0, 1.0);
            let t = interp.apply(raw_t);
            return v0 + (v1 - v0) * t;
        }
    }
    keys[last].1
}

pub(crate) fn sample_f32_track(
    keys: &[(f32, f32)],
    frame: f32,
    interp: Interpolation,
    default: f32,
) -> f32 {
    if keys.is_empty() {
        return default;
    }
    if frame <= keys[0].0 || keys.len() == 1 {
        return keys[0].1;
    }
    let last = keys.len() - 1;
    if frame >= keys[last].0 {
        return keys[last].1;
    }
    for w in keys.windows(2) {
        let (f0, v0) = w[0];
        let (f1, v1) = w[1];
        if frame >= f0 && frame <= f1 {
            if interp == Interpolation::Step || (f1 - f0).abs() < 1e-6 {
                return v0;
            }
            let raw_t = ((frame - f0) / (f1 - f0)).clamp(0.0, 1.0);
            let t = interp.apply(raw_t);
            return v0 + (v1 - v0) * t;
        }
    }
    keys[last].1
}

pub(crate) fn sample_rot_track(
    keys: &[(f32, Vec3)],
    frame: f32,
    interp: Interpolation,
) -> (Vec3, Quat) {
    if frame <= keys[0].0 || keys.len() == 1 {
        return (keys[0].1, Quat::from_euler_xyz_deg(keys[0].1));
    }
    let last = keys.len() - 1;
    if frame >= keys[last].0 {
        return (keys[last].1, Quat::from_euler_xyz_deg(keys[last].1));
    }
    for w in keys.windows(2) {
        let (f0, v0) = w[0];
        let (f1, v1) = w[1];
        if frame >= f0 && frame <= f1 {
            if interp == Interpolation::Step || (f1 - f0).abs() < 1e-6 {
                return (v0, Quat::from_euler_xyz_deg(v0));
            }
            let raw_t = ((frame - f0) / (f1 - f0)).clamp(0.0, 1.0);
            let t = interp.apply(raw_t);
            let q = Quat::from_euler_xyz_deg(v0).slerp(Quat::from_euler_xyz_deg(v1), t);
            return (v0 + (v1 - v0) * t, q);
        }
    }
    (keys[last].1, Quat::from_euler_xyz_deg(keys[last].1))
}

pub(crate) fn scale_of(m: &Mat4) -> Option<Vec3> {
    let sx = Vec3::new(m.m[0], m.m[1], m.m[2]).length();
    let sy = Vec3::new(m.m[4], m.m[5], m.m[6]).length();
    let sz = Vec3::new(m.m[8], m.m[9], m.m[10]).length();
    if sx.is_finite() && sy.is_finite() && sz.is_finite() {
        Some(Vec3::new(sx, sy, sz))
    } else {
        None
    }
}

pub(crate) fn key_vec3(
    stmt: &Statement,
    key: &str,
    default: Vec3,
    errors: &mut Vec<Diagnostic>,
) -> Vec3 {
    match stmt.entries.iter().find(|e| e.key == key) {
        Some(e) => match e.value.as_vec3() {
            Some(v) => Vec3::new(v[0], v[1], v[2]),
            None => {
                bad_value(e, "vec3 [x, y, z]", errors);
                default
            }
        },
        None => default,
    }
}

pub(crate) fn key_number(
    stmt: &Statement,
    key: &str,
    default: f32,
    errors: &mut Vec<Diagnostic>,
) -> f32 {
    match stmt.entries.iter().find(|e| e.key == key) {
        Some(e) => match e.value.as_number() {
            Some(v) => v,
            None => {
                bad_value(e, "number", errors);
                default
            }
        },
        None => default,
    }
}

pub(crate) fn bad_value(e: &Entry, expected: &str, errors: &mut Vec<Diagnostic>) {
    errors.push(
        Diagnostic::error("DSL004", format!("invalid value for '{}'", e.key), e.span)
            .with_hint(format!("expected {expected}")),
    );
}
