//! Validation and compilation to the render-ready `CompiledScene`.

use crate::*;

pub fn validate(graph: &SceneGraph) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    if graph.active_camera.is_none()
        || !graph
            .nodes
            .iter()
            .any(|n| matches!(n.kind, NodeKind::Camera(_)))
    {
        out.push(
            Diagnostic::error("SCN002", "scene has no camera", Span::default())
                .with_hint("add: camera main { pos [0, 1, 4]; target [0, 1, 0]; fov 40; }"),
        );
    }
    if graph.render.width == 0
        || graph.render.height == 0
        || graph.render.width > 8192
        || graph.render.height > 8192
    {
        out.push(Diagnostic::error(
            "SCN005",
            "render dimensions must be in 1..=8192",
            Span::default(),
        ));
    }
    if !graph.render.bpm.is_finite() || !(1.0..=300.0).contains(&graph.render.bpm) {
        out.push(Diagnostic::error(
            "SCN005",
            "render bpm must be in 1..=300",
            Span::default(),
        ));
    }
    if u64::from(graph.render.width) * u64::from(graph.render.height) > 33_177_600 {
        out.push(Diagnostic::error(
            "SCN005",
            "render resolution exceeds 33,177,600 pixel safety limit",
            Span::default(),
        ));
    }
    if graph.render.max_bounces > 64 {
        out.push(Diagnostic::error(
            "SCN005",
            "render max_bounces must be in 0..=64",
            Span::default(),
        ));
    }
    if graph.render.samples == 0 || graph.render.samples > 4096 {
        out.push(Diagnostic::error(
            "SCN005",
            "render samples must be in 1..=4096",
            Span::default(),
        ));
    }
    let has_lights = graph.environment.hdri.is_some()
        || graph.environment.sky
        || graph.nodes.iter().any(|n| match n.kind {
            NodeKind::Light(_) => true,
            NodeKind::Mesh(_, mat_id) => graph
                .materials
                .get(mat_id as usize)
                .is_some_and(|m| m.radiance().max_elem() > 1e-4),
            _ => false,
        });
    if !has_lights && graph.environment.color.max_elem() * graph.environment.strength < 1e-4 {
        out.push(
            Diagnostic::error(
                "SCN003",
                "scene has no lights and a black environment",
                Span::default(),
            )
            .with_hint("add a light block or set environment color"),
        );
    }
    let total_tris: usize = graph
        .nodes
        .iter()
        .filter_map(|n| match n.kind {
            NodeKind::Mesh(mesh_id, _) => graph.meshes.get(mesh_id).map(|m| m.triangle_count()),
            _ => None,
        })
        .sum();
    if total_tris > 10_000_000 {
        out.push(Diagnostic::error(
            "GEO007",
            format!("scene triangle count {total_tris} exceeds limit of 10000000"),
            Span::default(),
        ));
    }
    if !graph
        .nodes
        .iter()
        .any(|n| matches!(n.kind, NodeKind::Mesh(_, _)))
        && graph.emitters.is_empty()
    {
        out.push(Diagnostic {
            code: "SCN006",
            severity: Severity::Warning,
            message: "scene has no geometry".into(),
            span: Span::default(),
            hint: None,
        });
    }
    out
}

pub fn compile(graph: &SceneGraph) -> Result<CompiledScene, Vec<Diagnostic>> {
    // Hard gate (also under --force): malformed imported meshes must be
    // typed diagnostics, never index panics deep in compile/render.
    for (i, m) in graph.meshes.iter().enumerate() {
        if m.positions.len() != m.normals.len()
            || m.positions.len() != m.uvs.len()
            || m.indices.len() % 3 != 0
            || m.indices
                .iter()
                .any(|&idx| idx as usize >= m.positions.len())
            || !m.positions.iter().all(|p| p.is_finite())
        {
            return Err(vec![Diagnostic::error(
                "GEO001",
                format!(
                    "mesh {i} is malformed (attribute lengths, indices, or non-finite positions)"
                ),
                Span::default(),
            )]);
        }
    }
    let mut mesh_uses = vec![0usize; graph.meshes.len()];
    let mut total_logical_tris = 0usize;
    for node in &graph.nodes {
        if let NodeKind::Mesh(mesh_id, _) = node.kind {
            if let Some(m) = graph.meshes.get(mesh_id) {
                mesh_uses[mesh_id] += 1;
                total_logical_tris += m.triangle_count();
            }
        }
    }
    let has_instancing = mesh_uses.iter().any(|&c| c > 1);
    let use_tlas =
        has_instancing || total_logical_tris > 100_000 || !graph.particle_instances.is_empty();
    let blases: Vec<Blas> = graph
        .meshes
        .iter()
        .enumerate()
        .map(|(i, m)| {
            graph
                .cached_blases
                .get(i)
                .and_then(|c| c.clone())
                .unwrap_or_else(|| Blas::from_mesh(m))
        })
        .collect();

    let mut triangles = Vec::new();
    let mut tri_light_ids = Vec::new();
    let mut tlas_instances = Vec::new();
    let mut lights = Vec::new();
    let mut bounds = Aabb::empty();
    let mut instances = Vec::new();
    let mut node_map: Vec<Option<usize>> = vec![None; graph.nodes.len()];

    // Emit explicit scene lights first so importance sampling can stratify them cleanly
    // ahead of high-count emissive mesh triangles.
    for node in &graph.nodes {
        if let NodeKind::Light(light) = &node.kind {
            lights.push(light.clone());
        }
    }

    for (node_idx, node) in graph.nodes.iter().enumerate() {
        match &node.kind {
            NodeKind::Group => {
                let parent = node.parent.and_then(|p| node_map[p]);
                let out_idx = instances.len();
                node_map[node_idx] = Some(out_idx);
                instances.push(CompiledNode {
                    name: node.name.clone(),
                    parent,
                    local_trs: node.local_trs,
                    mesh_id: None,
                    material_id: None,
                });
            }
            NodeKind::Mesh(mesh_id, mat_id) => {
                let parent = node.parent.and_then(|p| node_map[p]);
                let out_idx = instances.len();
                node_map[node_idx] = Some(out_idx);
                instances.push(CompiledNode {
                    name: node.name.clone(),
                    parent,
                    local_trs: node.local_trs,
                    mesh_id: Some(*mesh_id),
                    material_id: Some(*mat_id),
                });
                let Some(mesh) = graph.meshes.get(*mesh_id) else {
                    continue;
                };
                let blas = &blases[*mesh_id];
                let mat = &graph.materials[*mat_id as usize];
                let radiance = mat.radiance();
                let emissive = radiance.max_elem() > 1e-4;
                let mut tlas_inst = TlasInstance::new(
                    *mesh_id as u32,
                    *mat_id,
                    node.transform,
                    blas.bounds,
                    emissive,
                );

                if use_tlas {
                    if !tlas_inst.singular {
                        bounds = bounds.union(tlas_inst.world_bounds);
                        if emissive {
                            // Phase D: one grouped mesh light per emissive
                            // mesh instance, not one light per triangle.
                            let mut emitter_tris = Vec::with_capacity(blas.tris.len());
                            let mut tri_slots: Vec<Option<usize>> =
                                Vec::with_capacity(blas.tris.len());
                            for local_tri in &blas.tris {
                                let p0 = node.transform.transform_point(local_tri.v0);
                                let e1 = node.transform.transform_vec(local_tri.e1);
                                let e2 = node.transform.transform_vec(local_tri.e2);
                                let area = 0.5 * e1.cross(e2).length();
                                if area < 1e-12 {
                                    tri_slots.push(None);
                                    continue;
                                }
                                tri_slots.push(Some(emitter_tris.len()));
                                emitter_tris.push(EmitterTriangle {
                                    v0: p0,
                                    e1,
                                    e2,
                                    area,
                                });
                            }
                            if let Some(shape) = AreaShape::mesh_from_triangles(emitter_tris) {
                                let idx = lights.len() as i32;
                                let centroid = match &shape {
                                    AreaShape::Mesh {
                                        triangles, area, ..
                                    } => {
                                        let mut c = Vec3::ZERO;
                                        for tri in triangles.iter() {
                                            c += tri.centroid() * tri.area;
                                        }
                                        c * (1.0 / area.max(1e-12))
                                    }
                                    _ => Vec3::ZERO,
                                };
                                lights.push(Light {
                                    name: format!("{}:emitter", node.name),
                                    position: centroid,
                                    kind: LightKind::Area {
                                        shape,
                                        normal: Vec3::Y,
                                    },
                                    color: Vec3::ONE,
                                    power: 1.0,
                                    radiance,
                                });
                                for slot in tri_slots {
                                    tlas_inst.emissive_tri_light_ids.push(if slot.is_some() {
                                        idx
                                    } else {
                                        -1
                                    });
                                }
                            } else {
                                for _ in tri_slots {
                                    tlas_inst.emissive_tri_light_ids.push(-1);
                                }
                            }
                        }
                    }
                } else {
                    // Phase D grouped mesh light for the flat path too.
                    let flat_group_light_id: i32 = if emissive {
                        let emitter_tris: Vec<EmitterTriangle> = mesh
                            .indices
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .filter_map(|tri| {
                                let p0 = node
                                    .transform
                                    .transform_point(mesh.positions[tri[0] as usize]);
                                let p1 = node
                                    .transform
                                    .transform_point(mesh.positions[tri[1] as usize]);
                                let p2 = node
                                    .transform
                                    .transform_point(mesh.positions[tri[2] as usize]);
                                let e1 = p1 - p0;
                                let e2 = p2 - p0;
                                let area = 0.5 * e1.cross(e2).length();
                                (area >= 1e-12).then_some(EmitterTriangle {
                                    v0: p0,
                                    e1,
                                    e2,
                                    area,
                                })
                            })
                            .collect();
                        match AreaShape::mesh_from_triangles(emitter_tris) {
                            Some(shape) => {
                                let centroid = match &shape {
                                    AreaShape::Mesh {
                                        triangles, area, ..
                                    } => {
                                        let mut c = Vec3::ZERO;
                                        for tri in triangles.iter() {
                                            c += tri.centroid() * tri.area;
                                        }
                                        c * (1.0 / area.max(1e-12))
                                    }
                                    _ => Vec3::ZERO,
                                };
                                let idx = lights.len() as i32;
                                lights.push(Light {
                                    name: format!("{}:emitter", node.name),
                                    position: centroid,
                                    kind: LightKind::Area {
                                        shape,
                                        normal: Vec3::Y,
                                    },
                                    color: Vec3::ONE,
                                    power: 1.0,
                                    radiance,
                                });
                                idx
                            }
                            None => -1,
                        }
                    } else {
                        -1
                    };
                    let normal_m = node.transform.normal_matrix();
                    for tri in mesh.indices.as_chunks::<3>().0 {
                        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                        let p0 = node.transform.transform_point(mesh.positions[ia]);
                        let p1 = node.transform.transform_point(mesh.positions[ib]);
                        let p2 = node.transform.transform_point(mesh.positions[ic]);
                        let n0 = normal_m
                            .transform_vec(mesh.normals[ia])
                            .normalize_or(Vec3::Y);
                        let n1 = normal_m
                            .transform_vec(mesh.normals[ib])
                            .normalize_or(Vec3::Y);
                        let n2 = normal_m
                            .transform_vec(mesh.normals[ic])
                            .normalize_or(Vec3::Y);
                        let uv0 = mesh.uvs.get(ia).copied().unwrap_or(Vec2::new(0.0, 0.0));
                        let uv1 = mesh.uvs.get(ib).copied().unwrap_or(Vec2::new(0.0, 0.0));
                        let uv2 = mesh.uvs.get(ic).copied().unwrap_or(Vec2::new(0.0, 0.0));
                        let e1 = p1 - p0;
                        let e2 = p2 - p0;
                        let area = 0.5 * e1.cross(e2).length();
                        if area < 1e-12 {
                            continue;
                        }
                        bounds = bounds.expand_point(p0).expand_point(p1).expand_point(p2);
                        let light_id = if emissive {
                            tlas_inst.emissive_tri_light_ids.push(flat_group_light_id);
                            flat_group_light_id
                        } else {
                            -1
                        };
                        tri_light_ids.push(light_id);
                        triangles.push(Triangle {
                            v0: p0,
                            e1,
                            e2,
                            n0,
                            n1,
                            n2,
                            uv0,
                            uv1,
                            uv2,
                            material_id: *mat_id,
                            area,
                            emissive,
                        });
                    }
                }
                tlas_instances.push(tlas_inst);
            }
            NodeKind::Light(_) | NodeKind::Camera(_) => {}
        }
    }
    for pt in &graph.particle_instances {
        if let Some(blas) = blases.get(pt.mesh_id) {
            total_logical_tris += blas.triangle_count();
            let inst = TlasInstance::new(
                pt.mesh_id as u32,
                pt.material_id,
                pt.transform,
                blas.bounds,
                false,
            );
            if !inst.singular {
                bounds = bounds.union(inst.world_bounds);
            }
            tlas_instances.push(inst);
        }
    }

    let camera = graph
        .active_camera
        .and_then(|i| graph.nodes.get(i))
        .and_then(|n| match &n.kind {
            NodeKind::Camera(c) => Some(*c),
            _ => None,
        })
        .or_else(|| {
            graph.nodes.iter().find_map(|n| match &n.kind {
                NodeKind::Camera(c) => Some(*c),
                _ => None,
            })
        });

    let Some(camera) = camera else {
        return Err(vec![Diagnostic::error(
            "SCN002",
            "scene has no camera",
            Span::default(),
        )]);
    };

    let bvh = if use_tlas {
        Bvh::build(&[])
    } else {
        Bvh::build(&triangles)
    };
    let tlas = Tlas::build(tlas_instances);
    let logical_tris = if use_tlas {
        total_logical_tris
    } else {
        triangles.len()
    };
    let bvh_nodes = if use_tlas {
        tlas.node_count() + blases.iter().map(|b| b.node_count()).sum::<usize>()
    } else {
        bvh.node_count()
    };
    let stats = SceneStats {
        nodes: graph.nodes.len(),
        triangles: logical_tris,
        materials: graph.materials.len(),
        lights: lights.len(),
        bvh_nodes,
        blas_count: blases.iter().filter(|b| b.triangle_count() > 0).count(),
        tlas_instances: tlas.instances.len(),
        tlas_nodes: tlas.node_count(),
        bounds: Some((bounds.min.to_array(), bounds.max.to_array())),
    };

    let mut eff_render = graph.render.clone();
    eff_render.exposure = (eff_render.exposure + camera.exposure).clamp(-20.0, 20.0);

    let frames_per_beat =
        (eff_render.fps.clamp(1, 120) as f32) * 60.0 / eff_render.bpm.clamp(1.0, 300.0);
    let audio_tracks: Vec<AudioTrack> = graph
        .audio_tracks
        .iter()
        .cloned()
        .map(|mut t| {
            if !t.frame_explicit {
                if let Some(b) = t.start_beat {
                    t.start_frame = b * frames_per_beat;
                }
            }
            t
        })
        .collect();
    let overlays: Vec<OverlaySpec> = graph
        .overlays
        .iter()
        .cloned()
        .map(|mut o| {
            if !o.start_explicit {
                if let Some(b) = o.start_beat {
                    o.start_frame = b * frames_per_beat;
                }
            }
            if !o.end_explicit {
                if let Some(b) = o.end_beat {
                    o.end_frame = b * frames_per_beat;
                }
            }
            o
        })
        .collect();

    Ok(CompiledScene {
        triangles,
        tri_light_ids,
        bvh,
        blases,
        tlas,
        use_tlas,
        meshes: graph.meshes.clone(),
        instances,
        materials: graph.materials.clone(),
        textures: graph.textures.clone(),
        lights,
        environment: graph.environment.clone(),
        camera,
        render: eff_render,
        audio_tracks,
        overlays,
        bounds,
        stats,
    })
}

pub(crate) fn world_mesh_aabb(mesh: &Mesh, transform: Mat4) -> Aabb {
    let mut b = Aabb::empty();
    for &p in &mesh.positions {
        b = b.expand_point(transform.transform_point(p));
    }
    b
}

pub(crate) fn compute_alignment_delta(
    stmt: &Statement,
    mut current_bounds: Aabb,
    local_trs: Trs,
    assets: &NodeAssets,
    errors: &mut Vec<Diagnostic>,
) -> Vec3 {
    let mut total_delta = Vec3::ZERO;
    for entry in &stmt.entries {
        match entry.key.as_str() {
            "on" => {
                let (spec, gap) = match &entry.value {
                    Value::String(s) | Value::Ident(s) => (s.as_str(), 0.0f32),
                    Value::List(items) if !items.is_empty() => (
                        items[0].as_str().unwrap_or(""),
                        items.get(1).and_then(|v| v.as_number()).unwrap_or(0.0),
                    ),
                    _ => {
                        bad_value(
                            entry,
                            "\"part.top|bottom|left|right|front|back|center\" [gap]",
                            errors,
                        );
                        continue;
                    }
                };
                let (target_name, face) = match spec.rsplit_once('.') {
                    Some((p, f)) => (p, f),
                    None => (spec, "top"),
                };
                let Some(tb) = assets.part_bounds.get(target_name) else {
                    let mut avail: Vec<&str> =
                        assets.part_bounds.keys().map(|s| s.as_str()).collect();
                    avail.sort_unstable();
                    errors.push(
                        Diagnostic::error(
                            "SCN001",
                            format!("undefined alignment target '{target_name}' in 'on'"),
                            entry.span,
                        )
                        .with_hint(format!("available parts: {}", avail.join(", "))),
                    );
                    continue;
                };
                let tc = (tb.min + tb.max) * 0.5;
                let sc = (current_bounds.min + current_bounds.max) * 0.5;
                // Preserve user `pos` as an explicit offset relative to the aligned target face.
                let off = local_trs.translation;
                let d = match face {
                    "top" => Vec3::new(
                        tc.x - sc.x + off.x,
                        tb.max.y + gap - current_bounds.min.y + off.y,
                        tc.z - sc.z + off.z,
                    ),
                    "bottom" => Vec3::new(
                        tc.x - sc.x + off.x,
                        tb.min.y - gap - current_bounds.max.y + off.y,
                        tc.z - sc.z + off.z,
                    ),
                    "right" => Vec3::new(
                        tb.max.x + gap - current_bounds.min.x + off.x,
                        tc.y - sc.y + off.y,
                        tc.z - sc.z + off.z,
                    ),
                    "left" => Vec3::new(
                        tb.min.x - gap - current_bounds.max.x + off.x,
                        tc.y - sc.y + off.y,
                        tc.z - sc.z + off.z,
                    ),
                    "front" => Vec3::new(
                        tc.x - sc.x + off.x,
                        tc.y - sc.y + off.y,
                        tb.max.z + gap - current_bounds.min.z + off.z,
                    ),
                    "back" => Vec3::new(
                        tc.x - sc.x + off.x,
                        tc.y - sc.y + off.y,
                        tb.min.z - gap - current_bounds.max.z + off.z,
                    ),
                    "center" => Vec3::new(
                        tc.x - sc.x + off.x,
                        tc.y - sc.y + off.y,
                        tc.z - sc.z + off.z,
                    ),
                    other => {
                        errors.push(
                            Diagnostic::error(
                                "DSL004",
                                format!("unknown alignment face '{other}'"),
                                entry.span,
                            )
                            .with_hint(
                                "valid faces: top, bottom, left, right, front, back, center",
                            ),
                        );
                        Vec3::ZERO
                    }
                };
                total_delta += d;
                current_bounds.min += d;
                current_bounds.max += d;
            }
            "ground" => {
                let target_y = if let Some(b) = entry.value.as_bool() {
                    if !b {
                        continue;
                    }
                    0.0
                } else if let Some(y) = entry.value.as_number() {
                    y
                } else {
                    bad_value(entry, "true or y-elevation number", errors);
                    continue;
                };
                let dy = target_y - current_bounds.min.y;
                let d = Vec3::new(0.0, dy, 0.0);
                total_delta += d;
                current_bounds.min += d;
                current_bounds.max += d;
            }
            _ => {}
        }
    }
    total_delta
}
