//! Building a `SceneGraph` from a parsed DSL document.

use crate::*;

#[derive(Default)]
pub(crate) struct NodeAssets {
    pub(crate) templates: HashMap<String, (usize, Option<String>)>,
    pub(crate) part_transforms: HashMap<String, (usize, Mat4)>,
    pub(crate) part_bounds: HashMap<String, Aabb>,
    pub(crate) imported: HashMap<String, Vec<(usize, u32)>>,
    pub(crate) imported_lights: HashMap<String, Vec<Light>>,
}

pub fn build_from_document(doc: &Document) -> (SceneGraph, Vec<Diagnostic>) {
    build_from_document_with_loader(doc, None)
}

pub fn build_from_document_with_loader(
    doc: &Document,
    loader: Option<&dyn AssetLoader>,
) -> (SceneGraph, Vec<Diagnostic>) {
    let mut graph = SceneGraph {
        title: doc.title.clone(),
        ..Default::default()
    };
    let mut errors = Vec::new();
    let mut material_ids: HashMap<String, u32> = HashMap::new();
    let mut tex_cache: HashMap<(String, bool), usize> = HashMap::new();
    let mut assets = NodeAssets::default();
    let mut placements: Vec<character::ClipPlacement> = Vec::new();
    graph.materials.push(Material::default());
    material_ids.insert("default".into(), 0);

    for stmt in &doc.statements {
        match stmt.kind {
            StatementKind::Import => {
                let path = stmt
                    .entries
                    .first()
                    .and_then(|e| e.value.as_str())
                    .unwrap_or("");
                let Some(loader) = loader else {
                    errors.push(
                        Diagnostic::error(
                            "IO001",
                            format!("asset import '{path}' requires an asset loader"),
                            stmt.span,
                        )
                        .with_hint(
                            "use the umbra CLI or pass an AssetLoader to build_from_document_with_loader",
                        ),
                    );
                    continue;
                };
                let alias = stmt.name.clone().unwrap_or_else(|| {
                    std::path::Path::new(path)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("asset")
                        .to_string()
                });
                match loader.load_bundle(path, stmt.span) {
                    Ok(bundle) => {
                        let mut loaded = Vec::with_capacity(bundle.parts.len());
                        for part in bundle.parts {
                            errors.extend(validate_mesh(&part.mesh, &part.name, stmt.span, false));
                            let mesh_id = graph.meshes.len();
                            graph.meshes.push(part.mesh);
                            let mat_id = graph.materials.len() as u32;
                            graph.materials.push(part.material);
                            loaded.push((mesh_id, mat_id));
                        }
                        assets.imported.insert(alias.clone(), loaded);
                        if !bundle.lights.is_empty() {
                            assets.imported_lights.insert(alias, bundle.lights);
                        }
                    }
                    Err(d) => errors.push(d),
                }
            }
            StatementKind::Render => {
                read_render(stmt, &mut graph.render, &mut errors);
            }
            StatementKind::Environment => {
                let has_explicit_color = stmt.entries.iter().any(|e| e.key == "color");
                for e in &stmt.entries {
                    match e.key.as_str() {
                        "color" => {
                            if let Some(v) = e.value.as_vec3() {
                                graph.environment.color = Vec3::new(v[0], v[1], v[2]);
                            } else {
                                bad_value(e, "vec3 [r, g, b]", &mut errors);
                            }
                        }
                        "strength" => {
                            if let Some(n) = e.value.as_number() {
                                graph.environment.strength = n.max(0.0);
                            } else {
                                bad_value(e, "number", &mut errors);
                            }
                        }
                        "hdri" => {
                            let Some(path) = e.value.as_str() else {
                                bad_value(e, "quoted HDRI path string", &mut errors);
                                continue;
                            };
                            let tex_id = load_material_texture(
                                path,
                                true,
                                e.span,
                                loader,
                                &mut graph.textures,
                                &mut tex_cache,
                                &mut errors,
                            );
                            graph.environment.hdri = tex_id;
                            if !has_explicit_color {
                                graph.environment.color = Vec3::ONE;
                            }
                        }
                        "sky" => {
                            if let Some(b) = e.value.as_bool() {
                                graph.environment.sky = b;
                                if b && !has_explicit_color {
                                    graph.environment.color = Vec3::ONE;
                                }
                            } else {
                                bad_value(e, "true or false", &mut errors);
                            }
                        }
                        "sun_direction" => {
                            if let Some(v) = e.value.as_vec3() {
                                graph.environment.sun_direction =
                                    Vec3::new(v[0], v[1], v[2]).normalize_or(Vec3::Y);
                            } else {
                                bad_value(e, "vec3 [x, y, z]", &mut errors);
                            }
                        }
                        "turbidity" => {
                            if let Some(n) = e.value.as_number() {
                                graph.environment.turbidity = n.clamp(1.0, 10.0);
                            } else {
                                bad_value(e, "number in 1..10", &mut errors);
                            }
                        }
                        "fog_density" => {
                            if let Some(n) = e.value.as_number() {
                                graph.environment.fog_density = n.max(0.0);
                            } else {
                                bad_value(e, "non-negative number", &mut errors);
                            }
                        }
                        "ground_fade" => {
                            if let Some(b) = e.value.as_bool() {
                                graph.environment.ground_fade = if b { 12.0 } else { 0.0 };
                            } else if let Some(n) = e.value.as_number() {
                                graph.environment.ground_fade = n.max(0.0);
                            } else {
                                bad_value(e, "true, false, or fade radius > 0", &mut errors);
                            }
                        }
                        "gravity" => {
                            if let Some(v) = e.value.as_vec3() {
                                graph.environment.gravity = Vec3::new(v[0], v[1], v[2]);
                            } else if let Some(n) = e.value.as_number() {
                                graph.environment.gravity = Vec3::new(0.0, n, 0.0);
                            } else {
                                bad_value(e, "vec3 [x, y, z] or scalar Y gravity", &mut errors);
                            }
                        }
                        _ => {}
                    }
                }
            }
            StatementKind::Material => {
                let name = stmt.name.clone().unwrap_or_default();
                let mat = read_material(
                    stmt,
                    name.clone(),
                    loader,
                    &mut graph.textures,
                    &mut tex_cache,
                    &mut errors,
                );
                let id = graph.materials.len() as u32;
                graph.materials.push(mat);
                material_ids.insert(name.clone(), id);
            }
            StatementKind::Camera => {
                let name = stmt.name.clone().unwrap_or_default();
                let track = key_opt_str(stmt, "track");
                if let Some(cam) = read_camera(stmt, track.is_some(), &mut errors) {
                    let id = graph.nodes.len();
                    graph.nodes.push(Node {
                        name: name.clone(),
                        parent: None,
                        base_trs: Trs::default(),
                        local_trs: Trs::default(),
                        transform: Mat4::IDENTITY,
                        base_camera: Some(cam),
                        base_light: None,
                        base_mesh: None,
                        skin: None,
                        morphs: Vec::new(),
                        physics: PhysicsProps::default(),
                        kind: NodeKind::Camera(cam),
                        material_ref: None,
                        track,
                        attach: None,
                        span: stmt.span,
                    });
                    if graph.active_camera.is_none() {
                        graph.active_camera = Some(id);
                    }
                }
            }
            StatementKind::Light => {
                let name = stmt.name.clone().unwrap_or_default();
                let local_trs = read_trs(stmt, &mut errors);
                let transform = local_trs.to_mat4();
                let track = key_opt_str(stmt, "track");
                if let Some(local_light) = read_light(stmt, Mat4::IDENTITY, &mut errors) {
                    let world_light = transform_light(&local_light, transform);
                    graph.nodes.push(Node {
                        name,
                        parent: None,
                        base_trs: local_trs,
                        local_trs,
                        transform: Mat4::IDENTITY,
                        base_camera: None,
                        base_light: Some(local_light),
                        base_mesh: None,
                        skin: None,
                        morphs: Vec::new(),
                        physics: PhysicsProps::default(),
                        kind: NodeKind::Light(world_light),
                        material_ref: None,
                        track,
                        attach: None,
                        span: stmt.span,
                    });
                }
            }
            StatementKind::Skeleton => {
                let skel = read_skeleton(stmt, &mut errors);
                graph.skeletons.push(skel);
            }
            StatementKind::Character => {
                let skel = character::read_character(stmt, &mut errors);
                graph.skeletons.push(skel);
            }
            StatementKind::Play => {
                if let Some(pl) = character::read_placement(stmt, &mut errors) {
                    placements.push(pl);
                }
            }
            StatementKind::Part | StatementKind::Group | StatementKind::Instance => {
                build_node(
                    stmt,
                    None,
                    Mat4::IDENTITY,
                    &mut assets,
                    &mut graph,
                    &mut errors,
                );
            }
            StatementKind::Animate => {
                if let Some(anim) = read_animation(stmt, &mut errors) {
                    graph.animations.push(anim);
                }
            }
            StatementKind::Audio => {
                if let Some(track) = read_audio(stmt, loader, &mut errors) {
                    graph.audio_tracks.push(track);
                }
            }
            StatementKind::Overlay => {
                if let Some(ov) = read_overlay(stmt, &mut errors) {
                    graph.overlays.push(ov);
                }
            }
            StatementKind::Emitter => {
                if let Some(em) = read_emitter(stmt, &mut graph.meshes, &mut errors) {
                    graph.emitters.push(em);
                }
            }
            StatementKind::Scene => {}
        }
    }

    graph.base_materials = graph.materials.clone();

    if !placements.is_empty() {
        let tracks = character::expand_placements(&placements, &graph.skeletons, &mut errors);
        graph.animations.extend(tracks);
    }
    for node in &graph.nodes {
        if let Some(att) = &node.attach {
            let ok = att.split_once('.').is_some_and(|(s, b)| {
                graph
                    .skeletons
                    .iter()
                    .any(|sk| sk.name == s && sk.bones.iter().any(|bn| bn.name == b))
            });
            if !ok {
                let mut joints: Vec<String> = graph
                    .skeletons
                    .iter()
                    .flat_map(|sk| {
                        sk.bones
                            .iter()
                            .map(move |b| format!("{}.{}", sk.name, b.name))
                    })
                    .collect();
                joints.sort_unstable();
                errors.push(
                    Diagnostic::error(
                        "CHR003",
                        format!("undefined attach joint '{att}' on '{}'", node.name),
                        node.span,
                    )
                    .with_hint(if joints.is_empty() {
                        "declare a character first: character \"robot\" { height 1.8; }".to_string()
                    } else {
                        format!("available joints: {}", joints.join(", "))
                    }),
                );
            }
        }
    }

    for anim in &graph.animations {
        let is_bone = anim.target.split_once('.').is_some_and(|(s, b)| {
            graph.skeletons.iter().any(|sk| {
                sk.name == s
                    && (sk.bones.iter().any(|bn| bn.name == b)
                        || sk.ik_chains.iter().any(|ic| ic.name == b))
            })
        });
        let is_node = graph.nodes.iter().any(|n| n.name == anim.target);
        let is_mat = graph.materials.iter().any(|m| m.name == anim.target);
        if !is_bone && !is_node && !is_mat {
            errors.push(
                Diagnostic::error(
                    "SCN001",
                    format!("undefined animation target '{}'", anim.target),
                    anim.span,
                )
                .with_hint(
                    "animate must name an existing part, group, instance, camera, light, material, skeleton.bone, or skeleton.ik_chain",
                ),
            );
        }
    }

    for node in &graph.nodes {
        if let Some(t) = &node.track {
            if !graph.nodes.iter().any(|n| &n.name == t) {
                errors.push(
                    Diagnostic::error("SCN001", format!("undefined track target '{t}'"), node.span)
                        .with_hint("track must name an existing part, group, or instance"),
                );
            }
        }
    }

    let mut available: Vec<String> = material_ids.keys().cloned().collect();
    available.sort_unstable();
    for node in &mut graph.nodes {
        if let Some((mat_name, span)) = &node.material_ref {
            if let Some(&id) = material_ids.get(mat_name) {
                if let NodeKind::Mesh(_, mat_id) = &mut node.kind {
                    *mat_id = id;
                }
            } else {
                errors.push(
                    Diagnostic::error("SCN001", format!("undefined material '{mat_name}'"), *span)
                        .with_hint(format!("available materials: {}", available.join(", "))),
                );
            }
        }
    }
    for em in &mut graph.emitters {
        if let Some((mat_name, span)) = &em.material_ref {
            if let Some(&id) = material_ids.get(mat_name) {
                em.material_id = id;
            } else {
                errors.push(
                    Diagnostic::error("SCN001", format!("undefined material '{mat_name}'"), *span)
                        .with_hint(format!("available materials: {}", available.join(", "))),
                );
            }
        }
    }
    if !graph.emitters.is_empty() {
        graph.particle_instances =
            evaluate_emitter_instances(&graph.emitters, graph.render.fps, 0.0);
    }
    ensure_static_blas_cache(&mut graph);

    (graph, errors)
}

pub(crate) fn build_node(
    stmt: &Statement,
    parent_idx: Option<usize>,
    parent_mat: Mat4,
    assets: &mut NodeAssets,
    graph: &mut SceneGraph,
    errors: &mut Vec<Diagnostic>,
) {
    let attach = key_opt_str(stmt, "attach");
    let mut local_trs = read_trs(stmt, errors);
    let mut transform = parent_mat * local_trs.to_mat4();
    let name = stmt.name.clone().unwrap_or_default();
    if let Some(scale) = scale_of(&transform) {
        if scale.x <= 0.0 || scale.y <= 0.0 || scale.z <= 0.0 {
            errors.push(
                Diagnostic::error(
                    "SCN004",
                    format!("non-positive scale on '{name}'"),
                    stmt.span,
                )
                .with_hint("all scale components must be > 0"),
            );
        }
    } else {
        errors.push(Diagnostic::error(
            "SCN004",
            format!("singular transform on '{name}'"),
            stmt.span,
        ));
    }

    match stmt.kind {
        StatementKind::Group => {
            let group_idx = graph.nodes.len();
            let track = key_opt_str(stmt, "track");
            graph.nodes.push(Node {
                name: name.clone(),
                parent: parent_idx,
                base_trs: local_trs,
                local_trs,
                transform,
                base_camera: None,
                base_light: None,
                base_mesh: None,
                skin: None,
                morphs: Vec::new(),
                physics: PhysicsProps::default(),
                kind: NodeKind::Group,
                material_ref: None,
                track,
                attach: attach.clone(),
                span: stmt.span,
            });
            for child in &stmt.children {
                build_node(child, Some(group_idx), transform, assets, graph, errors);
            }
            let mut grp_bounds = Aabb::empty();
            for node in graph.nodes.iter().skip(group_idx + 1) {
                if let NodeKind::Mesh(mid, _) = node.kind {
                    if let Some(m) = graph.meshes.get(mid) {
                        grp_bounds = grp_bounds.union(world_mesh_aabb(m, node.transform));
                    }
                }
            }
            if grp_bounds.min.x <= grp_bounds.max.x {
                let delta = compute_alignment_delta(stmt, grp_bounds, local_trs, assets, errors);
                if delta.length_squared() > 0.0 {
                    local_trs.translation += delta;
                    transform = parent_mat * local_trs.to_mat4();
                    graph.nodes[group_idx].base_trs = local_trs;
                    graph.nodes[group_idx].local_trs = local_trs;
                    graph.nodes[group_idx].transform = transform;
                    let shift = Mat4::from_translation(delta);
                    for node in graph.nodes.iter_mut().skip(group_idx + 1) {
                        node.transform = shift * node.transform;
                    }
                    grp_bounds = Aabb {
                        min: grp_bounds.min + delta,
                        max: grp_bounds.max + delta,
                    };
                }
                if !name.is_empty() {
                    assets.part_bounds.insert(name, grp_bounds);
                }
            }
        }
        StatementKind::Part | StatementKind::Instance => {
            let track = key_opt_str(stmt, "track");
            let mesh_entry = stmt.entries.iter().find(|e| e.key == "mesh");
            let explicit_mat = stmt
                .entries
                .iter()
                .find(|e| e.key == "material")
                .and_then(|e| e.value.as_str().map(|s| (s.to_string(), e.span)));

            if mesh_entry.is_none() && stmt.kind == StatementKind::Instance {
                if let Some(imported_parts) = assets.imported.get(&name).cloned() {
                    if imported_parts.len() == 1 {
                        let (mesh_id, default_mat_id) = imported_parts[0];
                        graph.nodes.push(Node {
                            name: name.clone(),
                            parent: parent_idx,
                            base_trs: local_trs,
                            local_trs,
                            transform,
                            base_camera: None,
                            base_light: None,
                            base_mesh: None,
                            skin: None,
                            morphs: Vec::new(),
                            physics: PhysicsProps::default(),
                            kind: NodeKind::Mesh(mesh_id, default_mat_id),
                            material_ref: explicit_mat,
                            track,
                            attach: None,
                            span: stmt.span,
                        });
                    } else {
                        let group_idx = graph.nodes.len();
                        graph.nodes.push(Node {
                            name: name.clone(),
                            parent: parent_idx,
                            base_trs: local_trs,
                            local_trs,
                            transform,
                            base_camera: None,
                            base_light: None,
                            base_mesh: None,
                            skin: None,
                            morphs: Vec::new(),
                            physics: PhysicsProps::default(),
                            kind: NodeKind::Group,
                            material_ref: None,
                            track,
                            attach: None,
                            span: stmt.span,
                        });
                        for (idx, (mesh_id, default_mat_id)) in
                            imported_parts.into_iter().enumerate()
                        {
                            graph.nodes.push(Node {
                                name: format!("{name}_{idx}"),
                                parent: Some(group_idx),
                                base_trs: Trs::default(),
                                local_trs: Trs::default(),
                                transform,
                                base_camera: None,
                                base_light: None,
                                base_mesh: None,
                                skin: None,
                                morphs: Vec::new(),
                                physics: PhysicsProps::default(),
                                kind: NodeKind::Mesh(mesh_id, default_mat_id),
                                material_ref: explicit_mat.clone(),
                                track: None,
                                attach: None,
                                span: stmt.span,
                            });
                        }
                    }
                    if let Some(imp_lights) = assets.imported_lights.get(&name) {
                        for lt in imp_lights {
                            // Emissive imported meshes regenerate `:emitter` lights at compile time.
                            if lt.name.contains("_emitter") {
                                continue;
                            }
                            let cloned = transform_light(lt, transform);
                            graph.nodes.push(Node {
                                name: cloned.name.clone(),
                                parent: parent_idx,
                                base_trs: local_trs,
                                local_trs,
                                transform,
                                base_camera: None,
                                base_light: Some(lt.clone()),
                                base_mesh: None,
                                skin: None,
                                morphs: Vec::new(),
                                physics: PhysicsProps::default(),
                                kind: NodeKind::Light(cloned),
                                material_ref: None,
                                track: None,
                                attach: None,
                                span: stmt.span,
                            });
                        }
                    }
                    return;
                }
            }

            let visible = stmt
                .entries
                .iter()
                .find(|e| e.key == "visible")
                .and_then(|e| e.value.as_bool())
                .unwrap_or(true);
            let mut inherited_mat: Option<(String, Span)> = None;
            let mesh_id = match mesh_entry {
                Some(e) => {
                    let mut m = build_mesh_entry(e, errors);
                    let prim_name = e
                        .value
                        .as_list()
                        .and_then(|l| l.first())
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if stmt.kind == StatementKind::Part {
                        apply_part_modifiers(stmt, transform, &mut m, assets, graph, errors);
                    }
                    let require_manifold = stmt
                        .entries
                        .iter()
                        .find(|en| en.key == "manifold")
                        .and_then(|en| en.value.as_bool())
                        .unwrap_or(!matches!(prim_name, "plane" | "disk"));
                    let check_self_intersection = stmt
                        .entries
                        .iter()
                        .find(|en| en.key == "check_self_intersection")
                        .and_then(|en| en.value.as_bool())
                        .unwrap_or(false);
                    let min_wall = stmt
                        .entries
                        .iter()
                        .find(|en| en.key == "min_wall_thickness")
                        .and_then(|en| en.value.as_number());
                    errors.extend(validate_mesh_extended(
                        &m,
                        &name,
                        stmt.span,
                        require_manifold,
                        check_self_intersection,
                        min_wall,
                    ));
                    let id = graph.meshes.len();
                    graph.meshes.push(m);
                    if stmt.kind == StatementKind::Part && !name.is_empty() {
                        assets.templates.insert(
                            name.clone(),
                            (id, explicit_mat.as_ref().map(|(s, _)| s.clone())),
                        );
                        assets.part_transforms.insert(name.clone(), (id, transform));
                    }
                    id
                }
                None if stmt.kind == StatementKind::Instance => {
                    if let Some((tmpl_id, tmpl_mat)) = assets.templates.get(&name) {
                        if explicit_mat.is_none() {
                            inherited_mat = tmpl_mat.as_ref().map(|s| (s.clone(), stmt.span));
                        }
                        *tmpl_id
                    } else {
                        let mut available: Vec<String> = assets.templates.keys().cloned().collect();
                        available.extend(assets.imported.keys().cloned());
                        available.sort_unstable();
                        available.dedup();
                        let hint = if available.is_empty() {
                            "define a 'part' or 'import' before instancing it, or add 'mesh ...;'"
                                .to_string()
                        } else {
                            format!("available parts/imports: {}", available.join(", "))
                        };
                        errors.push(
                            Diagnostic::error(
                                "SCN001",
                                format!("undefined part or asset '{name}' for instance"),
                                stmt.span,
                            )
                            .with_hint(hint),
                        );
                        let id = graph.meshes.len();
                        graph.meshes.push(Mesh::default());
                        id
                    }
                }
                None => {
                    errors.push(
                        Diagnostic::error(
                            "DSL003",
                            format!("part '{name}' is missing a mesh statement"),
                            stmt.span,
                        )
                        .with_hint("add e.g. 'mesh sphere 0.5;'"),
                    );
                    let id = graph.meshes.len();
                    graph.meshes.push(Mesh::default());
                    id
                }
            };
            if !visible {
                return;
            }
            let mut node_skin = None;
            let mut node_morphs = Vec::new();
            let mut node_base_mesh = None;
            let mut node_physics = PhysicsProps::default();
            if stmt.kind == StatementKind::Part {
                let (sk, ms) = build_part_rig_and_morphs(
                    stmt,
                    &graph.meshes[mesh_id],
                    &graph.skeletons,
                    errors,
                );
                if sk.is_some() || !ms.is_empty() {
                    node_base_mesh = Some(graph.meshes[mesh_id].clone());
                }
                node_skin = sk;
                node_morphs = ms;
                let prim_name = mesh_entry
                    .and_then(|e| e.value.as_list())
                    .and_then(|l| l.first())
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                node_physics = read_physics_props(
                    stmt,
                    &graph.meshes[mesh_id],
                    local_trs.scale,
                    prim_name,
                    errors,
                );
            }
            let material_ref = explicit_mat.or(inherited_mat);
            let wb = world_mesh_aabb(&graph.meshes[mesh_id], transform);
            if wb.min.x <= wb.max.x {
                let delta = compute_alignment_delta(stmt, wb, local_trs, assets, errors);
                if delta.length_squared() > 0.0 {
                    local_trs.translation += delta;
                    transform = parent_mat * local_trs.to_mat4();
                }
                if !name.is_empty() {
                    let final_wb = world_mesh_aabb(&graph.meshes[mesh_id], transform);
                    assets.part_bounds.insert(name.clone(), final_wb);
                    if stmt.kind == StatementKind::Part {
                        assets
                            .part_transforms
                            .insert(name.clone(), (mesh_id, transform));
                    }
                }
            }
            graph.nodes.push(Node {
                name,
                parent: parent_idx,
                base_trs: local_trs,
                local_trs,
                transform,
                base_camera: None,
                base_light: None,
                base_mesh: node_base_mesh,
                skin: node_skin,
                morphs: node_morphs,
                physics: node_physics,
                kind: NodeKind::Mesh(mesh_id, 0),
                material_ref,
                track,
                attach: attach.clone(),
                span: stmt.span,
            });
        }
        StatementKind::Light => {
            let track = key_opt_str(stmt, "track");
            if let Some(local_light) = read_light(stmt, Mat4::IDENTITY, errors) {
                let world_light = transform_light(&local_light, transform);
                graph.nodes.push(Node {
                    name,
                    parent: parent_idx,
                    base_trs: local_trs,
                    local_trs,
                    transform: Mat4::IDENTITY,
                    base_camera: None,
                    base_light: Some(local_light),
                    base_mesh: None,
                    skin: None,
                    morphs: Vec::new(),
                    physics: PhysicsProps::default(),
                    kind: NodeKind::Light(world_light),
                    material_ref: None,
                    track,
                    attach: None,
                    span: stmt.span,
                });
            }
        }
        StatementKind::Camera => {
            let track = key_opt_str(stmt, "track");
            if let Some(mut cam) = read_camera(stmt, track.is_some(), errors) {
                let base_cam = cam;
                cam.pos = transform.transform_point(cam.pos);
                cam.forward = transform.transform_vec(cam.forward).normalize();
                cam.right = transform.transform_vec(cam.right).normalize();
                cam.up = transform.transform_vec(cam.up).normalize();
                graph.nodes.push(Node {
                    name,
                    parent: parent_idx,
                    base_trs: local_trs,
                    local_trs,
                    transform: Mat4::IDENTITY,
                    base_camera: Some(base_cam),
                    base_light: None,
                    base_mesh: None,
                    skin: None,
                    morphs: Vec::new(),
                    physics: PhysicsProps::default(),
                    kind: NodeKind::Camera(cam),
                    material_ref: None,
                    track,
                    attach: None,
                    span: stmt.span,
                });
            }
        }
        _ => {}
    }
}
