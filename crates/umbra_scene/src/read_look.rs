//! Reading materials, textures, cameras, and lights from DSL.

use crate::*;

pub(crate) fn read_material(
    stmt: &Statement,
    name: String,
    loader: Option<&dyn AssetLoader>,
    textures: &mut Vec<Texture>,
    tex_cache: &mut HashMap<(String, bool), usize>,
    errors: &mut Vec<Diagnostic>,
) -> Material {
    let mut m = Material {
        name,
        ..Default::default()
    };
    let has_explicit_opacity = stmt.entries.iter().any(|e| e.key == "opacity");
    let has_explicit_base = stmt.entries.iter().any(|e| e.key == "base");
    let has_explicit_roughness = stmt.entries.iter().any(|e| e.key == "roughness");
    let has_explicit_metallic = stmt.entries.iter().any(|e| e.key == "metallic");
    let has_explicit_emission = stmt.entries.iter().any(|e| e.key == "emission");

    for e in &stmt.entries {
        match e.key.as_str() {
            "base" => {
                if let Some(v) = e.value.as_vec3() {
                    m.base = Vec3::new(v[0], v[1], v[2]);
                } else if let Some(v) = e.value.as_vec4() {
                    m.base = Vec3::new(v[0], v[1], v[2]);
                    if !has_explicit_opacity {
                        m.opacity = v[3].clamp(0.0, 1.0);
                    }
                } else {
                    bad_value(e, "vec3 [r, g, b] or vec4 [r, g, b, a]", errors);
                }
            }
            "emission" => {
                if let Some(v) = e.value.as_vec3() {
                    m.emission = Vec3::new(v[0], v[1], v[2]);
                } else {
                    bad_value(e, "vec3 [r, g, b]", errors);
                }
            }
            "metallic"
            | "roughness"
            | "emission_strength"
            | "opacity"
            | "ior"
            | "transmission"
            | "dispersion"
            | "clearcoat"
            | "clearcoat_roughness" => {
                let Some(v) = e.value.as_number() else {
                    bad_value(e, "number", errors);
                    continue;
                };
                if !(0.0..=1.0).contains(&v) && e.key != "ior" && e.key != "emission_strength" {
                    errors.push(Diagnostic::error(
                        "MAT001",
                        format!("'{}' must be in 0..1", e.key),
                        e.span,
                    ));
                    continue;
                }
                match e.key.as_str() {
                    "metallic" => m.metallic = v,
                    "roughness" => m.roughness = v,
                    "emission_strength" => m.emission_strength = v.max(0.0),
                    "opacity" => m.opacity = v,
                    "transmission" => m.transmission = v,
                    "dispersion" => m.dispersion = v,
                    "clearcoat" => m.clearcoat = v,
                    "clearcoat_roughness" => m.clearcoat_roughness = v,
                    _ => m.ior = v.max(1.0),
                }
            }
            "base_texture" | "roughness_texture" | "metallic_texture" | "normal_texture"
            | "emission_texture" => {
                let Some(path) = e.value.as_str() else {
                    bad_value(e, "quoted texture path string", errors);
                    continue;
                };
                let srgb = matches!(e.key.as_str(), "base_texture" | "emission_texture");
                let tex_id =
                    load_material_texture(path, srgb, e.span, loader, textures, tex_cache, errors);
                match e.key.as_str() {
                    "base_texture" => {
                        m.base_texture = tex_id;
                        if !has_explicit_base {
                            m.base = Vec3::ONE;
                        }
                    }
                    "roughness_texture" => {
                        m.roughness_texture = tex_id;
                        if !has_explicit_roughness {
                            m.roughness = 1.0;
                        }
                    }
                    "metallic_texture" => {
                        m.metallic_texture = tex_id;
                        if !has_explicit_metallic {
                            m.metallic = 1.0;
                        }
                    }
                    "normal_texture" => m.normal_texture = tex_id,
                    _ => {
                        m.emission_texture = tex_id;
                        if !has_explicit_emission {
                            m.emission = Vec3::ONE;
                        }
                    }
                }
            }
            "node" => parse_material_node(e, &mut m, errors),
            _ => {}
        }
    }
    if (m.base.min_elem() < 0.0) || (m.emission.min_elem() < 0.0) {
        errors.push(Diagnostic::error(
            "MAT001",
            "color components must be >= 0",
            stmt.span,
        ));
    }
    m
}

pub(crate) fn parse_material_node(e: &Entry, m: &mut Material, errors: &mut Vec<Diagnostic>) {
    let Some(items) = e.value.as_list() else {
        bad_value(e, "<slot> <kind> <args...>", errors);
        return;
    };
    if items.len() < 3 {
        bad_value(e, "<slot> <kind> <args...>", errors);
        return;
    }
    let Some(slot) = items[0].as_str().and_then(NodeSlot::from_name) else {
        errors.push(
            Diagnostic::error("MAT001", "unknown material node slot", e.span)
                .with_hint("valid slots: base, roughness, metallic, emission, bump"),
        );
        return;
    };
    let kind_str = items[1].as_str().unwrap_or("");
    if items
        .iter()
        .any(|v| matches!(v, Value::Number(n) if !n.is_finite()))
        || items[2].as_number().is_none()
    {
        bad_value(e, "finite numeric material node scale/ior", errors);
        return;
    }
    let op = match kind_str {
        "checker" | "noise" | "fbm" | "marble" | "wave" | "voronoi" | "cell" => {
            let nk = NoiseKind::from_name(kind_str).unwrap();
            let scale = items[2].as_number().unwrap_or(4.0);
            if slot == NodeSlot::Bump {
                let strength = items.get(3).and_then(|v| v.as_number()).unwrap_or(0.05);
                let octaves = items
                    .get(4)
                    .and_then(|v| v.as_number())
                    .map(|n| n as u32)
                    .unwrap_or(4);
                ShaderNodeOp::BumpNoise {
                    kind: nk,
                    scale,
                    octaves,
                    strength,
                }
            } else if items.len() >= 5
                && items[3].as_vec3().is_some()
                && items[4].as_vec3().is_some()
            {
                let a = items[3].as_vec3().unwrap();
                let b = items[4].as_vec3().unwrap();
                let octaves = items
                    .get(5)
                    .and_then(|v| v.as_number())
                    .map(|n| n as u32)
                    .unwrap_or(4);
                let distortion = items.get(6).and_then(|v| v.as_number()).unwrap_or(2.0);
                ShaderNodeOp::Pattern {
                    kind: nk,
                    scale,
                    octaves,
                    distortion,
                    color_a: Vec3::new(a[0], a[1], a[2]),
                    color_b: Vec3::new(b[0], b[1], b[2]),
                }
            } else if items.len() >= 5
                && items[3].as_number().is_some()
                && items[4].as_number().is_some()
            {
                let min_v = items[3].as_number().unwrap();
                let max_v = items[4].as_number().unwrap();
                let octaves = items
                    .get(5)
                    .and_then(|v| v.as_number())
                    .map(|n| n as u32)
                    .unwrap_or(4);
                ShaderNodeOp::ScalarPattern {
                    kind: nk,
                    scale,
                    octaves,
                    min_v,
                    max_v,
                }
            } else {
                bad_value(e, "<slot> <kind> <scale> <val_a> <val_b>", errors);
                return;
            }
        }
        "fresnel" => {
            if items.len() >= 5 {
                let ior = items[2].as_number().unwrap_or(1.5).max(1.0);
                if let (Some(a), Some(b)) = (items[3].as_vec3(), items[4].as_vec3()) {
                    ShaderNodeOp::FresnelMix {
                        ior,
                        a: Vec3::new(a[0], a[1], a[2]),
                        b: Vec3::new(b[0], b[1], b[2]),
                    }
                } else {
                    bad_value(e, "fresnel <ior> [r,g,b] [r,g,b]", errors);
                    return;
                }
            } else {
                bad_value(e, "fresnel <ior> [r,g,b] [r,g,b]", errors);
                return;
            }
        }
        "ramp" => {
            let scale = items[2].as_number().unwrap_or(4.0);
            let mut stops = Vec::new();
            let mut idx = 3usize;
            while idx + 1 < items.len() {
                if let (Some(t), Some(c)) = (items[idx].as_number(), items[idx + 1].as_vec3()) {
                    stops.push(ColorStop {
                        t,
                        color: Vec3::new(c[0], c[1], c[2]),
                    });
                }
                idx += 2;
            }
            if stops.is_empty() {
                bad_value(e, "ramp <scale> <t0> [r,g,b] <t1> [r,g,b] ...", errors);
                return;
            }
            stops.sort_by(|a, b| a.t.total_cmp(&b.t));
            ShaderNodeOp::ColorRamp {
                scale,
                octaves: 4,
                stops,
            }
        }
        _ => {
            errors.push(
                Diagnostic::error(
                    "MAT001",
                    format!("unknown material node kind '{kind_str}'"),
                    e.span,
                )
                .with_hint("valid kinds: checker, noise, marble, voronoi, fresnel, ramp"),
            );
            return;
        }
    };
    m.graph
        .get_or_insert_with(MaterialGraph::default)
        .nodes
        .push((slot, op));
}

pub(crate) fn load_material_texture(
    path: &str,
    srgb: bool,
    span: Span,
    loader: Option<&dyn AssetLoader>,
    textures: &mut Vec<Texture>,
    tex_cache: &mut HashMap<(String, bool), usize>,
    errors: &mut Vec<Diagnostic>,
) -> Option<usize> {
    let key = (path.to_string(), srgb);
    if let Some(&id) = tex_cache.get(&key) {
        return Some(id);
    }
    let Some(loader) = loader else {
        errors.push(
            Diagnostic::error(
                "IO001",
                format!("texture '{path}' requires an asset loader"),
                span,
            )
            .with_hint("use the umbra CLI or pass an AssetLoader"),
        );
        return None;
    };
    match loader.load_texture(path, srgb, span) {
        Ok(tex) => {
            let id = textures.len();
            textures.push(tex);
            tex_cache.insert(key, id);
            Some(id)
        }
        Err(d) => {
            errors.push(d);
            None
        }
    }
}

pub(crate) fn key_opt_str(stmt: &Statement, key: &str) -> Option<String> {
    stmt.entries
        .iter()
        .find(|e| e.key == key)
        .and_then(|e| e.value.as_str().map(|s| s.to_string()))
}

pub(crate) fn compute_light_radiance(lt: &Light) -> Vec3 {
    match &lt.kind {
        LightKind::Directional { .. } => lt.color * lt.power,
        _ => lt.color * lt.power / (lt.source_area() * std::f32::consts::PI).max(1e-5),
    }
}

pub(crate) fn transform_light(lt: &Light, world: Mat4) -> Light {
    let norm_m = world.normal_matrix();
    let mut out = lt.clone();
    out.position = world.transform_point(lt.position);
    out.kind = match &lt.kind {
        LightKind::Directional { direction, angle } => LightKind::Directional {
            direction: norm_m.transform_vec(*direction).normalize_or(-Vec3::Y),
            angle: *angle,
        },
        LightKind::Point { radius } => LightKind::Point { radius: *radius },
        LightKind::Area { shape, normal } => {
            let n = norm_m.transform_vec(*normal).normalize_or(-Vec3::Z);
            let sh = match shape {
                AreaShape::Rect { u, v, .. } => {
                    let nu = world.transform_vec(*u);
                    let nv = world.transform_vec(*v);
                    AreaShape::Rect {
                        area: nu.cross(nv).length().max(1e-6),
                        u: nu,
                        v: nv,
                    }
                }
                AreaShape::Disk { u, v, .. } => {
                    let nu = world.transform_vec(*u);
                    let nv = world.transform_vec(*v);
                    AreaShape::Disk {
                        area: std::f32::consts::PI * nu.length() * nv.length(),
                        u: nu,
                        v: nv,
                    }
                }
                AreaShape::Triangle { v0, e1, e2, .. } => {
                    let nv0 = world.transform_point(*v0);
                    let ne1 = world.transform_vec(*e1);
                    let ne2 = world.transform_vec(*e2);
                    AreaShape::Triangle {
                        v0: nv0,
                        e1: ne1,
                        e2: ne2,
                        area: ne1.cross(ne2).length() * 0.5,
                    }
                }
                AreaShape::Mesh { triangles, .. } => {
                    let moved: Vec<EmitterTriangle> = triangles
                        .iter()
                        .map(|tri| {
                            let e1 = world.transform_vec(tri.e1);
                            let e2 = world.transform_vec(tri.e2);
                            EmitterTriangle {
                                v0: world.transform_point(tri.v0),
                                e1,
                                e2,
                                area: 0.5 * e1.cross(e2).length(),
                            }
                        })
                        .collect();
                    AreaShape::mesh_from_triangles(moved).unwrap_or(AreaShape::Rect {
                        u: Vec3::X,
                        v: Vec3::Y,
                        area: 1.0,
                    })
                }
            };
            LightKind::Area {
                shape: sh,
                normal: n,
            }
        }
    };
    out
}

pub(crate) fn read_camera(
    stmt: &Statement,
    has_track: bool,
    errors: &mut Vec<Diagnostic>,
) -> Option<Camera> {
    let pos = key_vec3(stmt, "pos", Vec3::ZERO, errors);
    let default_target = if has_track { pos - Vec3::Z } else { Vec3::ZERO };
    let target = key_vec3(stmt, "target", default_target, errors);
    let up = key_vec3(stmt, "up", Vec3::Y, errors);
    let fov = key_number(stmt, "fov", 45.0, errors).clamp(1.0, 170.0);
    let size = stmt
        .entries
        .iter()
        .find(|e| e.key == "size")
        .and_then(|e| e.value.as_number());
    let kind = stmt
        .entries
        .iter()
        .find(|e| e.key == "type")
        .and_then(|e| e.value.as_str())
        .unwrap_or("perspective");
    let orthographic_size = if kind == "orthographic" {
        Some(size.unwrap_or(2.0).max(0.01))
    } else {
        None
    };
    let aperture = key_number(stmt, "aperture", 0.0, errors).max(0.0);
    let exposure = key_number(stmt, "exposure", 0.0, errors).clamp(-20.0, 20.0);
    let default_focus = (target - pos).length().max(0.01);
    let has_explicit_focus = stmt.entries.iter().any(|e| e.key == "focus_distance");
    let focus_distance = key_number(stmt, "focus_distance", default_focus, errors).max(0.01);
    match Camera::look_at(pos, target, up, fov, orthographic_size) {
        Some(mut c) => {
            c.aperture = aperture;
            c.focus_distance = focus_distance;
            c.auto_focus = !has_explicit_focus;
            c.exposure = exposure;
            Some(c)
        }
        None => {
            errors.push(
                Diagnostic::error(
                    "SCN002",
                    "camera position and target cannot be equal",
                    stmt.span,
                )
                .with_hint("set 'target' to a different point"),
            );
            None
        }
    }
}

pub(crate) fn read_light(
    stmt: &Statement,
    transform: Mat4,
    errors: &mut Vec<Diagnostic>,
) -> Option<Light> {
    let kind_name = stmt
        .entries
        .iter()
        .find(|e| e.key == "type")
        .and_then(|e| e.value.as_str())
        .unwrap_or("area");
    let color = key_vec3(stmt, "color", Vec3::ONE, errors);
    let power = key_number(stmt, "power", 60.0, errors).max(0.0);
    let position = transform.transform_point(Vec3::ZERO);
    let rot = transform.normal_matrix();

    let kind = match kind_name {
        "area" => {
            let shape_entry = stmt.entries.iter().find(|e| e.key == "shape");
            let shape = match shape_entry {
                Some(e) => match e.value.as_list() {
                    Some(items) if items.len() >= 2 => {
                        let name = items[0].as_str().unwrap_or("rect");
                        match name {
                            "rect" => {
                                let dims = match items[1].as_list() {
                                    Some(l) if l.len() >= 2 => [
                                        l[0].as_number().unwrap_or(1.0).max(0.001),
                                        l[1].as_number().unwrap_or(1.0).max(0.001),
                                    ],
                                    _ => [1.0, 1.0],
                                };
                                let u = rot.transform_vec(Vec3::X) * dims[0];
                                let v = rot.transform_vec(Vec3::Y) * dims[1];
                                AreaShape::Rect {
                                    u,
                                    v,
                                    area: (u.cross(v)).length(),
                                }
                            }
                            "disk" => {
                                let r = items[1].as_number().unwrap_or(0.5).max(0.001);
                                let u = rot.transform_vec(Vec3::X) * r;
                                let v = rot.transform_vec(Vec3::Y) * r;
                                AreaShape::Disk {
                                    u,
                                    v,
                                    area: std::f32::consts::PI * r * r,
                                }
                            }
                            "sphere" => {
                                let r = items[1].as_number().unwrap_or(0.25).max(0.001);
                                let kind = LightKind::Point { radius: r };
                                let source_area = 4.0 * std::f32::consts::PI * r * r;
                                let radiance =
                                    color * power / (source_area * std::f32::consts::PI).max(1e-5);
                                return Some(Light {
                                    name: stmt.name.clone().unwrap_or_default(),
                                    position,
                                    kind,
                                    color,
                                    power,
                                    radiance,
                                });
                            }
                            _ => {
                                errors.push(
                                    Diagnostic::error(
                                        "DSL004",
                                        format!("unknown light shape '{name}'"),
                                        e.span,
                                    )
                                    .with_hint("valid shapes: rect, disk, sphere"),
                                );
                                return None;
                            }
                        }
                    }
                    _ => {
                        let u = rot.transform_vec(Vec3::X);
                        let v = rot.transform_vec(Vec3::Y);
                        AreaShape::Rect { u, v, area: 1.0 }
                    }
                },
                None => {
                    let u = rot.transform_vec(Vec3::X);
                    let v = rot.transform_vec(Vec3::Y);
                    AreaShape::Rect { u, v, area: 1.0 }
                }
            };
            let normal = rot.transform_vec(-Vec3::Z).normalize_or(-Vec3::Z);
            LightKind::Area { shape, normal }
        }
        "directional" => {
            let direction = key_vec3(stmt, "direction", Vec3::new(0.0, -1.0, 0.0), errors)
                .normalize_or(-Vec3::Y);
            let angle = key_number(stmt, "angle", 0.0, errors).max(0.0);
            LightKind::Directional { direction, angle }
        }
        "point" => {
            let radius = key_number(stmt, "radius", 0.1, errors).max(0.001);
            LightKind::Point { radius }
        }
        _ => {
            errors.push(
                Diagnostic::error(
                    "DSL004",
                    format!("unknown light type '{kind_name}'"),
                    stmt.span,
                )
                .with_hint("valid types: area, directional, point"),
            );
            return None;
        }
    };

    let source_area = match &kind {
        LightKind::Area { shape, .. } => shape.area(),
        LightKind::Point { radius } => 4.0 * std::f32::consts::PI * radius * radius,
        LightKind::Directional { .. } => 1.0,
    };
    let radiance = match kind_name {
        "directional" => color * power,
        _ => color * power / (source_area * std::f32::consts::PI).max(1e-5),
    };

    Some(Light {
        name: stmt.name.clone().unwrap_or_default(),
        position,
        kind,
        color,
        power,
        radiance,
    })
}
