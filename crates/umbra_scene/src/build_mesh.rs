//! Mesh construction from DSL entries: primitives, extrude/lathe/tube,
//! SDF, physics/emitter props, and part modifiers.

use crate::*;

pub(crate) fn build_mesh_entry(e: &Entry, errors: &mut Vec<Diagnostic>) -> Mesh {
    let items = match &e.value {
        Value::List(items) => items.as_slice(),
        _ => {
            errors.push(Diagnostic::error(
                "DSL004",
                "mesh expects '<primitive> <args...>'",
                e.span,
            ));
            return Mesh::default();
        }
    };
    let name = items.first().and_then(|v| v.as_str()).unwrap_or("");
    if name == "extrude" {
        return build_extrude_mesh(items, e.span, errors);
    }
    if name == "lathe" || name == "revolve" {
        return build_lathe_mesh(items, e.span, errors);
    }
    if name == "tube" {
        return build_tube_mesh(items, e.span, errors);
    }
    if name == "sdf" {
        return build_sdf_mesh(items, e.span, errors);
    }
    let Some(prim) = Primitive::from_name(name) else {
        errors.push(
            Diagnostic::error("DSL004", format!("unknown primitive '{name}'"), e.span).with_hint(
                "valid primitives: plane, box, sphere, cylinder, cone, torus, disk, cyclorama, extrude, lathe, tube, sdf",
            ),
        );
        return Mesh::default();
    };
    let args: Vec<f32> = items.iter().skip(1).filter_map(|v| v.as_number()).collect();
    if args.len() != items.len() - 1 {
        errors.push(Diagnostic::error(
            "DSL004",
            "primitive arguments must be numbers",
            e.span,
        ));
    }
    match make_primitive(prim, &args, e.span) {
        Ok(m) => m,
        Err(d) => {
            errors.push(d);
            Mesh::default()
        }
    }
}

pub(crate) fn parse_points_2d(items: &[Value], start_idx: usize) -> Option<Vec<Vec2>> {
    let coords: Vec<f32> = if items.len() == start_idx + 1 {
        items[start_idx]
            .as_list()?
            .iter()
            .filter_map(|v| v.as_number())
            .collect()
    } else {
        items[start_idx..]
            .iter()
            .filter_map(|v| v.as_number())
            .collect()
    };
    if coords.len() < 4 || coords.len() % 2 != 0 {
        return None;
    }
    Some(
        coords
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| Vec2::new(c[0], c[1]))
            .collect(),
    )
}

pub(crate) fn build_extrude_mesh(
    items: &[Value],
    span: Span,
    errors: &mut Vec<Diagnostic>,
) -> Mesh {
    let Some(depth) = items.get(1).and_then(|v| v.as_number()) else {
        errors.push(Diagnostic::error(
            "DSL004",
            "extrude expects '<depth> [x0, y0, ...]'",
            span,
        ));
        return Mesh::default();
    };
    let Some(pts) = parse_points_2d(items, 2) else {
        errors.push(Diagnostic::error(
            "DSL004",
            "extrude profile requires >= 3 2D points [x0, y0, x1, y1, ...]",
            span,
        ));
        return Mesh::default();
    };
    if pts.len() < 3 || depth.abs() <= 1e-6 {
        errors.push(Diagnostic::error(
            "DSL004",
            "extrude requires >= 3 points and non-zero depth",
            span,
        ));
        return Mesh::default();
    }
    extrude_polygon(&pts, depth)
}

pub(crate) fn build_lathe_mesh(items: &[Value], span: Span, errors: &mut Vec<Diagnostic>) -> Mesh {
    let Some(segs_f) = items.get(1).and_then(|v| v.as_number()) else {
        errors.push(Diagnostic::error(
            "DSL004",
            "lathe expects '<segments> [r0, y0, r1, y1, ...]' (or optional angle)",
            span,
        ));
        return Mesh::default();
    };
    let (angle, pts_slice, prof_idx) =
        if items.len() >= 4 && items[2].as_number().is_some() && items[3].as_list().is_some() {
            (items[2].as_number().unwrap_or(360.0), items, 3usize)
        } else if items.len() >= 4 && items[2].as_list().is_some() && items[3].as_number().is_some()
        {
            (items[3].as_number().unwrap_or(360.0), &items[..3], 2usize)
        } else {
            (360.0, items, 2usize)
        };
    let Some(pts) = parse_points_2d(pts_slice, prof_idx) else {
        errors.push(Diagnostic::error(
            "DSL004",
            "lathe profile requires >= 2 2D points [r0, y0, r1, y1, ...]",
            span,
        ));
        return Mesh::default();
    };
    revolve_profile(&pts, segs_f.round().clamp(3.0, 720.0) as u32, angle)
}

pub(crate) fn parse_points_3d(items: &[Value], start_idx: usize) -> Option<Vec<Vec3>> {
    if items.len() == start_idx + 1 {
        let list = items[start_idx].as_list()?;
        if list.first().is_some_and(|v| v.as_vec3().is_some()) {
            let mut pts = Vec::with_capacity(list.len());
            for item in list {
                let v = item.as_vec3()?;
                pts.push(Vec3::new(v[0], v[1], v[2]));
            }
            return (pts.len() >= 2).then_some(pts);
        }
    }
    let coords: Vec<f32> = if items.len() == start_idx + 1 {
        items[start_idx]
            .as_list()?
            .iter()
            .filter_map(|v| v.as_number())
            .collect()
    } else {
        items[start_idx..]
            .iter()
            .filter_map(|v| v.as_number())
            .collect()
    };
    if coords.len() < 6 || coords.len() % 3 != 0 {
        return None;
    }
    Some(
        coords
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| Vec3::new(c[0], c[1], c[2]))
            .collect(),
    )
}

pub(crate) fn build_tube_mesh(items: &[Value], span: Span, errors: &mut Vec<Diagnostic>) -> Mesh {
    let Some(radius) = items.get(1).and_then(|v| v.as_number()) else {
        errors.push(Diagnostic::error(
            "DSL004",
            "tube expects '<radius> [radial_segs] [x0, y0, z0, x1, y1, z1, ...]'",
            span,
        ));
        return Mesh::default();
    };
    if radius <= 1e-6 {
        errors.push(Diagnostic::error("DSL004", "tube radius must be > 0", span));
        return Mesh::default();
    }
    let (radial_segs, pts_slice, pts_idx) =
        if items.len() >= 4 && items[2].as_number().is_some() && items[3].as_list().is_some() {
            (
                items[2].as_number().unwrap_or(16.0).round().max(6.0) as u32,
                items,
                3usize,
            )
        } else if items.len() >= 4 && items[2].as_list().is_some() && items[3].as_number().is_some()
        {
            (
                items[3].as_number().unwrap_or(16.0).round().max(6.0) as u32,
                &items[..3],
                2usize,
            )
        } else {
            (16u32, items, 2usize)
        };
    let Some(pts) = parse_points_3d(pts_slice, pts_idx) else {
        errors.push(Diagnostic::error(
            "DSL004",
            "tube requires >= 2 3D control points [[x0,y0,z0], [x1,y1,z1], ...] or flat [x0,y0,z0,...]",
            span,
        ));
        return Mesh::default();
    };
    let path_steps = ((pts.len() - 1) * 8).clamp(8, 96) as u32;
    let m = sweep_spline_tube(radius, &pts, path_steps, radial_segs);
    if m.indices.is_empty() {
        errors.push(Diagnostic::error(
            "DSL004",
            "tube control points collapsed (need distinct endpoints)",
            span,
        ));
    }
    m
}

pub(crate) fn parse_sdf_shape(items: &[Value], idx: usize) -> Option<(SdfShape, usize)> {
    let kind = items.get(idx)?.as_str()?;
    match kind {
        "sphere" => {
            let c = items.get(idx + 1)?.as_vec3()?;
            let r = items.get(idx + 2)?.as_number()?;
            Some((
                SdfShape::Sphere {
                    center: Vec3::new(c[0], c[1], c[2]),
                    radius: r,
                },
                idx + 3,
            ))
        }
        "box" => {
            let c = items.get(idx + 1)?.as_vec3()?;
            let h = items.get(idx + 2)?.as_vec3()?;
            let (round, next) = if let Some(rn) = items.get(idx + 3).and_then(|v| v.as_number()) {
                (rn, idx + 4)
            } else {
                (0.0, idx + 3)
            };
            Some((
                SdfShape::Box {
                    center: Vec3::new(c[0], c[1], c[2]),
                    half: Vec3::new(h[0], h[1], h[2]),
                    round,
                },
                next,
            ))
        }
        "capsule" => {
            let a = items.get(idx + 1)?.as_vec3()?;
            let b = items.get(idx + 2)?.as_vec3()?;
            let r = items.get(idx + 3)?.as_number()?;
            Some((
                SdfShape::Capsule {
                    a: Vec3::new(a[0], a[1], a[2]),
                    b: Vec3::new(b[0], b[1], b[2]),
                    radius: r,
                },
                idx + 4,
            ))
        }
        "torus" => {
            let c = items.get(idx + 1)?.as_vec3()?;
            let major = items.get(idx + 2)?.as_number()?;
            let minor = items.get(idx + 3)?.as_number()?;
            Some((
                SdfShape::Torus {
                    center: Vec3::new(c[0], c[1], c[2]),
                    major,
                    minor,
                },
                idx + 4,
            ))
        }
        _ => None,
    }
}

pub(crate) fn build_sdf_mesh(items: &[Value], span: Span, errors: &mut Vec<Diagnostic>) -> Mesh {
    let (res, mut cur) = if let Some(r) = items.get(1).and_then(|v| v.as_number()) {
        (r.round().clamp(12.0, 72.0) as u32, 2usize)
    } else {
        (32u32, 1usize)
    };
    let Some((first_shape, next_idx)) = parse_sdf_shape(items, cur) else {
        errors.push(
            Diagnostic::error(
                "DSL004",
                "sdf expects '[res] sphere|box|capsule|torus ... [<op> <shape> ...]'",
                span,
            )
            .with_hint(
                "example: mesh sdf 32 sphere [0,0,0] 0.6 smooth_union 0.2 capsule [0,0,0] [0,0.8,0] 0.25",
            ),
        );
        return Mesh::default();
    };
    cur = next_idx;
    let mut terms = vec![SdfTerm {
        op: SdfOp::Union,
        shape: first_shape,
    }];
    while cur < items.len() {
        let Some(op_kw) = items[cur].as_str() else {
            errors.push(Diagnostic::error(
                "DSL004",
                "expected SDF blend operator: union, smooth_union, sub, smooth_sub, intersect",
                span,
            ));
            return Mesh::default();
        };
        cur += 1;
        let op = match op_kw {
            "union" => SdfOp::Union,
            "smooth_union" => {
                let Some(k) = items.get(cur).and_then(|v| v.as_number()) else {
                    errors.push(Diagnostic::error(
                        "DSL004",
                        "smooth_union expects blend radius k before next shape",
                        span,
                    ));
                    return Mesh::default();
                };
                cur += 1;
                SdfOp::SmoothUnion(k.max(0.0))
            }
            "sub" | "subtract" => SdfOp::Subtract,
            "smooth_sub" | "smooth_subtract" => {
                let Some(k) = items.get(cur).and_then(|v| v.as_number()) else {
                    errors.push(Diagnostic::error(
                        "DSL004",
                        "smooth_sub expects blend radius k before next shape",
                        span,
                    ));
                    return Mesh::default();
                };
                cur += 1;
                SdfOp::SmoothSubtract(k.max(0.0))
            }
            "intersect" => SdfOp::Intersect,
            other => {
                errors.push(Diagnostic::error(
                    "DSL004",
                    format!("unknown SDF operator '{other}'"),
                    span,
                ));
                return Mesh::default();
            }
        };
        let Some((shape, nx)) = parse_sdf_shape(items, cur) else {
            errors.push(Diagnostic::error(
                "DSL004",
                format!("expected SDF shape after '{op_kw}'"),
                span,
            ));
            return Mesh::default();
        };
        cur = nx;
        terms.push(SdfTerm { op, shape });
    }
    polygonize_sdf(&terms, res)
}

pub(crate) fn read_physics_props(
    stmt: &Statement,
    mesh: &Mesh,
    scale: Vec3,
    prim_name: &str,
    errors: &mut Vec<Diagnostic>,
) -> PhysicsProps {
    let explicit_mode = key_opt_str(stmt, "physics");
    let mode = match explicit_mode.as_deref() {
        Some("dynamic") => PhysicsMode::Dynamic,
        Some("static") => PhysicsMode::Static,
        Some("none") => PhysicsMode::None,
        Some(other) => {
            errors.push(
                Diagnostic::error(
                    "DSL004",
                    format!("unknown physics mode '{other}'"),
                    stmt.span,
                )
                .with_hint("valid physics modes: dynamic, static, none"),
            );
            PhysicsMode::None
        }
        None => {
            if prim_name == "plane" {
                PhysicsMode::Static
            } else {
                PhysicsMode::None
            }
        }
    };
    let is_plane = prim_name == "plane";
    let is_sphere = prim_name == "sphere";
    let (half_extents, radius) = compute_physics_collider(mesh, scale, is_plane, is_sphere);
    PhysicsProps {
        mode,
        mass: key_number(stmt, "mass", 1.0, errors).clamp(0.01, 100_000.0),
        restitution: key_number(stmt, "restitution", 0.45, errors).clamp(0.0, 1.0),
        friction: key_number(stmt, "friction", 0.5, errors).clamp(0.0, 1.0),
        init_velocity: key_vec3(stmt, "velocity", Vec3::ZERO, errors),
        half_extents,
        radius,
        is_plane,
        is_sphere,
    }
}

pub(crate) fn read_emitter(
    stmt: &Statement,
    meshes: &mut Vec<Mesh>,
    errors: &mut Vec<Diagnostic>,
) -> Option<EmitterSpec> {
    let name = stmt.name.clone().unwrap_or_default();
    let shape = key_opt_str(stmt, "shape").unwrap_or_else(|| "sphere".to_string());
    let proto_mesh = match shape.as_str() {
        "box" => make_primitive(Primitive::Box, &[1.0, 1.0, 1.0], stmt.span).unwrap_or_default(),
        "tetra" | "cone" | "shard" => umbra_geom::cone(0.5, 1.0, 4),
        "sphere" => umbra_geom::sphere(0.5, 10, 6),
        other => {
            errors.push(
                Diagnostic::error(
                    "DSL004",
                    format!("unknown emitter shape '{other}'"),
                    stmt.span,
                )
                .with_hint("valid emitter shapes: sphere, box, tetra"),
            );
            umbra_geom::sphere(0.5, 10, 6)
        }
    };
    let proto_mesh_id = meshes.len();
    meshes.push(proto_mesh);

    let material_ref = stmt
        .entries
        .iter()
        .find(|e| e.key == "material")
        .and_then(|e| e.value.as_str().map(|s| (s.to_string(), e.span)));

    Some(EmitterSpec {
        name,
        proto_mesh_id,
        material_id: 0,
        material_ref,
        pos: key_vec3(stmt, "pos", Vec3::ZERO, errors),
        dir: key_vec3(stmt, "dir", Vec3::Y, errors),
        spread_deg: key_number(stmt, "spread", 25.0, errors).clamp(0.0, 180.0),
        speed: key_number(stmt, "speed", 3.5, errors).max(0.0),
        gravity: key_number(stmt, "gravity", -9.81, errors),
        rate: key_number(stmt, "rate", 30.0, errors).clamp(0.0, 2000.0),
        max_count: key_number(stmt, "count", 64.0, errors)
            .round()
            .clamp(1.0, 512.0) as u32,
        lifetime_frames: key_number(stmt, "lifetime", 24.0, errors).clamp(1.0, 2000.0),
        start_frame: key_number(stmt, "start_frame", 0.0, errors).max(0.0),
        size: key_number(stmt, "size", 0.05, errors).clamp(0.002, 5.0),
        seed: key_number(stmt, "seed", 42.0, errors).max(0.0) as u64,
        span: stmt.span,
    })
}

pub(crate) fn array_count_ok(
    mesh: &Mesh,
    count: u32,
    e: &Entry,
    errors: &mut Vec<Diagnostic>,
) -> bool {
    let tris = mesh.indices.len() / 3;
    let ok = count <= 10_000
        && tris
            .checked_mul(count as usize)
            .is_some_and(|n| n <= 2_000_000)
        && mesh
            .positions
            .len()
            .checked_mul(count as usize)
            .is_some_and(|n| n <= 2_000_000);
    if !ok {
        errors.push(
            Diagnostic::error(
                "DSL004",
                format!(
                    "array count {count} would exceed the 2,000,000 vertex/triangle safety limit"
                ),
                e.span,
            )
            .with_hint("reduce array count or simplify the source mesh"),
        );
    }
    ok
}

pub(crate) fn apply_part_modifiers(
    stmt: &Statement,
    self_world: Mat4,
    mesh: &mut Mesh,
    assets: &NodeAssets,
    graph: &SceneGraph,
    errors: &mut Vec<Diagnostic>,
) {
    let inv_self = self_world.inverse().unwrap_or(Mat4::IDENTITY);
    for e in &stmt.entries {
        match e.key.as_str() {
            "subdiv" => {
                if let Some(n) = e.value.as_number() {
                    if n >= 1.0 {
                        *mesh = subdiv_mesh(mesh, (n.round() as u32).clamp(1, 3));
                    } else {
                        bad_value(e, "subdiv level in 1..=3", errors);
                    }
                } else {
                    bad_value(e, "subdiv level integer in 1..=3", errors);
                }
            }
            "bevel" => {
                if let Some(amt) = e.value.as_number() {
                    if amt > 0.0 {
                        *mesh = bevel_mesh(mesh, amt);
                    }
                } else {
                    bad_value(e, "bevel amount > 0", errors);
                }
            }
            "taper" => {
                if let Some(f) = e.value.as_number() {
                    if f > 0.0 {
                        *mesh = taper_mesh(mesh, f);
                    } else {
                        bad_value(e, "taper scale > 0", errors);
                    }
                } else {
                    bad_value(e, "taper factor > 0", errors);
                }
            }
            "bend" => {
                if let Some(deg) = e.value.as_number() {
                    *mesh = bend_mesh(mesh, deg);
                } else {
                    bad_value(e, "bend angle in degrees", errors);
                }
            }
            "array" => {
                if let Some(items) = e.value.as_list() {
                    if items.len() >= 2 {
                        let count = items[0].as_number().unwrap_or(1.0).round().max(1.0) as u32;
                        if let Some(v) = items[1].as_vec3() {
                            if array_count_ok(mesh, count, e, errors) {
                                *mesh = array_linear(mesh, count, Vec3::new(v[0], v[1], v[2]));
                            }
                            continue;
                        }
                    }
                }
                bad_value(e, "<count> [dx, dy, dz]", errors);
            }
            "radial_array" => {
                if let Some(items) = e.value.as_list() {
                    if items.len() >= 3 {
                        let count = items[0].as_number().unwrap_or(1.0).round().max(1.0) as u32;
                        let angle = items[1].as_number().unwrap_or(360.0);
                        if let Some(v) = items[2].as_vec3() {
                            let axis = Vec3::new(v[0], v[1], v[2]);
                            if let Some(off) = items.get(3).and_then(|x| x.as_vec3()) {
                                mesh.apply_transform(
                                    umbra_math::Mat4::from_translation(Vec3::new(
                                        off[0], off[1], off[2],
                                    )),
                                    umbra_math::Mat3::IDENTITY,
                                );
                            }
                            if array_count_ok(mesh, count, e, errors) {
                                *mesh = array_radial(mesh, count, axis, angle);
                            }
                            continue;
                        }
                    }
                }
                bad_value(
                    e,
                    "<count> <angle_deg> [ax, ay, az] (optional [ox, oy, oz])",
                    errors,
                );
            }
            "mirror" => {
                if let Some(v) = e.value.as_vec3() {
                    *mesh = mirror_mesh(mesh, Vec3::new(v[0], v[1], v[2]));
                } else if let Some(s) = e.value.as_str() {
                    let n = match s {
                        "x" | "X" => Some(Vec3::X),
                        "y" | "Y" => Some(Vec3::Y),
                        "z" | "Z" => Some(Vec3::Z),
                        _ => None,
                    };
                    if let Some(axis) = n {
                        *mesh = mirror_mesh(mesh, axis);
                    } else {
                        bad_value(e, "plane normal [nx, ny, nz] or \"x\"|\"y\"|\"z\"", errors);
                    }
                } else {
                    bad_value(e, "plane normal [nx, ny, nz] or \"x\"|\"y\"|\"z\"", errors);
                }
            }
            "weld" => {
                let tol = e.value.as_number().unwrap_or(1e-4).max(1e-7);
                *mesh = weld_vertices(mesh, tol);
            }
            "repair" => {
                if e.value.as_bool() == Some(true) {
                    *mesh = repair_mesh(mesh, 1e-4);
                }
            }
            "union" | "subtract" | "intersect" => {
                let Some(other_name) = e.value.as_str() else {
                    bad_value(e, "referenced part name", errors);
                    continue;
                };
                let Some(&(other_id, other_world)) = assets.part_transforms.get(other_name) else {
                    errors.push(
                        Diagnostic::error(
                            "SCN001",
                            format!(
                                "CSG target part '{other_name}' is not defined before '{}'",
                                stmt.name.as_deref().unwrap_or("")
                            ),
                            e.span,
                        )
                        .with_hint("define the referenced part earlier in the script"),
                    );
                    continue;
                };
                let Some(mut other) = graph.meshes.get(other_id).cloned() else {
                    continue;
                };
                let rel = inv_self * other_world;
                other.apply_transform(rel, rel.normal_matrix());
                let op = CsgOp::from_name(&e.key).unwrap_or(CsgOp::Union);
                *mesh = csg_op(mesh, &other, op);
            }
            _ => {}
        }
    }
}
