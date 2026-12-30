use std::collections::{BTreeMap, BTreeSet};

use umbra_dsl::{Diagnostic, Severity, Span};
use umbra_math::{Aabb, Ray, Vec2, Vec3};

use crate::modeling::recompute_vertex_normals;
use crate::{validate_mesh, Bvh, Mesh, Triangle};

/// Merges vertices within `tolerance`, dropping collapsed degenerate triangles.
pub fn weld_vertices(mesh: &Mesh, tolerance: f32) -> Mesh {
    let tol = tolerance.max(1e-7);
    let inv = 1.0 / tol;
    let mut map: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut remap = Vec::with_capacity(mesh.positions.len());
    let mut out = Mesh::default();

    for (i, &p) in mesh.positions.iter().enumerate() {
        let key = (
            (p.x * inv).round() as i64,
            (p.y * inv).round() as i64,
            (p.z * inv).round() as i64,
        );
        if let Some(&id) = map.get(&key) {
            remap.push(id);
        } else {
            let n = mesh.normals.get(i).copied().unwrap_or(Vec3::Y);
            let uv = mesh.uvs.get(i).copied().unwrap_or(Vec2::new(0.0, 0.0));
            let id = out.add_vertex(p, n, uv);
            map.insert(key, id);
            remap.push(id);
        }
    }

    let mut seen_tris: BTreeSet<[u32; 3]> = BTreeSet::new();
    for tri in mesh.indices.as_chunks::<3>().0 {
        let a = remap[tri[0] as usize];
        let b = remap[tri[1] as usize];
        let c = remap[tri[2] as usize];
        if a == b || b == c || c == a {
            continue;
        }
        let area = 0.5
            * (out.positions[b as usize] - out.positions[a as usize])
                .cross(out.positions[c as usize] - out.positions[a as usize])
                .length();
        if area < 1e-11 {
            continue;
        }
        let mut canon = [a, b, c];
        canon.sort_unstable();
        if seen_tris.insert(canon) {
            out.indices.extend_from_slice(&[a, b, c]);
        }
    }

    recompute_vertex_normals(&mut out);
    out
}

pub fn signed_volume(mesh: &Mesh) -> f32 {
    let mut vol = 0.0f32;
    for tri in mesh.indices.as_chunks::<3>().0 {
        let a = mesh.positions[tri[0] as usize];
        let b = mesh.positions[tri[1] as usize];
        let c = mesh.positions[tri[2] as usize];
        vol += a.dot(b.cross(c)) / 6.0;
    }
    vol
}

/// Repairs a mesh by welding vertices, harmonizing connected shell winding, and enforcing outward orientation.
pub fn repair_mesh(mesh: &Mesh, weld_tol: f32) -> Mesh {
    let mut out = weld_vertices(mesh, weld_tol);
    fix_winding_and_normals(&mut out);
    out
}

/// Harmonizes triangle winding consistently across shared edges and flips inside-out closed shells.
pub fn fix_winding_and_normals(mesh: &mut Mesh) {
    let nt = mesh.indices.len() / 3;
    if nt == 0 {
        return;
    }
    let mut edge_to_tris: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (ti, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
        for k in 0..3 {
            let u = tri[k];
            let v = tri[(k + 1) % 3];
            let key = if u < v { (u, v) } else { (v, u) };
            edge_to_tris.entry(key).or_default().push(ti);
        }
    }

    let mut visited = vec![false; nt];
    for start in 0..nt {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut queue = vec![start];
        let mut head = 0usize;
        while head < queue.len() {
            let ti = queue[head];
            head += 1;
            let tri = [
                mesh.indices[ti * 3],
                mesh.indices[ti * 3 + 1],
                mesh.indices[ti * 3 + 2],
            ];
            for k in 0..3 {
                let u = tri[k];
                let v = tri[(k + 1) % 3];
                let key = if u < v { (u, v) } else { (v, u) };
                let Some(adj) = edge_to_tris.get(&key) else {
                    continue;
                };
                if adj.len() != 2 {
                    continue;
                }
                let other = if adj[0] == ti { adj[1] } else { adj[0] };
                if visited[other] {
                    continue;
                }
                let o = [
                    mesh.indices[other * 3],
                    mesh.indices[other * 3 + 1],
                    mesh.indices[other * 3 + 2],
                ];
                // Adjacent coherently oriented faces traverse shared edge in opposite directions (v -> u).
                let same_dir = (0..3).any(|m| o[m] == u && o[(m + 1) % 3] == v);
                if same_dir {
                    mesh.indices.swap(other * 3 + 1, other * 3 + 2);
                }
                visited[other] = true;
                queue.push(other);
            }
        }
    }

    if signed_volume(mesh) < -1e-6 {
        for tri in mesh.indices.as_chunks_mut::<3>().0 {
            tri.swap(1, 2);
        }
    }
    recompute_vertex_normals(mesh);
}

/// Extended validation: manifoldness, optional self-intersection check, signed volume orientation,
/// and optional minimum wall thickness (printability check).
pub fn validate_mesh_extended(
    mesh: &Mesh,
    name: &str,
    span: Span,
    require_manifold: bool,
    check_self_intersection: bool,
    min_wall_thickness: Option<f32>,
) -> Vec<Diagnostic> {
    let mut diags = validate_mesh(mesh, name, span, require_manifold);
    if mesh.indices.len() < 3 {
        return diags;
    }

    if require_manifold && signed_volume(mesh) < -1e-5 {
        diags.push(
            Diagnostic::error(
                "GEO010",
                format!("part '{name}' has negative signed volume (inverted normals)"),
                span,
            )
            .with_hint("run mesh repair or fix face winding"),
        );
    }

    if !check_self_intersection && min_wall_thickness.is_none() {
        return diags;
    }

    let tris: Vec<Triangle> = mesh
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| {
            let p0 = mesh.positions[c[0] as usize];
            let p1 = mesh.positions[c[1] as usize];
            let p2 = mesh.positions[c[2] as usize];
            let e1 = p1 - p0;
            let e2 = p2 - p0;
            Triangle {
                v0: p0,
                e1,
                e2,
                n0: Vec3::Y,
                n1: Vec3::Y,
                n2: Vec3::Y,
                uv0: Vec2::new(0.0, 0.0),
                uv1: Vec2::new(0.0, 0.0),
                uv2: Vec2::new(0.0, 0.0),
                material_id: 0,
                area: 0.5 * e1.cross(e2).length(),
                emissive: false,
            }
        })
        .collect();
    let bvh = Bvh::build(&tris);

    if check_self_intersection && tris.len() <= 20_000 {
        let mut tri_aabbs = Vec::with_capacity(tris.len());
        for c in mesh.indices.as_chunks::<3>().0 {
            let p0 = mesh.positions[c[0] as usize];
            let p1 = mesh.positions[c[1] as usize];
            let p2 = mesh.positions[c[2] as usize];
            tri_aabbs.push(Aabb::from_point(p0).expand_point(p1).expand_point(p2));
        }
        'outer: for i in 0..tris.len() {
            let ci = &mesh.indices[i * 3..i * 3 + 3];
            let vi = [ci[0], ci[1], ci[2]];
            for j in (i + 1)..tris.len() {
                if !aabb_overlap(tri_aabbs[i], tri_aabbs[j]) {
                    continue;
                }
                let cj = &mesh.indices[j * 3..j * 3 + 3];
                if vi.iter().any(|v| cj.contains(v)) {
                    continue;
                }
                if tri_tri_intersect(
                    mesh.positions[ci[0] as usize],
                    mesh.positions[ci[1] as usize],
                    mesh.positions[ci[2] as usize],
                    &tris[j],
                ) {
                    diags.push(
                        Diagnostic::error(
                            "GEO009",
                            format!("part '{name}' has self-intersecting faces ({i} vs {j})"),
                            span,
                        )
                        .with_hint("separate overlapping geometry or run CSG union"),
                    );
                    break 'outer;
                }
            }
        }
    }

    if let Some(min_wall) = min_wall_thickness {
        if min_wall > 0.0 {
            let mut min_found = f32::MAX;
            for tri in &tris {
                if tri.area < 1e-10 {
                    continue;
                }
                let fn_vec = tri.e1.cross(tri.e2).normalize_or(Vec3::Y);
                let centroid = tri.v0 + (tri.e1 + tri.e2) * (1.0 / 3.0);
                let ray = Ray::new(centroid - fn_vec * 1e-4, -fn_vec);
                if let Some(hit) = bvh.intersect(&tris, ray, min_wall * 2.0) {
                    min_found = min_found.min(hit.t);
                }
            }
            if min_found < min_wall {
                diags.push(Diagnostic {
                    code: "GEO011",
                    severity: Severity::Warning,
                    message: format!(
                        "part '{name}' minimum wall thickness {min_found:.4} is below target {min_wall:.4}"
                    ),
                    span,
                    hint: Some("increase feature thickness for printability".into()),
                });
            }
        }
    }

    diags
}

fn aabb_overlap(a: Aabb, b: Aabb) -> bool {
    a.min.x <= b.max.x
        && a.max.x >= b.min.x
        && a.min.y <= b.max.y
        && a.max.y >= b.min.y
        && a.min.z <= b.max.z
        && a.max.z >= b.min.z
}

/// Exact edge-vs-triangle intersection predicate used for self-intersection and collision checks.
pub fn triangles_intersect(a: &Triangle, b: &Triangle) -> bool {
    tri_tri_intersect(a.v0, a.v0 + a.e1, a.v0 + a.e2, b)
}

fn tri_tri_intersect(p0: Vec3, p1: Vec3, p2: Vec3, other: &Triangle) -> bool {
    let edges = [(p0, p1), (p1, p2), (p2, p0)];
    for (a, b) in edges {
        let dir = b - a;
        let len = dir.length();
        if len < 1e-8 {
            continue;
        }
        if let Some((t, _, _)) = other.intersect(Ray::new(a, dir / len), len - 1e-4) {
            if t > 1e-4 {
                return true;
            }
        }
    }
    let q0 = other.v0;
    let q1 = other.v0 + other.e1;
    let q2 = other.v0 + other.e2;
    let tri_a = Triangle {
        v0: p0,
        e1: p1 - p0,
        e2: p2 - p0,
        n0: Vec3::Y,
        n1: Vec3::Y,
        n2: Vec3::Y,
        uv0: Vec2::new(0.0, 0.0),
        uv1: Vec2::new(0.0, 0.0),
        uv2: Vec2::new(0.0, 0.0),
        material_id: 0,
        area: 1.0,
        emissive: false,
    };
    for (a, b) in [(q0, q1), (q1, q2), (q2, q0)] {
        let dir = b - a;
        let len = dir.length();
        if len < 1e-8 {
            continue;
        }
        if let Some((t, _, _)) = tri_a.intersect(Ray::new(a, dir / len), len - 1e-4) {
            if t > 1e-4 {
                return true;
            }
        }
    }
    false
}
