use std::collections::{BTreeMap, BTreeSet};

use umbra_math::{Mat3, Mat4, Quat, Vec2, Vec3};

use crate::repair::weld_vertices;
use crate::Mesh;

fn polygon_signed_area_2d(pts: &[Vec2]) -> f32 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut area = 0.0f32;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        area += a.x * b.y - b.x * a.y;
    }
    area * 0.5
}

fn point_in_tri_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let c1 = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    let c2 = (c.x - b.x) * (p.y - b.y) - (c.y - b.y) * (p.x - b.x);
    let c3 = (a.x - c.x) * (p.y - c.y) - (a.y - c.y) * (p.x - c.x);
    c1 >= -1e-6 && c2 >= -1e-6 && c3 >= -1e-6
}

/// Ear-clipping triangulation of a simple CCW 2D polygon into vertex index triples.
pub fn triangulate_polygon_2d(pts: &[Vec2]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..n).collect();
    if polygon_signed_area_2d(pts) < 0.0 {
        order.reverse();
    }
    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = n * n * 2;
    while order.len() > 3 && guard > 0 {
        guard -= 1;
        let len = order.len();
        let mut clipped = false;
        for i in 0..len {
            let prev = order[(i + len - 1) % len];
            let curr = order[i];
            let next = order[(i + 1) % len];
            let a = pts[prev];
            let b = pts[curr];
            let c = pts[next];
            let cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
            if cross <= 1e-7 {
                continue;
            }
            let contains_other = order
                .iter()
                .any(|&k| k != prev && k != curr && k != next && point_in_tri_2d(pts[k], a, b, c));
            if !contains_other {
                tris.push([prev, curr, next]);
                order.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if order.len() == 3 {
        tris.push([order[0], order[1], order[2]]);
    }
    tris
}

/// Extrudes a 2D XY profile along +Z from `0` to `depth`, returning a closed manifold mesh centered in Z.
pub fn extrude_polygon(profile: &[Vec2], depth: f32) -> Mesh {
    let mut mesh = Mesh::default();
    if profile.len() < 3 || depth.abs() <= 1e-6 {
        return mesh;
    }
    let d = depth.abs();
    let hz = d * 0.5;
    let mut pts = profile.to_vec();
    if polygon_signed_area_2d(&pts) < 0.0 {
        pts.reverse();
    }
    let n = pts.len();
    let cap_tris = triangulate_polygon_2d(&pts);
    if cap_tris.is_empty() {
        return mesh;
    }

    let mut min_xy = pts[0];
    let mut max_xy = pts[0];
    for &p in &pts {
        min_xy = Vec2::new(min_xy.x.min(p.x), min_xy.y.min(p.y));
        max_xy = Vec2::new(max_xy.x.max(p.x), max_xy.y.max(p.y));
    }
    let span_x = (max_xy.x - min_xy.x).max(1e-6);
    let span_y = (max_xy.y - min_xy.y).max(1e-6);

    // Build shared positions for closed caps + sharp side edges welded cleanly at corners
    // Side strips use flat per-quad normals; caps share a single welded contour ring per cap,
    // wait: welding everything preserves exact 2-manifold edges! So share cap & side vertices cleanly.
    let mut front_idx = Vec::with_capacity(n);
    let mut back_idx = Vec::with_capacity(n);
    for &p in &pts {
        let uv = Vec2::new((p.x - min_xy.x) / span_x, (p.y - min_xy.y) / span_y);
        front_idx.push(mesh.add_vertex(Vec3::new(p.x, p.y, hz), Vec3::Z, uv));
        back_idx.push(mesh.add_vertex(Vec3::new(p.x, p.y, -hz), -Vec3::Z, uv));
    }

    for [a, b, c] in &cap_tris {
        mesh.add_tri(front_idx[*a], front_idx[*b], front_idx[*c]);
        mesh.add_tri(back_idx[*c], back_idx[*b], back_idx[*a]);
    }

    for i in 0..n {
        let j = (i + 1) % n;
        let f0 = front_idx[i];
        let f1 = front_idx[j];
        let b0 = back_idx[i];
        let b1 = back_idx[j];
        mesh.add_tri(f0, b0, b1);
        mesh.add_tri(f0, b1, f1);
    }

    recompute_vertex_normals(&mut mesh);
    mesh
}

/// Revolves a 2D `(radius, y)` profile around the +Y axis (`segments >= 3`, `angle_deg` in `(0, 360]`).
pub fn revolve_profile(profile: &[Vec2], segments: u32, angle_deg: f32) -> Mesh {
    let mut mesh = Mesh::default();
    let segs = segments.max(3) as usize;
    let angle = angle_deg.clamp(1.0, 360.0);
    let full = (angle - 360.0).abs() < 1e-3;
    if profile.len() < 2 {
        return mesh;
    }

    // Ensure profile ends cap cleanly on the axis if open and full 360 deg.
    let mut pts: Vec<Vec2> = profile
        .iter()
        .map(|p| Vec2::new(p.x.max(0.0), p.y))
        .collect();
    let already_closed = (pts.first().unwrap().x - pts.last().unwrap().x).abs() < 1e-5
        && (pts.first().unwrap().y - pts.last().unwrap().y).abs() < 1e-5;
    if full && !already_closed {
        if pts[0].x > 1e-5 {
            pts.insert(0, Vec2::new(0.0, pts[0].y));
        }
        let last_y = pts.last().unwrap().y;
        if pts.last().unwrap().x > 1e-5 {
            pts.push(Vec2::new(0.0, last_y));
        }
    }

    // Reverse if needed so outward orientation matches CCW around axis when closed.
    if pts.len() >= 3 && polygon_signed_area_2d(&pts) > 0.0 {
        pts.reverse();
    }

    let step_rad = angle.to_radians() / segs as f32;
    let ring_count = if full { segs } else { segs + 1 };
    let m = pts.len();
    let mut grid: Vec<Vec<u32>> = vec![vec![0; m]; ring_count];

    let mut pole_indices: BTreeMap<usize, u32> = BTreeMap::new();
    for (pi, &pt) in pts.iter().enumerate() {
        if pt.x <= 1e-5 {
            let idx = mesh.add_vertex(Vec3::new(0.0, pt.y, 0.0), Vec3::Y, Vec2::new(0.5, 0.5));
            pole_indices.insert(pi, idx);
        }
    }

    for (s, ring) in grid.iter_mut().enumerate().take(ring_count) {
        let theta = s as f32 * step_rad;
        let (sin_t, cos_t) = theta.sin_cos();
        let u = s as f32 / segs as f32;
        for (pi, &pt) in pts.iter().enumerate() {
            if let Some(&pole) = pole_indices.get(&pi) {
                ring[pi] = pole;
            } else {
                let p = Vec3::new(pt.x * cos_t, pt.y, pt.x * sin_t);
                let v = pi as f32 / (m - 1).max(1) as f32;
                ring[pi] = mesh.add_vertex(p, Vec3::new(cos_t, 0.0, sin_t), Vec2::new(u, v));
            }
        }
    }

    for s in 0..segs {
        let next_s = if full { (s + 1) % segs } else { s + 1 };
        for pi in 0..(m - 1) {
            let a = grid[s][pi];
            let b = grid[s][pi + 1];
            let c = grid[next_s][pi + 1];
            let d = grid[next_s][pi];
            if a != b && b != c && a != c {
                mesh.add_tri(a, c, b);
            }
            if a != c && c != d && a != d {
                mesh.add_tri(a, d, c);
            }
        }
    }

    if !full && pts.len() >= 3 {
        let cap_tris = triangulate_polygon_2d(&pts);
        for [a, b, c] in &cap_tris {
            mesh.add_tri(grid[0][*a], grid[0][*b], grid[0][*c]);
            mesh.add_tri(grid[segs][*c], grid[segs][*b], grid[segs][*a]);
        }
    }

    crate::repair::fix_winding_and_normals(&mut mesh);
    mesh
}

/// Computes smooth area-weighted vertex normals across indexed vertices.
pub fn recompute_vertex_normals(mesh: &mut Mesh) {
    let mut accum = vec![Vec3::ZERO; mesh.positions.len()];
    for tri in mesh.indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let fn_vec =
            (mesh.positions[b] - mesh.positions[a]).cross(mesh.positions[c] - mesh.positions[a]);
        accum[a] += fn_vec;
        accum[b] += fn_vec;
        accum[c] += fn_vec;
    }
    mesh.normals = accum.into_iter().map(|v| v.normalize_or(Vec3::Y)).collect();
}

/// Chamfer/inset bevels every sharp edge of a closed manifold mesh, returning a watertight solid.
pub fn bevel_mesh(input: &Mesh, amount: f32) -> Mesh {
    if amount <= 1e-5 || input.indices.len() < 12 {
        return input.clone();
    }
    let welded = weld_vertices(input, 1e-4);
    let nv = welded.positions.len();
    let nt = welded.indices.len() / 3;
    if nv < 4 || nt < 4 {
        return welded;
    }

    // Group connected coplanar triangles into polygonal faces.
    let mut tri_normals = Vec::with_capacity(nt);
    for tri in welded.indices.as_chunks::<3>().0 {
        let p0 = welded.positions[tri[0] as usize];
        let p1 = welded.positions[tri[1] as usize];
        let p2 = welded.positions[tri[2] as usize];
        tri_normals.push((p1 - p0).cross(p2 - p0).normalize_or(Vec3::Y));
    }

    let mut edge_to_tris: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (ti, tri) in welded.indices.as_chunks::<3>().0.iter().enumerate() {
        for k in 0..3 {
            let u = tri[k];
            let v = tri[(k + 1) % 3];
            let key = if u < v { (u, v) } else { (v, u) };
            edge_to_tris.entry(key).or_default().push(ti);
        }
    }

    let mut tri_face = vec![usize::MAX; nt];
    let mut faces_tris: Vec<Vec<usize>> = Vec::new();
    let mut face_normals: Vec<Vec3> = Vec::new();

    for start_t in 0..nt {
        if tri_face[start_t] != usize::MAX {
            continue;
        }
        let fid = faces_tris.len();
        let n0 = tri_normals[start_t];
        let mut queue = vec![start_t];
        let mut group = Vec::new();
        tri_face[start_t] = fid;
        let mut head = 0usize;
        while head < queue.len() {
            let ti = queue[head];
            head += 1;
            group.push(ti);
            let tri = &welded.indices[ti * 3..ti * 3 + 3];
            for k in 0..3 {
                let u = tri[k];
                let v = tri[(k + 1) % 3];
                let key = if u < v { (u, v) } else { (v, u) };
                if let Some(adj) = edge_to_tris.get(&key) {
                    for &other in adj {
                        if tri_face[other] == usize::MAX && tri_normals[other].dot(n0) > 0.999 {
                            tri_face[other] = fid;
                            queue.push(other);
                        }
                    }
                }
            }
        }
        faces_tris.push(group);
        face_normals.push(n0);
    }

    // Build boundary directed loops for each merged polygonal face.
    let mut face_loops: Vec<Vec<u32>> = Vec::with_capacity(faces_tris.len());
    let mut half_edge_to_face: BTreeMap<(u32, u32), usize> = BTreeMap::new();

    for (fid, ftris) in faces_tris.iter().enumerate() {
        let mut f_half: BTreeSet<(u32, u32)> = BTreeSet::new();
        for &ti in ftris {
            let tri = &welded.indices[ti * 3..ti * 3 + 3];
            for k in 0..3 {
                f_half.insert((tri[k], tri[(k + 1) % 3]));
            }
        }
        let mut next_map: BTreeMap<u32, u32> = BTreeMap::new();
        for &(u, v) in &f_half {
            if !f_half.contains(&(v, u)) {
                next_map.insert(u, v);
                half_edge_to_face.insert((u, v), fid);
            }
        }
        if next_map.is_empty() {
            return welded;
        }
        let start_v = *next_map.keys().min().unwrap();
        let mut loop_vs = Vec::with_capacity(next_map.len());
        let mut cur = start_v;
        let mut steps = 0usize;
        while steps <= next_map.len() {
            loop_vs.push(cur);
            if let Some(&nx) = next_map.get(&cur) {
                cur = nx;
                if cur == start_v {
                    break;
                }
            } else {
                return welded;
            }
            steps += 1;
        }
        if loop_vs.len() < 3 {
            return welded;
        }
        face_loops.push(loop_vs);
    }

    // Precompute average vertex normals and clamp bevel amount safely against shortest edges.
    let mut min_edge = f32::MAX;
    for &(u, v) in half_edge_to_face.keys() {
        min_edge =
            min_edge.min((welded.positions[u as usize] - welded.positions[v as usize]).length());
    }
    let bevel_d = amount.min(min_edge * 0.28);
    if bevel_d <= 1e-6 {
        return welded;
    }

    let mut out = Mesh::default();
    let mut corner_vid: BTreeMap<(usize, u32), u32> = BTreeMap::new();

    // Emit inset vertices & triangulate each face loop.
    for (fid, loop_vs) in face_loops.iter().enumerate() {
        let fn_vec = face_normals[fid];
        let m = loop_vs.len();
        let mut new_verts = Vec::with_capacity(m);
        for i in 0..m {
            let prev = welded.positions[loop_vs[(i + m - 1) % m] as usize];
            let curr = welded.positions[loop_vs[i] as usize];
            let next = welded.positions[loop_vs[(i + 1) % m] as usize];
            let e_in = (curr - prev).normalize_or(Vec3::X);
            let e_out = (next - curr).normalize_or(Vec3::X);
            let in1 = fn_vec.cross(e_in).normalize_or(Vec3::ZERO);
            let in2 = fn_vec.cross(e_out).normalize_or(Vec3::ZERO);
            let bisector = (in1 + in2).normalize_or(in1);
            let cos_half = bisector.dot(in1).abs().max(0.25);
            let inset_pos = curr + bisector * (bevel_d / cos_half);
            let uv = welded
                .uvs
                .get(loop_vs[i] as usize)
                .copied()
                .unwrap_or(Vec2::new(0.0, 0.0));
            let vid = out.add_vertex(inset_pos, fn_vec, uv);
            corner_vid.insert((fid, loop_vs[i]), vid);
            new_verts.push((inset_pos, vid));
        }

        // Fan or ear-clip project onto face plane for non-convex polygons.
        let (u_axis, v_axis) = {
            let t = (new_verts[1].0 - new_verts[0].0).normalize_or(Vec3::X);
            let b = fn_vec.cross(t).normalize_or(Vec3::Y);
            (t, b)
        };
        let pts_2d: Vec<Vec2> = new_verts
            .iter()
            .map(|(p, _)| {
                let rel = *p - new_verts[0].0;
                Vec2::new(rel.dot(u_axis), rel.dot(v_axis))
            })
            .collect();
        for [a, b, c] in triangulate_polygon_2d(&pts_2d) {
            out.add_tri(new_verts[a].1, new_verts[b].1, new_verts[c].1);
        }
    }

    // Emit beveled edge quads connecting adjacent faces.
    let mut visited_edges: BTreeSet<(u32, u32)> = BTreeSet::new();
    for (&(u, v), &fa) in &half_edge_to_face {
        let key = if u < v { (u, v) } else { (v, u) };
        if !visited_edges.insert(key) {
            continue;
        }
        let Some(&fb) = half_edge_to_face.get(&(v, u)) else {
            return welded;
        };
        let (Some(&a_u), Some(&a_v), Some(&b_u), Some(&b_v)) = (
            corner_vid.get(&(fa, u)),
            corner_vid.get(&(fa, v)),
            corner_vid.get(&(fb, u)),
            corner_vid.get(&(fb, v)),
        ) else {
            return welded;
        };
        out.add_tri(a_u, b_u, b_v);
        out.add_tri(a_u, b_v, a_v);
    }

    // Emit vertex corner polygon around every original vertex.
    let mut vert_faces: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for &(fid, v) in corner_vid.keys() {
        vert_faces.entry(v).or_default().push(fid);
    }
    for (v, fids) in vert_faces {
        if fids.len() < 3 {
            continue;
        }
        let v_norm = fids
            .iter()
            .fold(Vec3::ZERO, |acc, &fid| acc + face_normals[fid])
            .normalize_or(Vec3::Y);
        let center = fids
            .iter()
            .map(|&fid| out.positions[corner_vid[&(fid, v)] as usize])
            .fold(Vec3::ZERO, |a, b| a + b)
            * (1.0 / fids.len() as f32);
        let ref_t =
            (out.positions[corner_vid[&(fids[0], v)] as usize] - center).normalize_or(Vec3::X);
        let ref_b = v_norm.cross(ref_t).normalize_or(Vec3::Y);
        let mut sorted: Vec<(f32, u32)> = fids
            .iter()
            .map(|&fid| {
                let vid = corner_vid[&(fid, v)];
                let d = out.positions[vid as usize] - center;
                (d.dot(ref_b).atan2(d.dot(ref_t)), vid)
            })
            .collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        for k in 1..(sorted.len() - 1) {
            out.add_tri(sorted[0].1, sorted[k].1, sorted[k + 1].1);
        }
    }

    crate::repair::fix_winding_and_normals(&mut out);
    out
}

pub fn array_linear(mesh: &Mesh, count: u32, step: Vec3) -> Mesh {
    let n = count.clamp(1, 256);
    let mut out = Mesh::default();
    for i in 0..n {
        append_transformed(
            &mut out,
            mesh,
            Mat4::from_translation(step * i as f32),
            false,
        );
    }
    out
}

pub fn array_radial(mesh: &Mesh, count: u32, axis: Vec3, total_angle_deg: f32) -> Mesh {
    let n = count.clamp(1, 256);
    let ax = axis.normalize_or(Vec3::Y);
    let mut out = Mesh::default();
    for i in 0..n {
        let ang = if (total_angle_deg.abs() - 360.0).abs() < 1e-3 {
            total_angle_deg * (i as f32 / n as f32)
        } else if n > 1 {
            total_angle_deg * (i as f32 / (n - 1) as f32)
        } else {
            0.0
        };
        let rot = Quat::from_axis_angle(ax, ang.to_radians()).to_mat4();
        append_transformed(&mut out, mesh, rot, false);
    }
    out
}

pub fn mirror_mesh(mesh: &Mesh, plane_normal: Vec3) -> Mesh {
    let n = plane_normal.normalize_or(Vec3::X);
    let sx = 1.0 - 2.0 * n.x * n.x;
    let sy = 1.0 - 2.0 * n.y * n.y;
    let sz = 1.0 - 2.0 * n.z * n.z;
    let r01 = -2.0 * n.x * n.y;
    let r02 = -2.0 * n.x * n.z;
    let r12 = -2.0 * n.y * n.z;
    let m = Mat4 {
        m: [
            sx, r01, r02, 0.0, r01, sy, r12, 0.0, r02, r12, sz, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    };
    let mut out = Mesh::default();
    append_transformed(&mut out, mesh, m, true);
    out
}

fn append_transformed(dst: &mut Mesh, src: &Mesh, m: Mat4, flip_winding: bool) {
    let base = dst.positions.len() as u32;
    let norm_m: Mat3 = m.normal_matrix();
    for i in 0..src.positions.len() {
        let p = m.transform_point(src.positions[i]);
        let n = norm_m
            .transform_vec(src.normals.get(i).copied().unwrap_or(Vec3::Y))
            .normalize_or(Vec3::Y);
        let uv = src.uvs.get(i).copied().unwrap_or(Vec2::new(0.0, 0.0));
        dst.add_vertex(p, n, uv);
    }
    for tri in src.indices.as_chunks::<3>().0 {
        if flip_winding {
            dst.add_tri(base + tri[0], base + tri[2], base + tri[1]);
        } else {
            dst.add_tri(base + tri[0], base + tri[1], base + tri[2]);
        }
    }
}
