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

/// Applies `levels` (clamped to `1..=3`) of Catmull-Clark surface subdivision, preserving watertightness.
pub fn subdiv_mesh(mesh: &Mesh, levels: u32) -> Mesh {
    if mesh.indices.len() < 3 || levels == 0 {
        return mesh.clone();
    }
    let steps = levels.clamp(1, 3);

    // Build canonical welded vertex topology so split-normal boxes subdivide smoothly without seams.
    let inv = 1e5_f32;
    let mut v_map: BTreeMap<[i64; 3], usize> = BTreeMap::new();
    let mut pos: Vec<Vec3> = Vec::new();
    let mut uvs: Vec<Vec2> = Vec::new();
    let mut remap = Vec::with_capacity(mesh.positions.len());
    for (i, &p) in mesh.positions.iter().enumerate() {
        let key = [
            (p.x * inv).round() as i64,
            (p.y * inv).round() as i64,
            (p.z * inv).round() as i64,
        ];
        if let Some(&id) = v_map.get(&key) {
            remap.push(id);
        } else {
            let id = pos.len();
            pos.push(p);
            uvs.push(mesh.uvs.get(i).copied().unwrap_or(Vec2::new(0.0, 0.0)));
            v_map.insert(key, id);
            remap.push(id);
        }
    }

    let mut tris: Vec<[usize; 3]> = Vec::new();
    let mut tri_norms: Vec<Vec3> = Vec::new();
    for t in mesh.indices.as_chunks::<3>().0 {
        let a = remap[t[0] as usize];
        let b = remap[t[1] as usize];
        let c = remap[t[2] as usize];
        if a == b || b == c || c == a {
            continue;
        }
        let cross = (pos[b] - pos[a]).cross(pos[c] - pos[a]);
        let area2 = cross.length();
        if area2 < 1e-10 {
            continue;
        }
        tris.push([a, b, c]);
        tri_norms.push(cross / area2);
    }
    if tris.is_empty() {
        return mesh.clone();
    }

    // Merge coplanar triangle pairs sharing a diagonal into quads before Catmull-Clark.
    let mut dir_edge_tri: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (ti, t) in tris.iter().enumerate() {
        for k in 0..3 {
            dir_edge_tri.insert((t[k], t[(k + 1) % 3]), ti);
        }
    }
    let mut used = vec![false; tris.len()];
    let mut faces: Vec<Vec<usize>> = Vec::new();
    for ti in 0..tris.len() {
        if used[ti] {
            continue;
        }
        let t = tris[ti];
        let mut merged = false;
        for k in 0..3 {
            let u = t[k];
            let v = t[(k + 1) % 3];
            let opp0 = t[(k + 2) % 3];
            if let Some(&other) = dir_edge_tri.get(&(v, u)) {
                if other != ti && !used[other] && tri_norms[ti].dot(tri_norms[other]) > 0.999 {
                    let to = tris[other];
                    let Some(opp_pos) = to.iter().position(|&x| x != u && x != v) else {
                        continue;
                    };
                    let opp1 = to[opp_pos];
                    if opp1 == opp0 {
                        continue;
                    }
                    // Verify convex quad orientation in plane before accepting merge.
                    let quad = [opp0, u, opp1, v];
                    let n = tri_norms[ti];
                    let convex = (0..4).all(|qi| {
                        let p0 = pos[quad[qi]];
                        let p1 = pos[quad[(qi + 1) % 4]];
                        let p2 = pos[quad[(qi + 2) % 4]];
                        (p1 - p0).cross(p2 - p1).dot(n) > 1e-8
                    });
                    if convex {
                        used[ti] = true;
                        used[other] = true;
                        faces.push(quad.to_vec());
                        merged = true;
                        break;
                    }
                }
            }
        }
        if !merged {
            used[ti] = true;
            faces.push(t.to_vec());
        }
    }

    for _ in 0..steps {
        let mut face_pts = Vec::with_capacity(faces.len());
        let mut face_uvs = Vec::with_capacity(faces.len());
        let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); pos.len()];
        let mut edge_faces: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        let mut vert_edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); pos.len()];

        for (fi, f) in faces.iter().enumerate() {
            let mut sum_p = Vec3::ZERO;
            let mut sum_uv = Vec2::new(0.0, 0.0);
            let k = f.len() as f32;
            for i in 0..f.len() {
                let u = f[i];
                let v = f[(i + 1) % f.len()];
                sum_p += pos[u];
                sum_uv = Vec2::new(sum_uv.x + uvs[u].x, sum_uv.y + uvs[u].y);
                vert_faces[u].push(fi);
                let ek = if u < v { (u, v) } else { (v, u) };
                edge_faces.entry(ek).or_default().push(fi);
            }
            face_pts.push(sum_p * (1.0 / k));
            face_uvs.push(Vec2::new(sum_uv.x / k, sum_uv.y / k));
        }

        let mut next_pos = Vec::with_capacity(pos.len() + faces.len() + edge_faces.len());
        let mut next_uvs = Vec::with_capacity(next_pos.capacity());
        next_pos.resize(pos.len(), Vec3::ZERO);
        next_uvs.clone_from(&uvs);

        let face_base = pos.len();
        for i in 0..faces.len() {
            next_pos.push(face_pts[i]);
            next_uvs.push(face_uvs[i]);
        }

        let mut edge_pt_idx: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut is_boundary = vec![false; pos.len()];
        let mut boundary_mids: Vec<Vec<Vec3>> = vec![Vec::new(); pos.len()];

        for (&ek, adj) in &edge_faces {
            vert_edges[ek.0].push(ek);
            vert_edges[ek.1].push(ek);
            let mid = (pos[ek.0] + pos[ek.1]) * 0.5;
            let mid_uv = Vec2::new(
                (uvs[ek.0].x + uvs[ek.1].x) * 0.5,
                (uvs[ek.0].y + uvs[ek.1].y) * 0.5,
            );
            let ep = if adj.len() == 2 {
                (pos[ek.0] + pos[ek.1] + face_pts[adj[0]] + face_pts[adj[1]]) * 0.25
            } else {
                is_boundary[ek.0] = true;
                is_boundary[ek.1] = true;
                boundary_mids[ek.0].push(mid);
                boundary_mids[ek.1].push(mid);
                mid
            };
            let idx = next_pos.len();
            next_pos.push(ep);
            next_uvs.push(mid_uv);
            edge_pt_idx.insert(ek, idx);
        }

        for vi in 0..pos.len() {
            if is_boundary[vi] {
                let m = boundary_mids[vi].len();
                next_pos[vi] = if m == 0 {
                    pos[vi]
                } else {
                    let avg_m = boundary_mids[vi]
                        .iter()
                        .copied()
                        .fold(Vec3::ZERO, |a, b| a + b)
                        * (1.0 / m as f32);
                    pos[vi] * 0.5 + avg_m * 0.5
                };
                continue;
            }
            let n = vert_faces[vi].len();
            let ne = vert_edges[vi].len();
            if n < 3 || ne == 0 {
                next_pos[vi] = pos[vi];
                continue;
            }
            let f_avg = vert_faces[vi]
                .iter()
                .map(|&fi| face_pts[fi])
                .fold(Vec3::ZERO, |a, b| a + b)
                * (1.0 / n as f32);
            let r_avg = vert_edges[vi]
                .iter()
                .map(|&(u, v)| (pos[u] + pos[v]) * 0.5)
                .fold(Vec3::ZERO, |a, b| a + b)
                * (1.0 / ne as f32);
            next_pos[vi] = (f_avg + r_avg * 2.0 + pos[vi] * (n as f32 - 3.0)) * (1.0 / n as f32);
        }

        let mut next_faces = Vec::with_capacity(faces.len() * 4);
        for (fi, f) in faces.iter().enumerate() {
            let fp = face_base + fi;
            let k = f.len();
            for i in 0..k {
                let v = f[i];
                let vp = f[(i + k - 1) % k];
                let vn = f[(i + 1) % k];
                let ek_next = if v < vn { (v, vn) } else { (vn, v) };
                let ek_prev = if v < vp { (v, vp) } else { (vp, v) };
                next_faces.push(vec![v, edge_pt_idx[&ek_next], fp, edge_pt_idx[&ek_prev]]);
            }
        }
        pos = next_pos;
        uvs = next_uvs;
        faces = next_faces;
    }

    let mut out = Mesh {
        positions: pos,
        normals: vec![Vec3::Y; faces.len()], // overwritten by recompute_vertex_normals
        uvs,
        indices: Vec::with_capacity(faces.len() * 6),
    };
    out.normals.resize(out.positions.len(), Vec3::Y);
    for f in faces {
        if f.len() == 4 {
            let (a, b, c, d) = (f[0], f[1], f[2], f[3]);
            let d_ac = (out.positions[a] - out.positions[c]).length_squared();
            let d_bd = (out.positions[b] - out.positions[d]).length_squared();
            if d_ac <= d_bd {
                out.add_tri(a as u32, b as u32, c as u32);
                out.add_tri(a as u32, c as u32, d as u32);
            } else {
                out.add_tri(b as u32, c as u32, d as u32);
                out.add_tri(b as u32, d as u32, a as u32);
            }
        } else {
            for k in 1..f.len().saturating_sub(1) {
                out.add_tri(f[0] as u32, f[k] as u32, f[k + 1] as u32);
            }
        }
    }
    recompute_vertex_normals(&mut out);
    out
}

fn catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    ((p1 * 2.0)
        + (p2 - p0) * t
        + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2
        + (-p0 + p1 * 3.0 - p2 * 3.0 + p3) * t3)
        * 0.5
}

/// Sweeps a watertight capped circular tube of `radius` along a 3D Catmull-Rom spline through `control_pts`.
pub fn sweep_spline_tube(
    radius: f32,
    control_pts: &[Vec3],
    path_steps: u32,
    radial_segs: u32,
) -> Mesh {
    let mut pts: Vec<Vec3> = Vec::with_capacity(control_pts.len());
    for &p in control_pts {
        if pts
            .last()
            .is_none_or(|prev| (*prev - p).length_squared() > 1e-8)
        {
            pts.push(p);
        }
    }
    if pts.len() < 2 || radius <= 1e-6 {
        return Mesh::default();
    }
    let steps = path_steps.clamp(4, 128) as usize;
    let rseg = radial_segs.clamp(6, 48) as usize;

    let mut spine = Vec::with_capacity(steps + 1);
    if pts.len() == 2 {
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            spine.push(pts[0] + (pts[1] - pts[0]) * t);
        }
    } else {
        let m = pts.len();
        let segs = m - 1;
        for i in 0..=steps {
            let u = (i as f32 / steps as f32) * segs as f32;
            let seg = (u.floor() as usize).min(segs - 1);
            let lt = (u - seg as f32).clamp(0.0, 1.0);
            let p1 = pts[seg];
            let p2 = pts[seg + 1];
            let p0 = if seg == 0 {
                p1 * 2.0 - p2
            } else {
                pts[seg - 1]
            };
            let p3 = if seg + 2 >= m {
                p2 * 2.0 - p1
            } else {
                pts[seg + 2]
            };
            spine.push(catmull_rom(p0, p1, p2, p3, lt));
        }
    }

    let mut mesh = Mesh::default();
    let n_rings = spine.len();
    let mut tangents = Vec::with_capacity(n_rings);
    for i in 0..n_rings {
        let dir = if i == 0 {
            spine[1] - spine[0]
        } else if i + 1 == n_rings {
            spine[i] - spine[i - 1]
        } else {
            spine[i + 1] - spine[i - 1]
        };
        tangents.push(dir.normalize_or(Vec3::Y));
    }

    let mut normals = Vec::with_capacity(n_rings);
    let onb0 = umbra_math::Onb::from_normal(tangents[0]);
    let mut cur_n = onb0.tangent;
    normals.push(cur_n);
    for i in 1..n_rings {
        let t_prev = tangents[i - 1];
        let t_cur = tangents[i];
        let axis = t_prev.cross(t_cur);
        if axis.length_squared() > 1e-10 {
            let cos_a = t_prev.dot(t_cur).clamp(-1.0, 1.0);
            let q = Quat::from_axis_angle(axis.normalize(), cos_a.acos());
            cur_n = q.to_mat4().transform_vec(cur_n);
        }
        cur_n = (cur_n - t_cur * cur_n.dot(t_cur)).normalize_or(cur_n);
        normals.push(cur_n);
    }

    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(n_rings);
    for i in 0..n_rings {
        let t = tangents[i];
        let n = normals[i];
        let b = t.cross(n).normalize_or(Vec3::Z);
        let v_uv = i as f32 / (n_rings - 1) as f32;
        let mut ring = Vec::with_capacity(rseg);
        for s in 0..rseg {
            let ang = 2.0 * std::f32::consts::PI * (s as f32 / rseg as f32);
            let (sa, ca) = ang.sin_cos();
            let rad_dir = (n * ca + b * sa).normalize();
            let pos = spine[i] + rad_dir * radius;
            let u_uv = s as f32 / rseg as f32;
            ring.push(mesh.add_vertex(pos, rad_dir, Vec2::new(u_uv, v_uv)));
        }
        rings.push(ring);
    }

    for i in 0..(n_rings - 1) {
        for s in 0..rseg {
            let ns = (s + 1) % rseg;
            let a = rings[i][s];
            let b = rings[i][ns];
            let c = rings[i + 1][ns];
            let d = rings[i + 1][s];
            mesh.add_tri(a, b, c);
            mesh.add_tri(a, c, d);
        }
    }

    // Closed manifold start & end caps with distinct normal vertices.
    let n0 = -tangents[0];
    let c0 = mesh.add_vertex(spine[0], n0, Vec2::new(0.5, 0.0));
    let mut cap0 = Vec::with_capacity(rseg);
    for s in 0..rseg {
        let pos = mesh.positions[rings[0][s] as usize];
        cap0.push(mesh.add_vertex(pos, n0, Vec2::new(s as f32 / rseg as f32, 0.0)));
    }
    for s in 0..rseg {
        let ns = (s + 1) % rseg;
        mesh.add_tri(c0, cap0[ns], cap0[s]);
    }

    let last = n_rings - 1;
    let n1 = tangents[last];
    let c1 = mesh.add_vertex(spine[last], n1, Vec2::new(0.5, 1.0));
    let mut cap1 = Vec::with_capacity(rseg);
    for s in 0..rseg {
        let pos = mesh.positions[rings[last][s] as usize];
        cap1.push(mesh.add_vertex(pos, n1, Vec2::new(s as f32 / rseg as f32, 1.0)));
    }
    for s in 0..rseg {
        let ns = (s + 1) % rseg;
        mesh.add_tri(c1, cap1[s], cap1[ns]);
    }

    mesh
}

/// Linearly tapers X and Z coordinates from 1.0 at the mesh's base Y up to `top_scale` at its top Y.
pub fn taper_mesh(mesh: &Mesh, top_scale: f32) -> Mesh {
    let mut out = mesh.clone();
    let bounds = out.bounds();
    let span_y = bounds.max.y - bounds.min.y;
    if span_y <= 1e-5 {
        return out;
    }
    let scale_end = top_scale.clamp(0.05, 4.0);
    for p in &mut out.positions {
        let t = ((p.y - bounds.min.y) / span_y).clamp(0.0, 1.0);
        let s = 1.0 + (scale_end - 1.0) * t;
        p.x *= s;
        p.z *= s;
    }
    recompute_vertex_normals(&mut out);
    out
}

fn slice_mesh_at_y(mesh: &Mesh, y_cut: f32) -> Mesh {
    const INV_Q: f32 = 1e5;
    let quant = |p: Vec3| -> [i64; 3] {
        [
            (p.x * INV_Q).round() as i64,
            (p.y * INV_Q).round() as i64,
            (p.z * INV_Q).round() as i64,
        ]
    };
    let mut out = Mesh {
        positions: mesh.positions.clone(),
        normals: mesh.normals.clone(),
        uvs: mesh.uvs.clone(),
        indices: Vec::with_capacity(mesh.indices.len() + 32),
    };
    let mut cut_verts: BTreeMap<([i64; 3], [i64; 3]), u32> = BTreeMap::new();
    let mut edge_cut = |ia: u32, ib: u32, dst: &mut Mesh| -> u32 {
        let pa = mesh.positions[ia as usize];
        let pb = mesh.positions[ib as usize];
        let qa = quant(pa);
        let qb = quant(pb);
        let (lo_i, hi_i, key) = if qa <= qb {
            (ia as usize, ib as usize, (qa, qb))
        } else {
            (ib as usize, ia as usize, (qb, qa))
        };
        if let Some(&vid) = cut_verts.get(&key) {
            return vid;
        }
        let plo = mesh.positions[lo_i];
        let phi = mesh.positions[hi_i];
        let dy = phi.y - plo.y;
        let t = if dy.abs() > 1e-7 {
            ((y_cut - plo.y) / dy).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let p = Vec3::new(
            plo.x + (phi.x - plo.x) * t,
            y_cut,
            plo.z + (phi.z - plo.z) * t,
        );
        let n = (mesh.normals.get(lo_i).copied().unwrap_or(Vec3::Y) * (1.0 - t)
            + mesh.normals.get(hi_i).copied().unwrap_or(Vec3::Y) * t)
            .normalize_or(Vec3::Y);
        let uv0 = mesh.uvs.get(lo_i).copied().unwrap_or(Vec2::new(0.0, 0.0));
        let uv1 = mesh.uvs.get(hi_i).copied().unwrap_or(Vec2::new(0.0, 0.0));
        let uv = Vec2::new(uv0.x + (uv1.x - uv0.x) * t, uv0.y + (uv1.y - uv0.y) * t);
        let vid = dst.add_vertex(p, n, uv);
        cut_verts.insert(key, vid);
        vid
    };

    for tri in mesh.indices.as_chunks::<3>().0 {
        let v = [tri[0], tri[1], tri[2]];
        let d = [
            mesh.positions[v[0] as usize].y - y_cut,
            mesh.positions[v[1] as usize].y - y_cut,
            mesh.positions[v[2] as usize].y - y_cut,
        ];
        let eps = 1e-5;
        let pos_mask = [d[0] > eps, d[1] > eps, d[2] > eps];
        let neg_mask = [d[0] < -eps, d[1] < -eps, d[2] < -eps];
        let pos_cnt = pos_mask.iter().filter(|&&b| b).count();
        let neg_cnt = neg_mask.iter().filter(|&&b| b).count();
        if pos_cnt == 0 || neg_cnt == 0 {
            out.add_tri(v[0], v[1], v[2]);
            continue;
        }
        if pos_cnt == 1 && neg_cnt == 1 {
            // One vertex sits right on the plane; split opposite edge.
            let mid_k = (0..3).find(|&k| !pos_mask[k] && !neg_mask[k]).unwrap();
            let a = v[mid_k];
            let b = v[(mid_k + 1) % 3];
            let c = v[(mid_k + 2) % 3];
            let m = edge_cut(b, c, &mut out);
            out.add_tri(a, b, m);
            out.add_tri(a, m, c);
        } else {
            // Strictly 1 vertex on one side, 2 on the other.
            let lone_k = if pos_cnt == 1 {
                pos_mask.iter().position(|&b| b).unwrap()
            } else {
                neg_mask.iter().position(|&b| b).unwrap()
            };
            let a = v[lone_k];
            let b = v[(lone_k + 1) % 3];
            let c = v[(lone_k + 2) % 3];
            let mab = edge_cut(a, b, &mut out);
            let mac = edge_cut(a, c, &mut out);
            out.add_tri(a, mab, mac);
            out.add_tri(mab, b, c);
            out.add_tri(mab, c, mac);
        }
    }
    out
}

/// Bends a mesh smoothly around the +Z axis toward +X along its Y span, preserving ground base height.
pub fn bend_mesh(mesh: &Mesh, angle_deg: f32) -> Mesh {
    if angle_deg.abs() < 0.05 || mesh.indices.len() < 3 {
        return mesh.clone();
    }
    let bounds = mesh.bounds();
    let span_y = bounds.max.y - bounds.min.y;
    if span_y <= 1e-5 {
        return mesh.clone();
    }

    // Slice mesh horizontally so low-segment primitives curve smoothly without distorting end caps.
    let mut work = mesh.clone();
    let slices = 16usize;
    for s in 1..slices {
        let y_cut = bounds.min.y + span_y * (s as f32 / slices as f32);
        work = slice_mesh_at_y(&work, y_cut);
    }

    let theta_total = angle_deg.clamp(-180.0, 180.0).to_radians();
    let radius = span_y / theta_total;
    for p in &mut work.positions {
        let u = ((p.y - bounds.min.y) / span_y).clamp(0.0, 1.0);
        let a = u * theta_total;
        let (sa, ca) = a.sin_cos();
        let arm = radius - p.x;
        p.x = radius - arm * ca;
        p.y = bounds.min.y + arm * sa;
    }
    recompute_vertex_normals(&mut work);
    work
}

/// Generates a watertight studio photography L-cove cyclorama (floor top at `y=0`, curved cove into back wall).
pub fn cyclorama_cove(width: f32, height: f32, radius: f32) -> Mesh {
    let w = width.max(0.5);
    let h = height.max(0.5);
    let r = radius.clamp(0.1, h * 0.85);
    let thick = (h * 0.025).clamp(0.04, 0.16);
    let z_front = w * 0.45;
    let z_curve = -w * 0.15;
    let z_wall = z_curve - r;
    let arc_segs = 12usize;

    let mut prof: Vec<Vec2> = Vec::with_capacity(arc_segs * 2 + 8);
    // Inner top surface from +Z front back to cove wall top.
    prof.push(Vec2::new(z_front, 0.0));
    prof.push(Vec2::new(z_front, -thick));
    prof.push(Vec2::new(z_curve, -thick));
    let r_out = r + thick;
    for i in 1..=arc_segs {
        let a = std::f32::consts::FRAC_PI_2 * (i as f32 / arc_segs as f32);
        let z = z_curve - r_out * a.sin();
        let y = r - r_out * a.cos();
        prof.push(Vec2::new(z, y));
    }
    prof.push(Vec2::new(z_wall - thick, h));
    prof.push(Vec2::new(z_wall, h));
    for i in (0..=arc_segs).rev() {
        let a = std::f32::consts::FRAC_PI_2 * (i as f32 / arc_segs as f32);
        let z = z_curve - r * a.sin();
        let y = r - r * a.cos();
        prof.push(Vec2::new(z, y));
    }

    let mut mesh = extrude_polygon(&prof, w);
    let rot = Mat4::from_euler_xyz_deg(Vec3::new(0.0, -90.0, 0.0));
    mesh.apply_transform(rot, rot.normal_matrix());
    mesh
}
