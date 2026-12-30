#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::path::{Component, Path};

use umbra_math::{Vec2, Vec3};
use umbra_scene::CompiledScene;

use crate::gltf::{ImportedAsset, ImportedMaterial, ImportedMesh};
use crate::IoError;

pub fn export_obj(scene: &CompiledScene, path: &str) -> Result<(), IoError> {
    let obj_path = Path::new(path);
    let mtl_name = obj_path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| format!("{s}.mtl"))
        .unwrap_or_else(|| "materials.mtl".into());
    let mtl_path = obj_path.with_file_name(&mtl_name);

    let mut mtl = String::from("# Umbra MTL\n");
    for mat in &scene.materials {
        let safe_name = sanitize_name(&mat.name);
        mtl.push_str(&format!("newmtl {safe_name}\n"));
        mtl.push_str(&format!(
            "Kd {:.6} {:.6} {:.6}\n",
            mat.base.x, mat.base.y, mat.base.z
        ));
        let rad = mat.radiance();
        if rad.max_elem() > 1e-4 {
            mtl.push_str(&format!("Ke {:.6} {:.6} {:.6}\n", rad.x, rad.y, rad.z));
        }
        mtl.push_str(&format!("Pm {:.6}\n", mat.metallic));
        mtl.push_str(&format!("Pr {:.6}\n", mat.roughness));
        mtl.push_str(&format!("d {:.6}\n\n", mat.opacity));
    }
    std::fs::write(&mtl_path, mtl)
        .map_err(|e| IoError(format!("failed to write '{}': {e}", mtl_path.display())))?;

    let mut out = format!("# Umbra OBJ\nmtllib {mtl_name}\n");
    let mut v_off = 1usize;
    let mut vt_off = 1usize;
    let mut vn_off = 1usize;

    if !scene.instances.is_empty() && !scene.meshes.is_empty() {
        let world_mats = compute_world_transforms(scene);
        for (idx, inst) in scene.instances.iter().enumerate() {
            let (Some(mesh_id), Some(mat_id)) = (inst.mesh_id, inst.material_id) else {
                continue;
            };
            let Some(mesh) = scene.meshes.get(mesh_id) else {
                continue;
            };
            if mesh.positions.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            let world = world_mats[idx];
            let norm_m = world.normal_matrix();
            let obj_name = sanitize_name(&inst.name);
            let mat_name = scene
                .materials
                .get(mat_id as usize)
                .map(|m| sanitize_name(&m.name))
                .unwrap_or_else(|| "default".into());
            out.push_str(&format!("o {obj_name}\nusemtl {mat_name}\n"));
            for &p in &mesh.positions {
                let wp = world.transform_point(p);
                out.push_str(&format!("v {:.6} {:.6} {:.6}\n", wp.x, wp.y, wp.z));
            }
            for &uv in &mesh.uvs {
                out.push_str(&format!("vt {:.6} {:.6}\n", uv.x, uv.y));
            }
            for &n in &mesh.normals {
                let wn = norm_m.transform_vec(n).normalize_or(Vec3::Y);
                out.push_str(&format!("vn {:.6} {:.6} {:.6}\n", wn.x, wn.y, wn.z));
            }
            let has_uv = mesh.uvs.len() == mesh.positions.len();
            let has_n = mesh.normals.len() == mesh.positions.len();
            for tri in mesh.indices.as_chunks::<3>().0 {
                let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                out.push('f');
                for i in [a, b, c] {
                    let vi = v_off + i;
                    match (has_uv, has_n) {
                        (true, true) => {
                            out.push_str(&format!(" {vi}/{}/{}", vt_off + i, vn_off + i));
                        }
                        (true, false) => out.push_str(&format!(" {vi}/{}", vt_off + i)),
                        (false, true) => out.push_str(&format!(" {vi}//{}", vn_off + i)),
                        (false, false) => out.push_str(&format!(" {vi}")),
                    }
                }
                out.push('\n');
            }
            v_off += mesh.positions.len();
            vt_off += mesh.uvs.len();
            vn_off += mesh.normals.len();
        }
    } else {
        for (mat_id, mat) in scene.materials.iter().enumerate() {
            let tris: Vec<_> = scene
                .triangles
                .iter()
                .filter(|t| t.material_id as usize == mat_id)
                .collect();
            if tris.is_empty() {
                continue;
            }
            let mat_name = sanitize_name(&mat.name);
            out.push_str(&format!("o {mat_name}\nusemtl {mat_name}\n"));
            for tri in tris {
                for p in [tri.v0, tri.v0 + tri.e1, tri.v0 + tri.e2] {
                    out.push_str(&format!("v {:.6} {:.6} {:.6}\n", p.x, p.y, p.z));
                }
                for uv in [tri.uv0, tri.uv1, tri.uv2] {
                    out.push_str(&format!("vt {:.6} {:.6}\n", uv.x, uv.y));
                }
                for n in [tri.n0, tri.n1, tri.n2] {
                    out.push_str(&format!("vn {:.6} {:.6} {:.6}\n", n.x, n.y, n.z));
                }
                out.push_str(&format!(
                    "f {v_off}/{vt_off}/{vn_off} {}/{}/{} {}/{}/{}\n",
                    v_off + 1,
                    vt_off + 1,
                    vn_off + 1,
                    v_off + 2,
                    vt_off + 2,
                    vn_off + 2
                ));
                v_off += 3;
                vt_off += 3;
                vn_off += 3;
            }
        }
    }

    std::fs::write(path, out).map_err(|e| IoError(format!("failed to write '{path}': {e}")))
}

fn compute_world_transforms(scene: &CompiledScene) -> Vec<umbra_math::Mat4> {
    let mut world = vec![umbra_math::Mat4::IDENTITY; scene.instances.len()];
    for (i, inst) in scene.instances.iter().enumerate() {
        let local = inst.local_trs.to_mat4();
        world[i] = match inst.parent {
            Some(p) if p < i => world[p] * local,
            _ => local,
        };
    }
    world
}

fn sanitize_name(s: &str) -> String {
    let clean: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "object".into()
    } else {
        clean
    }
}

pub fn import_obj(path: &str) -> Result<ImportedAsset, IoError> {
    let text =
        std::fs::read_to_string(path).map_err(|e| IoError(format!("cannot read '{path}': {e}")))?;
    let base_dir = Path::new(path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));

    let mut all_pos: Vec<Vec3> = Vec::new();
    let mut all_uvs: Vec<Vec2> = Vec::new();
    let mut all_norms: Vec<Vec3> = Vec::new();

    let mut materials = vec![ImportedMaterial {
        name: "default".into(),
        base: Vec3::splat(0.8),
        opacity: 1.0,
        metallic: 0.0,
        roughness: 0.5,
        emission: Vec3::ZERO,
    }];
    let mut mat_map: HashMap<String, usize> = HashMap::new();
    mat_map.insert("default".into(), 0);

    struct MeshBuilder {
        name: String,
        material: usize,
        positions: Vec<Vec3>,
        normals: Vec<Vec3>,
        uvs: Vec<Vec2>,
        indices: Vec<u32>,
        dedup: HashMap<(usize, Option<usize>, Option<usize>), u32>,
        has_all_normals: bool,
    }

    impl MeshBuilder {
        fn new(name: String, material: usize) -> Self {
            Self {
                name,
                material,
                positions: Vec::new(),
                normals: Vec::new(),
                uvs: Vec::new(),
                indices: Vec::new(),
                dedup: HashMap::new(),
                has_all_normals: true,
            }
        }
    }

    let mut builders: Vec<MeshBuilder> = Vec::new();
    let mut current_name = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("obj")
        .to_string();
    let mut current_mat = 0usize;
    let mut current_builder: Option<usize> = None;

    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(cmd) = parts.next() else {
            continue;
        };
        match cmd {
            "v" => {
                let nums = parse_floats(&mut parts, 3, line_no + 1)?;
                all_pos.push(Vec3::new(nums[0], nums[1], nums[2]));
            }
            "vt" => {
                let nums = parse_floats(&mut parts, 2, line_no + 1)?;
                all_uvs.push(Vec2::new(nums[0], nums[1]));
            }
            "vn" => {
                let nums = parse_floats(&mut parts, 3, line_no + 1)?;
                all_norms.push(Vec3::new(nums[0], nums[1], nums[2]).normalize_or(Vec3::Y));
            }
            "mtllib" => {
                let rest = line.strip_prefix("mtllib").unwrap_or("").trim();
                if !rest.is_empty() {
                    load_mtl_sandboxed(base_dir, rest, &mut materials, &mut mat_map)?;
                }
            }
            "o" | "g" => {
                let name = parts.next().unwrap_or("object").to_string();
                if current_name != name {
                    current_name = name;
                    current_builder = None;
                }
            }
            "usemtl" => {
                let name = parts.next().unwrap_or("default");
                current_mat = mat_map.get(name).copied().unwrap_or(0);
                current_builder = None;
            }
            "f" => {
                let verts: Vec<(usize, Option<usize>, Option<usize>)> = parts
                    .map(|tok| {
                        parse_face_vertex(
                            tok,
                            all_pos.len(),
                            all_uvs.len(),
                            all_norms.len(),
                            line_no + 1,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if verts.len() < 3 {
                    return Err(IoError(format!(
                        "OBJ face on line {} has fewer than 3 vertices",
                        line_no + 1
                    )));
                }
                let b_idx = match current_builder {
                    Some(i) => i,
                    None => {
                        let i = builders.len();
                        builders.push(MeshBuilder::new(current_name.clone(), current_mat));
                        current_builder = Some(i);
                        i
                    }
                };
                let b = &mut builders[b_idx];
                let mut face_indices = Vec::with_capacity(verts.len());
                for key in verts {
                    let idx = if let Some(&existing) = b.dedup.get(&key) {
                        existing
                    } else {
                        let idx = b.positions.len() as u32;
                        b.positions.push(all_pos[key.0]);
                        b.uvs.push(
                            key.1
                                .and_then(|u| all_uvs.get(u).copied())
                                .unwrap_or(Vec2::new(0.0, 0.0)),
                        );
                        if let Some(n_idx) = key.2.and_then(|n| all_norms.get(n).copied()) {
                            b.normals.push(n_idx);
                        } else {
                            b.has_all_normals = false;
                            b.normals.push(Vec3::Y);
                        }
                        b.dedup.insert(key, idx);
                        idx
                    };
                    face_indices.push(idx);
                }
                for i in 1..(face_indices.len() - 1) {
                    b.indices.extend_from_slice(&[
                        face_indices[0],
                        face_indices[i],
                        face_indices[i + 1],
                    ]);
                }
            }
            _ => {}
        }
    }

    let mut meshes = Vec::new();
    for b in builders {
        if b.indices.is_empty() {
            continue;
        }
        let normals = if b.has_all_normals && b.normals.len() == b.positions.len() {
            b.normals
        } else {
            compute_normals(&b.positions, &b.indices)
        };
        meshes.push(ImportedMesh {
            name: b.name,
            positions: b.positions,
            normals,
            uvs: b.uvs,
            indices: b.indices,
            material: b.material,
        });
    }

    Ok(ImportedAsset {
        meshes,
        materials,
        lights: Vec::new(),
    })
}

fn load_mtl_sandboxed(
    base_dir: &Path,
    rel_str: &str,
    materials: &mut Vec<ImportedMaterial>,
    mat_map: &mut HashMap<String, usize>,
) -> Result<(), IoError> {
    let rel = Path::new(rel_str);
    if rel.is_absolute()
        || rel.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(IoError(format!(
            "unsafe OBJ mtllib path '{rel_str}' escapes scene directory"
        )));
    }
    let canon_base = std::fs::canonicalize(base_dir)
        .map_err(|e| IoError(format!("cannot resolve base directory: {e}")))?;
    let candidate = canon_base.join(rel);
    if !candidate.exists() {
        return Ok(());
    }
    let canon_mtl = std::fs::canonicalize(&candidate)
        .map_err(|e| IoError(format!("cannot read mtllib '{rel_str}': {e}")))?;
    if !canon_mtl.starts_with(&canon_base) {
        return Err(IoError(format!(
            "unsafe OBJ mtllib path '{rel_str}' escapes scene directory"
        )));
    }
    let text = std::fs::read_to_string(&canon_mtl)
        .map_err(|e| IoError(format!("cannot read mtllib '{rel_str}': {e}")))?;

    let mut cur: Option<usize> = None;
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(cmd) = parts.next() else {
            continue;
        };
        if cmd == "newmtl" {
            let name = parts.next().unwrap_or("material").to_string();
            let idx = materials.len();
            materials.push(ImportedMaterial {
                name: name.clone(),
                base: Vec3::splat(0.8),
                opacity: 1.0,
                metallic: 0.0,
                roughness: 0.5,
                emission: Vec3::ZERO,
            });
            mat_map.insert(name, idx);
            cur = Some(idx);
            continue;
        }
        let Some(idx) = cur else {
            continue;
        };
        let mat = &mut materials[idx];
        match cmd {
            "Kd" => {
                if let Ok(v) = parse_floats(&mut parts, 3, 0) {
                    mat.base = Vec3::new(v[0], v[1], v[2]).max(Vec3::ZERO);
                }
            }
            "Ke" => {
                if let Ok(v) = parse_floats(&mut parts, 3, 0) {
                    mat.emission = Vec3::new(v[0], v[1], v[2]).max(Vec3::ZERO);
                }
            }
            "Pr" => {
                if let Some(Ok(r)) = parts.next().map(|s| s.parse::<f32>()) {
                    mat.roughness = r.clamp(0.0, 1.0);
                }
            }
            "Pm" => {
                if let Some(Ok(m)) = parts.next().map(|s| s.parse::<f32>()) {
                    mat.metallic = m.clamp(0.0, 1.0);
                }
            }
            "Ns" => {
                if let Some(Ok(ns)) = parts.next().map(|s| s.parse::<f32>()) {
                    mat.roughness = (2.0 / (ns.max(0.0) + 2.0)).sqrt().clamp(0.05, 1.0);
                }
            }
            "d" => {
                if let Some(Ok(d)) = parts.next().map(|s| s.parse::<f32>()) {
                    mat.opacity = d.clamp(0.0, 1.0);
                }
            }
            "Tr" => {
                if let Some(Ok(tr)) = parts.next().map(|s| s.parse::<f32>()) {
                    mat.opacity = (1.0 - tr).clamp(0.0, 1.0);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_floats<'a>(
    parts: &mut impl Iterator<Item = &'a str>,
    count: usize,
    line_no: usize,
) -> Result<Vec<f32>, IoError> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let s = parts
            .next()
            .ok_or_else(|| IoError(format!("OBJ missing number on line {line_no}")))?;
        let v: f32 = s
            .parse()
            .map_err(|_| IoError(format!("OBJ invalid float '{s}' on line {line_no}")))?;
        if !v.is_finite() {
            return Err(IoError(format!("OBJ non-finite float on line {line_no}")));
        }
        out.push(v);
    }
    Ok(out)
}

fn parse_face_vertex(
    tok: &str,
    pos_len: usize,
    uv_len: usize,
    norm_len: usize,
    line_no: usize,
) -> Result<(usize, Option<usize>, Option<usize>), IoError> {
    let segs: Vec<&str> = tok.split('/').collect();
    let v = resolve_obj_index(segs[0], pos_len, line_no)?;
    let vt = if segs.len() > 1 && !segs[1].is_empty() {
        Some(resolve_obj_index(segs[1], uv_len, line_no)?)
    } else {
        None
    };
    let vn = if segs.len() > 2 && !segs[2].is_empty() {
        Some(resolve_obj_index(segs[2], norm_len, line_no)?)
    } else {
        None
    };
    Ok((v, vt, vn))
}

fn resolve_obj_index(s: &str, len: usize, line_no: usize) -> Result<usize, IoError> {
    let idx: isize = s
        .parse()
        .map_err(|_| IoError(format!("OBJ invalid index '{s}' on line {line_no}")))?;
    let resolved = if idx > 0 {
        (idx - 1) as usize
    } else if idx < 0 {
        let off = (-idx) as usize;
        if off > len {
            return Err(IoError(format!(
                "OBJ negative index {idx} out of range on line {line_no}"
            )));
        }
        len - off
    } else {
        return Err(IoError(format!("OBJ index 0 is invalid on line {line_no}")));
    };
    if resolved >= len {
        return Err(IoError(format!(
            "OBJ index {idx} out of range (len {len}) on line {line_no}"
        )));
    }
    Ok(resolved)
}

fn compute_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            continue;
        }
        let n = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        normals[a] += n;
        normals[b] += n;
        normals[c] += n;
    }
    normals.iter().map(|&n| n.normalize_or(Vec3::Y)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obj_export_and_import_roundtrip_with_mtl_and_uvs() {
        let src = r#"
            camera main { pos [0, 1, 4]; target [0, 0.5, 0]; }
            material brass { base [0.9, 0.7, 0.25]; metallic 1.0; roughness 0.2; }
            part "cube" { mesh box 1 1 1; material brass; pos [0, 0.5, 0]; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = umbra_scene::build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let compiled = umbra_scene::compile(&graph).unwrap();

        let dir = std::env::temp_dir().join("umbra_obj_roundtrip");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cube.obj");
        export_obj(&compiled, path.to_str().unwrap()).unwrap();
        assert!(dir.join("cube.mtl").exists());

        let imported = import_obj(path.to_str().unwrap()).unwrap();
        assert_eq!(imported.meshes.len(), 1);
        assert_eq!(imported.meshes[0].indices.len() / 3, 12);
        assert!(imported.meshes[0].uvs.iter().any(|uv| uv.x > 0.5));
        assert!(imported
            .materials
            .iter()
            .any(|m| m.name == "brass" && (m.metallic - 1.0).abs() < 1e-4));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn obj_supports_quads_negative_indices_and_rejects_mtl_traversal() {
        let dir = std::env::temp_dir().join("umbra_obj_quad");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let obj = dir.join("quad.obj");
        std::fs::write(&obj, "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1\n").unwrap();
        let imported = import_obj(obj.to_str().unwrap()).unwrap();
        assert_eq!(imported.meshes.len(), 1);
        assert_eq!(imported.meshes[0].indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(imported.meshes[0].normals[0], Vec3::Z);

        let bad = dir.join("bad.obj");
        std::fs::write(
            &bad,
            "mtllib ../secret.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        )
        .unwrap();
        let err = import_obj(bad.to_str().unwrap()).unwrap_err();
        assert!(err.0.contains("unsafe OBJ mtllib path"));

        let oob = dir.join("oob.obj");
        std::fs::write(&oob, "v 0 0 0\nv 1 0 0\nf 1 2 99\n").unwrap();
        assert!(
            import_obj(oob.to_str().unwrap()).is_err(),
            "OBJ with out-of-range face index must fail"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
