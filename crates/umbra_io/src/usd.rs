#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt::Write as _;

use umbra_math::{Mat4, Vec2, Vec3};
use umbra_scene::{CompiledScene, LightKind};

use crate::gltf::{ImportedAsset, ImportedMaterial, ImportedMesh};
use crate::IoError;

const USDC_MAGIC: &[u8; 8] = b"UMBRUSDC";

/// Exports the compiled scene as Universal Scene Description ASCII (`.usda`).
pub fn export_usda(scene: &CompiledScene, path: &str) -> Result<(), IoError> {
    let mut out = String::with_capacity(4096);
    out.push_str(
        r#"#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World"
{
    def Scope "Materials"
    {
"#,
    );

    for (idx, mat) in scene.materials.iter().enumerate() {
        let mname = sanitize_ident(&mat.name, idx);
        let em = mat.radiance();
        let _ = writeln!(
            out,
            r#"        def Material "{mname}"
        {{
            token outputs:surface.connect = </World/Materials/{mname}/PreviewSurface.outputs:surface>
            def Shader "PreviewSurface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = ({:.5}, {:.5}, {:.5})
                color3f inputs:emissiveColor = ({:.5}, {:.5}, {:.5})
                float inputs:metallic = {:.5}
                float inputs:roughness = {:.5}
                float inputs:opacity = {:.5}
                float inputs:ior = {:.5}
                token outputs:surface
            }}
        }}"#,
            mat.base.x,
            mat.base.y,
            mat.base.z,
            em.x,
            em.y,
            em.z,
            mat.metallic,
            mat.roughness,
            mat.opacity,
            mat.ior
        );
    }
    out.push_str("    }\n\n");

    let world_mats = compute_world_mats(scene);
    let mut emitted_any = false;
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
        emitted_any = true;
        let world = world_mats[idx];
        let norm_m = world.normal_matrix();
        let pname = sanitize_ident(&inst.name, idx);
        let mname = scene
            .materials
            .get(mat_id as usize)
            .map(|m| sanitize_ident(&m.name, mat_id as usize))
            .unwrap_or_else(|| "default_0".into());

        let _ = writeln!(
            out,
            r#"    def Mesh "{pname}" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )"#
        );
        out.push_str("    {\n");
        out.push_str("        rel material:binding = </World/Materials/");
        out.push_str(&mname);
        out.push_str(">\n");
        out.push_str("        int[] faceVertexCounts = [");
        let ntris = mesh.indices.len() / 3;
        for t in 0..ntris {
            if t > 0 {
                out.push_str(", ");
            }
            out.push('3');
        }
        out.push_str("]\n");

        out.push_str("        int[] faceVertexIndices = [");
        for (i, &vi) in mesh.indices.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{vi}");
        }
        out.push_str("]\n");

        out.push_str("        point3f[] points = [");
        for (i, &p) in mesh.positions.iter().enumerate() {
            let wp = world.transform_point(p);
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "({:.5}, {:.5}, {:.5})", wp.x, wp.y, wp.z);
        }
        out.push_str("]\n");

        if mesh.normals.len() == mesh.positions.len() {
            out.push_str("        normal3f[] normals = [");
            for (i, &n) in mesh.normals.iter().enumerate() {
                let wn = norm_m.transform_vec(n).normalize_or(Vec3::Y);
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "({:.5}, {:.5}, {:.5})", wn.x, wn.y, wn.z);
            }
            out.push_str("]\n");
        }

        if mesh.uvs.len() == mesh.positions.len() {
            out.push_str("        texCoord2f[] primvars:st = [");
            for (i, &uv) in mesh.uvs.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "({:.5}, {:.5})", uv.x, uv.y);
            }
            out.push_str("]\n");
        }
        out.push_str("    }\n");
    }

    if !emitted_any && !scene.triangles.is_empty() {
        out.push_str("    def Mesh \"SceneMesh\"\n    {\n");
        out.push_str("        int[] faceVertexCounts = [");
        for i in 0..scene.triangles.len() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push('3');
        }
        out.push_str("]\n        int[] faceVertexIndices = [");
        for i in 0..(scene.triangles.len() * 3) {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{i}");
        }
        out.push_str("]\n        point3f[] points = [");
        for (i, t) in scene.triangles.iter().enumerate() {
            let p0 = t.v0;
            let p1 = t.v0 + t.e1;
            let p2 = t.v0 + t.e2;
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(
                out,
                "({:.5}, {:.5}, {:.5}), ({:.5}, {:.5}, {:.5}), ({:.5}, {:.5}, {:.5})",
                p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z
            );
        }
        out.push_str("]\n    }\n");
    }

    let cam = &scene.camera;
    let focal = 24.0 / (2.0 * (cam.fov_y.to_radians() * 0.5).tan()).max(1e-4);
    let _ = writeln!(
        out,
        r#"    def Camera "MainCamera"
    {{
        float focalLength = {:.4}
        float3 xformOp:translate = ({:.5}, {:.5}, {:.5})
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}"#,
        focal, cam.pos.x, cam.pos.y, cam.pos.z
    );

    for (li, lt) in scene.lights.iter().enumerate() {
        let lname = sanitize_ident(&lt.name, li);
        match lt.kind {
            LightKind::Directional { .. } => {
                let _ = writeln!(
                    out,
                    r#"    def DistantLight "{lname}"
    {{
        color3f inputs:color = ({:.5}, {:.5}, {:.5})
        float inputs:intensity = {:.4}
    }}"#,
                    lt.color.x, lt.color.y, lt.color.z, lt.power
                );
            }
            LightKind::Point { radius } => {
                let _ = writeln!(
                    out,
                    r#"    def SphereLight "{lname}"
    {{
        color3f inputs:color = ({:.5}, {:.5}, {:.5})
        float inputs:intensity = {:.4}
        float inputs:radius = {:.4}
        float3 xformOp:translate = ({:.5}, {:.5}, {:.5})
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}"#,
                    lt.color.x,
                    lt.color.y,
                    lt.color.z,
                    lt.power,
                    radius,
                    lt.position.x,
                    lt.position.y,
                    lt.position.z
                );
            }
            LightKind::Area { .. } => {
                let _ = writeln!(
                    out,
                    r#"    def RectLight "{lname}"
    {{
        color3f inputs:color = ({:.5}, {:.5}, {:.5})
        float inputs:intensity = {:.4}
        float3 xformOp:translate = ({:.5}, {:.5}, {:.5})
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}"#,
                    lt.color.x,
                    lt.color.y,
                    lt.color.z,
                    lt.power,
                    lt.position.x,
                    lt.position.y,
                    lt.position.z
                );
            }
        }
    }

    out.push_str("}\n");
    std::fs::write(path, out).map_err(|e| IoError(format!("failed to write USDA '{path}': {e}")))
}

/// Exports the compiled scene into an Umbra-specific compact binary container (`.usdc`, `UMBRUSDC` format — not OpenUSD Crate).
pub fn export_usdc(scene: &CompiledScene, path: &str) -> Result<(), IoError> {
    let mut out = Vec::new();
    out.extend_from_slice(USDC_MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes());

    out.extend_from_slice(&(scene.materials.len() as u32).to_le_bytes());
    for mat in &scene.materials {
        write_str(&mut out, &mat.name);
        write_vec3(&mut out, mat.base);
        out.extend_from_slice(&mat.opacity.to_le_bytes());
        out.extend_from_slice(&mat.metallic.to_le_bytes());
        out.extend_from_slice(&mat.roughness.to_le_bytes());
        write_vec3(&mut out, mat.radiance());
    }

    let world_mats = compute_world_mats(scene);
    let mut mesh_entries = Vec::new();
    for (idx, inst) in scene.instances.iter().enumerate() {
        let (Some(mesh_id), Some(mat_id)) = (inst.mesh_id, inst.material_id) else {
            continue;
        };
        if let Some(m) = scene.meshes.get(mesh_id) {
            if !m.positions.is_empty() && !m.indices.is_empty() {
                mesh_entries.push((&inst.name, world_mats[idx], m, mat_id));
            }
        }
    }

    out.extend_from_slice(&(mesh_entries.len() as u32).to_le_bytes());
    for (name, world, m, mat_id) in mesh_entries {
        write_str(&mut out, name);
        out.extend_from_slice(&mat_id.to_le_bytes());
        out.extend_from_slice(&(m.positions.len() as u32).to_le_bytes());
        out.extend_from_slice(&(m.indices.len() as u32).to_le_bytes());
        let norm_m = world.normal_matrix();
        for (i, &p) in m.positions.iter().enumerate() {
            write_vec3(&mut out, world.transform_point(p));
            let n = m
                .normals
                .get(i)
                .map(|&v| norm_m.transform_vec(v).normalize_or(Vec3::Y))
                .unwrap_or(Vec3::Y);
            write_vec3(&mut out, n);
            let uv = m.uvs.get(i).copied().unwrap_or(Vec2::new(0.0, 0.0));
            out.extend_from_slice(&uv.x.to_le_bytes());
            out.extend_from_slice(&uv.y.to_le_bytes());
        }
        for &idx in &m.indices {
            out.extend_from_slice(&idx.to_le_bytes());
        }
    }

    std::fs::write(path, &out).map_err(|e| IoError(format!("failed to write USDC '{path}': {e}")))
}

/// Imports either `.usda` ASCII USD or Umbra `.usdc` binary USD.
pub fn import_usd(path: &str) -> Result<ImportedAsset, IoError> {
    let bytes =
        std::fs::read(path).map_err(|e| IoError(format!("cannot read USD '{path}': {e}")))?;
    if bytes.starts_with(USDC_MAGIC) {
        return parse_usdc(&bytes);
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| IoError("USD file is not valid UTF-8 USDA or binary USDC".into()))?;
    parse_usda(text)
}

fn parse_usdc(bytes: &[u8]) -> Result<ImportedAsset, IoError> {
    let mut cur = 8usize;
    let ver = read_u32(bytes, &mut cur)?;
    if ver != 1 {
        return Err(IoError(format!("unsupported USDC version {ver}")));
    }
    let mat_count = read_u32(bytes, &mut cur)? as usize;
    let mut materials = Vec::with_capacity(mat_count);
    for _ in 0..mat_count {
        let name = read_str(bytes, &mut cur)?;
        let base = read_vec3(bytes, &mut cur)?;
        let opacity = read_f32(bytes, &mut cur)?;
        let metallic = read_f32(bytes, &mut cur)?;
        let roughness = read_f32(bytes, &mut cur)?;
        let emission = read_vec3(bytes, &mut cur)?;
        materials.push(ImportedMaterial {
            name,
            base,
            opacity,
            metallic,
            roughness,
            emission,
        });
    }
    if materials.is_empty() {
        materials.push(default_mat());
    }
    let mesh_count = read_u32(bytes, &mut cur)? as usize;
    let mut meshes = Vec::with_capacity(mesh_count);
    for _ in 0..mesh_count {
        let name = read_str(bytes, &mut cur)?;
        let mat = (read_u32(bytes, &mut cur)? as usize).min(materials.len() - 1);
        let nv = read_u32(bytes, &mut cur)? as usize;
        let ni = read_u32(bytes, &mut cur)? as usize;
        let mut positions = Vec::with_capacity(nv);
        let mut normals = Vec::with_capacity(nv);
        let mut uvs = Vec::with_capacity(nv);
        for _ in 0..nv {
            positions.push(read_vec3(bytes, &mut cur)?);
            normals.push(read_vec3(bytes, &mut cur)?);
            let u = read_f32(bytes, &mut cur)?;
            let v = read_f32(bytes, &mut cur)?;
            uvs.push(Vec2::new(u, v));
        }
        let mut indices = Vec::with_capacity(ni);
        for _ in 0..ni {
            indices.push(read_u32(bytes, &mut cur)?);
        }
        meshes.push(ImportedMesh {
            name,
            positions,
            normals,
            uvs,
            indices,
            material: mat,
        });
    }
    Ok(ImportedAsset { meshes, materials })
}

fn parse_usda(text: &str) -> Result<ImportedAsset, IoError> {
    if !text.trim_start().starts_with("#usda") {
        return Err(IoError("missing #usda header".into()));
    }
    let mut materials = Vec::new();
    let mut mat_map: HashMap<String, usize> = HashMap::new();
    let mut meshes = Vec::new();

    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.starts_with("def Material \"") {
            let mname = extract_quoted(trimmed).unwrap_or("mat").to_string();
            let block = collect_brace_block(&lines, &mut i);
            let mut mat = ImportedMaterial {
                name: mname.clone(),
                base: Vec3::splat(0.8),
                opacity: 1.0,
                metallic: 0.0,
                roughness: 0.5,
                emission: Vec3::ZERO,
            };
            for bl in &block {
                let bt = bl.trim();
                if let Some(v) = after_eq(bt, "inputs:diffuseColor") {
                    if let Some(c) = parse_tuple3(v) {
                        mat.base = c;
                    }
                } else if let Some(v) = after_eq(bt, "inputs:emissiveColor") {
                    if let Some(c) = parse_tuple3(v) {
                        mat.emission = c;
                    }
                } else if let Some(v) = after_eq(bt, "inputs:metallic") {
                    if let Ok(x) = v.trim().parse::<f32>() {
                        mat.metallic = x.clamp(0.0, 1.0);
                    }
                } else if let Some(v) = after_eq(bt, "inputs:roughness") {
                    if let Ok(x) = v.trim().parse::<f32>() {
                        mat.roughness = x.clamp(0.04, 1.0);
                    }
                } else if let Some(v) = after_eq(bt, "inputs:opacity") {
                    if let Ok(x) = v.trim().parse::<f32>() {
                        mat.opacity = x.clamp(0.0, 1.0);
                    }
                }
            }
            let idx = materials.len();
            mat_map.insert(mname, idx);
            materials.push(mat);
            continue;
        }
        if trimmed.starts_with("def Mesh \"") {
            let pname = extract_quoted(trimmed).unwrap_or("mesh").to_string();
            let block = collect_brace_block(&lines, &mut i);
            let joined = block.join("\n");
            let counts = parse_int_array(&joined, "faceVertexCounts");
            let raw_indices = parse_int_array(&joined, "faceVertexIndices");
            let positions = parse_vec3_array(&joined, "points");
            let mut normals = parse_vec3_array(&joined, "normals");
            let mut uvs = parse_vec2_array(&joined, "primvars:st");
            let mat_idx = parse_mat_binding(&joined, &mat_map).unwrap_or(0);

            if !positions.is_empty() && !raw_indices.is_empty() {
                let mut indices = Vec::new();
                let mut corner_indices = Vec::new();
                if counts.is_empty() {
                    indices = raw_indices.clone();
                    corner_indices.extend(0..raw_indices.len());
                } else {
                    let mut off = 0usize;
                    for &c in &counts {
                        let cnt = c as usize;
                        let end = off.checked_add(cnt);
                        if let Some(end) = end.filter(|&end| cnt >= 3 && end <= raw_indices.len()) {
                            for k in 1..(cnt - 1) {
                                indices.push(raw_indices[off]);
                                indices.push(raw_indices[off + k]);
                                indices.push(raw_indices[off + k + 1]);
                                corner_indices.extend([off, off + k, off + k + 1]);
                            }
                            off = end;
                        } else {
                            return Err(IoError(format!(
                                "USDA mesh '{pname}' has invalid face vertex counts"
                            )));
                        }
                    }
                }
                if indices.iter().any(|&idx| idx as usize >= positions.len()) {
                    return Err(IoError(format!(
                        "USDA mesh '{pname}' has an out-of-range face vertex index"
                    )));
                }

                let face_varying_normals = parse_interpolation(&joined, "normals")
                    == Some("faceVarying")
                    && normals.len() == raw_indices.len();
                let face_varying_uvs = parse_interpolation(&joined, "primvars:st")
                    == Some("faceVarying")
                    && uvs.len() == raw_indices.len();
                let has_face_varying_attrs = face_varying_normals || face_varying_uvs;
                let vertex_normals = if face_varying_normals || normals.len() != positions.len() {
                    crate::gltf::compute_normals(&positions, &indices)
                } else {
                    std::mem::take(&mut normals)
                };
                let vertex_uvs = if face_varying_uvs || uvs.len() != positions.len() {
                    vec![Vec2::new(0.0, 0.0); positions.len()]
                } else {
                    std::mem::take(&mut uvs)
                };

                let (positions, normals, uvs, indices) = if has_face_varying_attrs {
                    let mut expanded_positions = Vec::with_capacity(indices.len());
                    let mut expanded_normals = Vec::with_capacity(indices.len());
                    let mut expanded_uvs = Vec::with_capacity(indices.len());
                    let mut expanded_indices = Vec::with_capacity(indices.len());
                    for (corner, &vertex) in corner_indices.iter().zip(&indices) {
                        let vertex = vertex as usize;
                        expanded_positions.push(positions[vertex]);
                        expanded_normals.push(if face_varying_normals {
                            normals[*corner]
                        } else {
                            vertex_normals[vertex]
                        });
                        expanded_uvs.push(if face_varying_uvs {
                            uvs[*corner]
                        } else {
                            vertex_uvs[vertex]
                        });
                        expanded_indices.push(expanded_indices.len() as u32);
                    }
                    (
                        expanded_positions,
                        expanded_normals,
                        expanded_uvs,
                        expanded_indices,
                    )
                } else {
                    (positions, vertex_normals, vertex_uvs, indices)
                };

                if indices.len() % 3 != 0 {
                    return Err(IoError(format!(
                        "USDA mesh '{pname}' has an incomplete triangle"
                    )));
                }
                meshes.push(ImportedMesh {
                    name: pname,
                    positions,
                    normals,
                    uvs,
                    indices,
                    material: mat_idx,
                });
            }
            continue;
        }
        i += 1;
    }

    if materials.is_empty() {
        materials.push(default_mat());
    }
    if meshes.is_empty() {
        return Err(IoError("USDA contains no valid Mesh prims".into()));
    }
    Ok(ImportedAsset { meshes, materials })
}

fn default_mat() -> ImportedMaterial {
    ImportedMaterial {
        name: "default".into(),
        base: Vec3::splat(0.8),
        opacity: 1.0,
        metallic: 0.0,
        roughness: 0.5,
        emission: Vec3::ZERO,
    }
}

fn sanitize_ident(name: &str, idx: usize) -> String {
    let mut s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() || s.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        s = format!("p_{s}");
    }
    format!("{s}_{idx}")
}

fn compute_world_mats(scene: &CompiledScene) -> Vec<Mat4> {
    let mut mats = vec![Mat4::IDENTITY; scene.instances.len()];
    for (i, inst) in scene.instances.iter().enumerate() {
        let local = inst.local_trs.to_mat4();
        mats[i] = match inst.parent {
            Some(p) if p < i => mats[p] * local,
            _ => local,
        };
    }
    mats
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

fn write_vec3(out: &mut Vec<u8>, v: Vec3) {
    out.extend_from_slice(&v.x.to_le_bytes());
    out.extend_from_slice(&v.y.to_le_bytes());
    out.extend_from_slice(&v.z.to_le_bytes());
}

fn read_u32(bytes: &[u8], cur: &mut usize) -> Result<u32, IoError> {
    if *cur + 4 > bytes.len() {
        return Err(IoError("unexpected EOF in USDC".into()));
    }
    let v = u32::from_le_bytes(bytes[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_f32(bytes: &[u8], cur: &mut usize) -> Result<f32, IoError> {
    if *cur + 4 > bytes.len() {
        return Err(IoError("unexpected EOF in USDC".into()));
    }
    let v = f32::from_le_bytes(bytes[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_vec3(bytes: &[u8], cur: &mut usize) -> Result<Vec3, IoError> {
    Ok(Vec3::new(
        read_f32(bytes, cur)?,
        read_f32(bytes, cur)?,
        read_f32(bytes, cur)?,
    ))
}

fn read_str(bytes: &[u8], cur: &mut usize) -> Result<String, IoError> {
    let len = read_u32(bytes, cur)? as usize;
    if len > 10_000 || *cur + len > bytes.len() {
        return Err(IoError("invalid string length in USDC".into()));
    }
    let s = std::str::from_utf8(&bytes[*cur..*cur + len])
        .map_err(|_| IoError("invalid UTF-8 string in USDC".into()))?
        .to_string();
    *cur += len;
    Ok(s)
}

fn extract_quoted(line: &str) -> Option<&str> {
    let start = line.find('"')? + 1;
    let rest = &line[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn collect_brace_block<'a>(lines: &[&'a str], idx: &mut usize) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut started = false;
    while *idx < lines.len() {
        let line = lines[*idx];
        out.push(line);
        for ch in line.chars() {
            if ch == '{' {
                depth += 1;
                started = true;
            } else if ch == '}' {
                depth -= 1;
            }
        }
        *idx += 1;
        if started && depth <= 0 {
            break;
        }
    }
    out
}

fn after_eq<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    if !line.contains(key) {
        return None;
    }
    let (_, rhs) = line.split_once('=')?;
    Some(rhs)
}

fn parse_tuple3(s: &str) -> Option<Vec3> {
    let inner = s.trim().trim_start_matches('(').trim_end_matches(')');
    let mut parts = inner
        .split(',')
        .filter_map(|p| p.trim().parse::<f32>().ok());
    Some(Vec3::new(parts.next()?, parts.next()?, parts.next()?))
}

fn extract_bracket_attr<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let pos = text.find(key)?;
    let rest = &text[pos..];
    let eq = rest.find('=')?;
    let after = &rest[eq + 1..];
    let open = after.find('[')?;
    let body = &after[open + 1..];
    let close = body.find(']')?;
    Some(&body[..close])
}

fn parse_interpolation<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let attr = text.get(text.find(key)?..)?;
    let array_end = attr.find(']')? + 1;
    let metadata_end = attr[array_end..].find(')')? + array_end;
    let metadata = &attr[array_end..metadata_end];
    extract_quoted(metadata.split_once("interpolation")?.1)
}

fn parse_int_array(text: &str, key: &str) -> Vec<u32> {
    let Some(body) = extract_bracket_attr(text, key) else {
        return Vec::new();
    };
    body.split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect()
}

fn parse_vec3_array(text: &str, key: &str) -> Vec<Vec3> {
    let Some(body) = extract_bracket_attr(text, key) else {
        return Vec::new();
    };
    let nums: Vec<f32> = body
        .replace(['(', ')'], " ")
        .split(',')
        .filter_map(|s| s.trim().parse::<f32>().ok())
        .collect();
    nums.as_chunks::<3>()
        .0
        .iter()
        .map(|c| Vec3::new(c[0], c[1], c[2]))
        .collect()
}

fn parse_vec2_array(text: &str, key: &str) -> Vec<Vec2> {
    let Some(body) = extract_bracket_attr(text, key) else {
        return Vec::new();
    };
    let nums: Vec<f32> = body
        .replace(['(', ')'], " ")
        .split(',')
        .filter_map(|s| s.trim().parse::<f32>().ok())
        .collect();
    nums.as_chunks::<2>()
        .0
        .iter()
        .map(|c| Vec2::new(c[0], c[1]))
        .collect()
}

fn parse_mat_binding(text: &str, mat_map: &HashMap<String, usize>) -> Option<usize> {
    let pos = text.find("material:binding")?;
    let rest = &text[pos..];
    let close = rest.find('>')?;
    let inside = &rest[..close];
    let name = inside.rsplit('/').next()?;
    mat_map.get(name).copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use umbra_scene::{build_from_document, compile};

    #[test]
    fn usda_and_usdc_export_and_import_roundtrip() {
        let src = r#"
            camera main { pos [0, 1.5, 4]; target [0, 0.5, 0]; }
            material copper { base [0.9, 0.45, 0.25]; metallic 1.0; roughness 0.25; }
            part "cube" { mesh box 1 1 1; material copper; pos [0, 0.5, 0]; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, _) = build_from_document(&doc);
        let compiled = compile(&graph).unwrap();

        let usda_path = std::env::temp_dir().join("umbra_test_scene.usda");
        let usdc_path = std::env::temp_dir().join("umbra_test_scene.usdc");
        export_usda(&compiled, usda_path.to_str().unwrap()).unwrap();
        export_usdc(&compiled, usdc_path.to_str().unwrap()).unwrap();

        let usda_text = std::fs::read_to_string(&usda_path).unwrap();
        assert!(usda_text.contains("prepend apiSchemas = [\"MaterialBindingAPI\"]"));
        assert!(usda_text.contains("rel material:binding = </World/Materials/"));

        let imp_a = import_usd(usda_path.to_str().unwrap()).unwrap();
        assert_eq!(imp_a.meshes.len(), 1);
        assert_eq!(imp_a.meshes[0].indices.len(), 36);
        assert!((imp_a.materials.last().unwrap().metallic - 1.0).abs() < 1e-4);

        let imp_c = import_usd(usdc_path.to_str().unwrap()).unwrap();
        assert_eq!(imp_c.meshes.len(), 1);
        assert_eq!(imp_c.meshes[0].indices.len(), 36);

        let _ = std::fs::remove_file(&usda_path);
        let _ = std::fs::remove_file(&usdc_path);
    }

    #[test]
    fn usda_import_preserves_face_varying_normals() {
        let text = r#"#usda 1.0
def Mesh "Quad"
{
    int[] faceVertexCounts = [3, 3]
    int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (
        interpolation = "faceVarying"
    )
}
"#;

        let imported = parse_usda(text).unwrap();
        let mesh = &imported.meshes[0];
        assert_eq!(mesh.positions.len(), 6);
        assert_eq!(mesh.indices, [0, 1, 2, 3, 4, 5]);
        assert!(mesh.normals.iter().all(|normal| normal.z > 0.99));
    }
}
