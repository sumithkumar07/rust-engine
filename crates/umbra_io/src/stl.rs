#![forbid(unsafe_code)]

use std::path::Path;

use umbra_math::{Vec2, Vec3};
use umbra_scene::CompiledScene;

use crate::gltf::{ImportedAsset, ImportedMaterial, ImportedMesh};
use crate::IoError;

pub fn export_stl(scene: &CompiledScene, path: &str) -> Result<(), IoError> {
    let tri_count: usize = if !scene.triangles.is_empty() {
        scene.triangles.len()
    } else {
        scene
            .tlas
            .instances
            .iter()
            .filter_map(|inst| {
                (!inst.singular)
                    .then(|| {
                        scene
                            .blases
                            .get(inst.blas_id as usize)
                            .map(|b| b.tris.len())
                    })
                    .flatten()
            })
            .sum()
    };
    if tri_count > u32::MAX as usize {
        return Err(IoError("scene exceeds binary STL triangle limit".into()));
    }
    let count = tri_count as u32;
    let mut out = Vec::with_capacity(84 + (count as usize) * 50);
    let mut header = [0u8; 80];
    let tag = b"Umbra 0.1.0 binary STL";
    header[..tag.len()].copy_from_slice(tag);
    out.extend_from_slice(&header);
    out.extend_from_slice(&count.to_le_bytes());

    let mut write_tri = |p0: Vec3, p1: Vec3, p2: Vec3| {
        let n = (p1 - p0).cross(p2 - p0).normalize_or(Vec3::Y);
        for v in [n, p0, p1, p2] {
            out.extend_from_slice(&v.x.to_le_bytes());
            out.extend_from_slice(&v.y.to_le_bytes());
            out.extend_from_slice(&v.z.to_le_bytes());
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    };

    if !scene.triangles.is_empty() {
        for tri in &scene.triangles {
            write_tri(tri.v0, tri.v0 + tri.e1, tri.v0 + tri.e2);
        }
    } else {
        for inst in &scene.tlas.instances {
            if inst.singular {
                continue;
            }
            if let Some(blas) = scene.blases.get(inst.blas_id as usize) {
                for tri in &blas.tris {
                    let p0 = inst.transform.transform_point(tri.v0);
                    let p1 = inst.transform.transform_point(tri.v0 + tri.e1);
                    let p2 = inst.transform.transform_point(tri.v0 + tri.e2);
                    write_tri(p0, p1, p2);
                }
            }
        }
    }

    std::fs::write(path, &out).map_err(|e| IoError(format!("failed to write '{path}': {e}")))
}

pub fn import_stl(path: &str) -> Result<ImportedAsset, IoError> {
    let bytes = std::fs::read(path).map_err(|e| IoError(format!("cannot read '{path}': {e}")))?;
    let name = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("stl")
        .to_string();

    let is_binary_exact = if bytes.len() >= 84 {
        let count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
        bytes.len() == 84usize.saturating_add(count.saturating_mul(50))
    } else {
        false
    };

    let parsed = if is_binary_exact && !looks_like_ascii_stl(&bytes) {
        parse_binary_stl(&bytes)?
    } else if looks_like_ascii_stl(&bytes) {
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| IoError("ASCII STL contains invalid UTF-8".into()))?;
        parse_ascii_stl(text)?
    } else if is_binary_exact {
        parse_binary_stl(&bytes)?
    } else {
        return Err(IoError(
            "invalid STL file (neither valid ASCII nor binary STL)".into(),
        ));
    };

    let uvs = vec![Vec2::new(0.0, 0.0); parsed.positions.len()];
    Ok(ImportedAsset {
        lights: Vec::new(),
        meshes: vec![ImportedMesh {
            name,
            positions: parsed.positions,
            normals: parsed.normals,
            uvs,
            indices: parsed.indices,
            material: 0,
        }],
        materials: vec![ImportedMaterial::default()],
    })
}

fn looks_like_ascii_stl(bytes: &[u8]) -> bool {
    let head_len = bytes.len().min(512);
    let Ok(head) = std::str::from_utf8(&bytes[..head_len]) else {
        return false;
    };
    let trimmed = head.trim_start();
    trimmed.starts_with("solid") && (head.contains("facet") || head.contains("endsolid"))
}

struct ParsedStl {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    indices: Vec<u32>,
}

fn parse_binary_stl(bytes: &[u8]) -> Result<ParsedStl, IoError> {
    if bytes.len() < 84 {
        return Err(IoError("binary STL smaller than 84-byte header".into()));
    }
    let count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
    let expected = 84usize
        .checked_add(
            count
                .checked_mul(50)
                .ok_or_else(|| IoError("STL size overflow".into()))?,
        )
        .ok_or_else(|| IoError("STL size overflow".into()))?;
    if bytes.len() < expected {
        return Err(IoError("truncated binary STL".into()));
    }
    let mut positions = Vec::with_capacity(count * 3);
    let mut normals = Vec::with_capacity(count * 3);
    let mut indices = Vec::with_capacity(count * 3);

    for i in 0..count {
        let off = 84 + i * 50;
        let fn_raw = read_vec3(&bytes[off..off + 12])?;
        let p0 = read_vec3(&bytes[off + 12..off + 24])?;
        let p1 = read_vec3(&bytes[off + 24..off + 36])?;
        let p2 = read_vec3(&bytes[off + 36..off + 48])?;
        let gn = (p1 - p0).cross(p2 - p0);
        let n = if fn_raw.length_squared() > 1e-10 {
            fn_raw.normalize()
        } else {
            gn.normalize_or(Vec3::Y)
        };
        let base = positions.len() as u32;
        positions.extend_from_slice(&[p0, p1, p2]);
        normals.extend_from_slice(&[n, n, n]);
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    Ok(ParsedStl {
        positions,
        normals,
        indices,
    })
}

fn read_vec3(b: &[u8]) -> Result<Vec3, IoError> {
    let x = f32::from_le_bytes(b[0..4].try_into().unwrap());
    let y = f32::from_le_bytes(b[4..8].try_into().unwrap());
    let z = f32::from_le_bytes(b[8..12].try_into().unwrap());
    let v = Vec3::new(x, y, z);
    if !v.is_finite() {
        return Err(IoError("STL contains non-finite float".into()));
    }
    Ok(v)
}

fn parse_ascii_stl(text: &str) -> Result<ParsedStl, IoError> {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    let mut current_n = Vec3::Y;
    let mut verts: Vec<Vec3> = Vec::new();

    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(kw) = parts.next() else {
            continue;
        };
        match kw {
            "facet" => {
                if parts.next() == Some("normal") {
                    current_n = parse_ascii_vec3(&mut parts, line_no + 1)?;
                }
                verts.clear();
            }
            "vertex" => {
                if verts.len() >= 3 {
                    return Err(IoError(format!(
                        "ASCII STL facet on line {} has more than 3 vertices",
                        line_no + 1
                    )));
                }
                verts.push(parse_ascii_vec3(&mut parts, line_no + 1)?);
            }
            "endfacet" => {
                if verts.len() != 3 {
                    return Err(IoError(format!(
                        "ASCII STL facet ending on line {} has {} vertices (expected 3)",
                        line_no + 1,
                        verts.len()
                    )));
                }
                let gn = (verts[1] - verts[0]).cross(verts[2] - verts[0]);
                let n = if current_n.length_squared() > 1e-10 {
                    current_n.normalize()
                } else {
                    gn.normalize_or(Vec3::Y)
                };
                let base = positions.len() as u32;
                positions.extend_from_slice(&verts);
                normals.extend_from_slice(&[n, n, n]);
                indices.extend_from_slice(&[base, base + 1, base + 2]);
            }
            _ => {}
        }
    }
    Ok(ParsedStl {
        positions,
        normals,
        indices,
    })
}

fn parse_ascii_vec3<'a>(
    parts: &mut impl Iterator<Item = &'a str>,
    line_no: usize,
) -> Result<Vec3, IoError> {
    let mut vals = [0.0f32; 3];
    for slot in &mut vals {
        let s = parts
            .next()
            .ok_or_else(|| IoError(format!("ASCII STL missing coordinate on line {line_no}")))?;
        let v: f32 = s
            .parse()
            .map_err(|_| IoError(format!("ASCII STL invalid float '{s}' on line {line_no}")))?;
        if !v.is_finite() {
            return Err(IoError(format!(
                "ASCII STL non-finite float on line {line_no}"
            )));
        }
        *slot = v;
    }
    Ok(Vec3::new(vals[0], vals[1], vals[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_stl_export_and_import_roundtrip() {
        let src = r#"
            camera main { pos [0, 1, 4]; target [0, 0.5, 0]; }
            part "box" { mesh box 1 2 3; pos [0, 1, 0]; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, _) = umbra_scene::build_from_document(&doc);
        let compiled = umbra_scene::compile(&graph).unwrap();

        let path = std::env::temp_dir().join("umbra_stl_roundtrip.stl");
        export_stl(&compiled, path.to_str().unwrap()).unwrap();

        let imported = import_stl(path.to_str().unwrap()).unwrap();
        assert_eq!(imported.meshes.len(), 1);
        assert_eq!(imported.meshes[0].indices.len() / 3, 12);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ascii_stl_parses_cleanly() {
        let path = std::env::temp_dir().join("umbra_stl_ascii.stl");
        let ascii = "\
solid tri
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
endsolid tri
";
        std::fs::write(&path, ascii).unwrap();
        let imported = import_stl(path.to_str().unwrap()).unwrap();
        assert_eq!(imported.meshes[0].positions.len(), 3);
        assert_eq!(imported.meshes[0].normals[0], Vec3::Z);
        let _ = std::fs::remove_file(&path);
    }
}
