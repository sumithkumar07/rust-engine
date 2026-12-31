#![forbid(unsafe_code)]

use std::fmt::Write as _;

use umbra_math::{Vec2, Vec3};
use umbra_scene::CompiledScene;

use crate::gltf::{ImportedAsset, ImportedMaterial, ImportedMesh};
use crate::IoError;

pub fn export_ply(scene: &CompiledScene, path: &str) -> Result<(), IoError> {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut tris = Vec::new();

    if !scene.triangles.is_empty() {
        for tri in &scene.triangles {
            let base = positions.len() as u32;
            positions.push(tri.v0);
            positions.push(tri.v0 + tri.e1);
            positions.push(tri.v0 + tri.e2);
            normals.push(tri.n0);
            normals.push(tri.n1);
            normals.push(tri.n2);
            tris.push([base, base + 1, base + 2]);
        }
    } else {
        for inst in &scene.tlas.instances {
            if inst.singular {
                continue;
            }
            if let Some(blas) = scene.blases.get(inst.blas_id as usize) {
                for tri in &blas.tris {
                    let base = positions.len() as u32;
                    positions.push(inst.transform.transform_point(tri.v0));
                    positions.push(inst.transform.transform_point(tri.v0 + tri.e1));
                    positions.push(inst.transform.transform_point(tri.v0 + tri.e2));
                    normals.push(
                        inst.normal_matrix
                            .transform_vec(tri.n0)
                            .normalize_or(Vec3::Y),
                    );
                    normals.push(
                        inst.normal_matrix
                            .transform_vec(tri.n1)
                            .normalize_or(Vec3::Y),
                    );
                    normals.push(
                        inst.normal_matrix
                            .transform_vec(tri.n2)
                            .normalize_or(Vec3::Y),
                    );
                    tris.push([base, base + 1, base + 2]);
                }
            }
        }
    }

    let mut out = String::with_capacity(256 + positions.len() * 48 + tris.len() * 24);
    let _ = writeln!(out, "ply");
    let _ = writeln!(out, "format ascii 1.0");
    let _ = writeln!(out, "comment Umbra PLY exporter");
    let _ = writeln!(out, "element vertex {}", positions.len());
    let _ = writeln!(out, "property float x");
    let _ = writeln!(out, "property float y");
    let _ = writeln!(out, "property float z");
    let _ = writeln!(out, "property float nx");
    let _ = writeln!(out, "property float ny");
    let _ = writeln!(out, "property float nz");
    let _ = writeln!(out, "element face {}", tris.len());
    let _ = writeln!(out, "property list uchar int vertex_indices");
    let _ = writeln!(out, "end_header");

    for (p, n) in positions.iter().zip(&normals) {
        let _ = writeln!(
            out,
            "{:.6} {:.6} {:.6} {:.6} {:.6} {:.6}",
            p.x, p.y, p.z, n.x, n.y, n.z
        );
    }
    for [a, b, c] in tris {
        let _ = writeln!(out, "3 {a} {b} {c}");
    }

    std::fs::write(path, out).map_err(|e| IoError(format!("failed to write PLY '{path}': {e}")))
}

pub fn import_ply(path: &str) -> Result<ImportedAsset, IoError> {
    let bytes =
        std::fs::read(path).map_err(|e| IoError(format!("cannot read PLY '{path}': {e}")))?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| IoError("only UTF-8 ASCII PLY supported cleanly in this importer".into()))?;
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("ply") {
        return Err(IoError("missing 'ply' header".into()));
    }
    let mut nv = 0usize;
    let mut nf = 0usize;
    let mut in_vertex = false;
    let mut v_props = Vec::new();
    let mut header_done = false;
    for line in lines.by_ref() {
        let t = line.trim();
        if t == "end_header" {
            header_done = true;
            break;
        }
        let parts: Vec<&str> = t.split_whitespace().collect();
        if parts.first() == Some(&"format") && parts.get(1) != Some(&"ascii") {
            return Err(IoError(
                "binary PLY not supported yet (use ASCII PLY)".into(),
            ));
        }
        if parts.len() >= 3 && parts[0] == "element" {
            in_vertex = parts[1] == "vertex";
            if in_vertex {
                nv = parts[2].parse().unwrap_or(0);
            } else if parts[1] == "face" {
                nf = parts[2].parse().unwrap_or(0);
            }
        } else if in_vertex && parts.len() >= 3 && parts[0] == "property" {
            v_props.push(parts.last().copied().unwrap_or(""));
        }
    }
    if !header_done {
        return Err(IoError("PLY missing end_header".into()));
    }

    let ix = v_props.iter().position(|&p| p == "x").unwrap_or(0);
    let iy = v_props.iter().position(|&p| p == "y").unwrap_or(1);
    let iz = v_props.iter().position(|&p| p == "z").unwrap_or(2);
    let inx = v_props.iter().position(|&p| p == "nx");
    let iny = v_props.iter().position(|&p| p == "ny");
    let inz = v_props.iter().position(|&p| p == "nz");

    if nv > 16_000_000 || nf > 16_000_000 {
        return Err(IoError("PLY element count exceeds safety limit".into()));
    }
    // Header counts are untrusted: never preallocate from them directly.
    let mut positions = Vec::with_capacity(nv.min(65_536));
    let mut normals = Vec::with_capacity(nv.min(65_536));
    for _ in 0..nv {
        let Some(line) = lines.next() else {
            return Err(IoError("unexpected EOF reading PLY vertices".into()));
        };
        let vals: Vec<f32> = line
            .split_whitespace()
            .filter_map(|s| s.parse::<f32>().ok())
            .collect();
        if vals.len() <= ix.max(iy).max(iz) || !vals.iter().all(|v| v.is_finite()) {
            return Err(IoError("invalid PLY vertex line".into()));
        }
        positions.push(Vec3::new(vals[ix], vals[iy], vals[iz]));
        let n = match (inx, iny, inz) {
            (Some(a), Some(b), Some(c)) if vals.len() > a.max(b).max(c) => {
                Vec3::new(vals[a], vals[b], vals[c]).normalize_or(Vec3::Y)
            }
            _ => Vec3::Y,
        };
        normals.push(n);
    }

    let mut indices = Vec::with_capacity(nf.min(65_536) * 3);
    for _ in 0..nf {
        let Some(line) = lines.next() else {
            break;
        };
        let vals: Vec<u32> = line
            .split_whitespace()
            .filter_map(|s| s.parse::<u32>().ok())
            .collect();
        if vals.is_empty() {
            continue;
        }
        let cnt = vals[0] as usize;
        if cnt > 10_000 || vals[1..].iter().any(|&idx| idx as usize >= nv) {
            return Err(IoError("PLY face index out of range".into()));
        }
        if cnt >= 3 && vals.len() > cnt {
            for k in 1..(cnt - 1) {
                indices.push(vals[1]);
                indices.push(vals[1 + k]);
                indices.push(vals[1 + k + 1]);
            }
        }
    }

    let uvs = vec![Vec2::new(0.0, 0.0); positions.len()];
    Ok(ImportedAsset {
        lights: Vec::new(),
        meshes: vec![ImportedMesh {
            name: "ply_mesh".into(),
            positions,
            normals,
            uvs,
            indices,
            material: 0,
        }],
        materials: vec![ImportedMaterial::default()],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use umbra_scene::{build_from_document, compile};

    #[test]
    fn ply_ascii_roundtrip_preserves_geometry() {
        let src = r#"
            camera main { pos [0, 1, 3]; target [0, 0, 0]; }
            part "box" { mesh box 1 1 1; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, _) = build_from_document(&doc);
        let scene = compile(&graph).unwrap();
        let p = std::env::temp_dir().join("umbra_test.ply");
        export_ply(&scene, p.to_str().unwrap()).unwrap();
        let imp = import_ply(p.to_str().unwrap()).unwrap();
        assert_eq!(imp.meshes[0].indices.len(), 36);
        let _ = std::fs::remove_file(&p);
    }
}
