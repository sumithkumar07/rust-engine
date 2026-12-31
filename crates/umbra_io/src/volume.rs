#![forbid(unsafe_code)]

use serde_json::{json, Value};
use umbra_math::Vec3;
use umbra_scene::CompiledScene;

use crate::gltf::{ImportedAsset, ImportedMaterial, ImportedMesh};
use crate::IoError;

const UVDB_MAGIC: &[u8; 8] = b"UMB_UVDB";

/// Umbra dense voxel density grid container (`UMB_UVDB`, not OpenVDB binary).
#[derive(Clone, Debug)]
pub struct VoxelGrid {
    pub dims: [u32; 3],
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub densities: Vec<f32>,
}

impl VoxelGrid {
    pub fn sample_trilinear(&self, p: Vec3) -> f32 {
        let ext = self.bounds_max - self.bounds_min;
        if ext.x <= 1e-6 || ext.y <= 1e-6 || ext.z <= 1e-6 {
            return 0.0;
        }
        let u = (p.x - self.bounds_min.x) / ext.x;
        let v = (p.y - self.bounds_min.y) / ext.y;
        let w = (p.z - self.bounds_min.z) / ext.z;
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) || !(0.0..=1.0).contains(&w) {
            return 0.0;
        }
        let nx = self.dims[0].max(1) as usize;
        let ny = self.dims[1].max(1) as usize;
        let nz = self.dims[2].max(1) as usize;
        let gx = u * (nx.saturating_sub(1)) as f32;
        let gy = v * (ny.saturating_sub(1)) as f32;
        let gz = w * (nz.saturating_sub(1)) as f32;
        let x0 = (gx.floor() as usize).min(nx - 1);
        let y0 = (gy.floor() as usize).min(ny - 1);
        let z0 = (gz.floor() as usize).min(nz - 1);
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);
        let fx = (gx - x0 as f32).clamp(0.0, 1.0);
        let fy = (gy - y0 as f32).clamp(0.0, 1.0);
        let fz = (gz - z0 as f32).clamp(0.0, 1.0);

        let at = |x: usize, y: usize, z: usize| -> f32 {
            self.densities
                .get(z * ny * nx + y * nx + x)
                .copied()
                .unwrap_or(0.0)
        };
        let c000 = at(x0, y0, z0);
        let c100 = at(x1, y0, z0);
        let c010 = at(x0, y1, z0);
        let c110 = at(x1, y1, z0);
        let c001 = at(x0, y0, z1);
        let c101 = at(x1, y0, z1);
        let c011 = at(x0, y1, z1);
        let c111 = at(x1, y1, z1);

        let x00 = c000 + (c100 - c000) * fx;
        let x10 = c010 + (c110 - c010) * fx;
        let x01 = c001 + (c101 - c001) * fx;
        let x11 = c011 + (c111 - c011) * fx;
        let y0_v = x00 + (x10 - x00) * fy;
        let y1_v = x01 + (x11 - x01) * fy;
        y0_v + (y1_v - y0_v) * fz
    }
}

pub fn export_vdb_grid(grid: &VoxelGrid, path: &str) -> Result<(), IoError> {
    let mut out = Vec::with_capacity(44 + grid.densities.len() * 4);
    out.extend_from_slice(UVDB_MAGIC);
    for d in grid.dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    for v in [
        grid.bounds_min.x,
        grid.bounds_min.y,
        grid.bounds_min.z,
        grid.bounds_max.x,
        grid.bounds_max.y,
        grid.bounds_max.z,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &den in &grid.densities {
        out.extend_from_slice(&den.to_le_bytes());
    }
    std::fs::write(path, &out)
        .map_err(|e| IoError(format!("failed to write VDB grid '{path}': {e}")))
}

pub fn import_vdb_grid(path: &str) -> Result<VoxelGrid, IoError> {
    let bytes =
        std::fs::read(path).map_err(|e| IoError(format!("cannot read VDB grid '{path}': {e}")))?;
    decode_vdb_grid(&bytes)
}

fn decode_vdb_grid(bytes: &[u8]) -> Result<VoxelGrid, IoError> {
    if bytes.len() < 44 || &bytes[0..8] != UVDB_MAGIC {
        return Err(IoError("invalid VDB/UVDB voxel volume header".into()));
    }
    let dims = [
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
    ];
    if dims.contains(&0) {
        return Err(IoError("VDB voxel grid dimensions must be non-zero".into()));
    }
    let count = dims
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim as usize))
        .ok_or_else(|| IoError("VDB voxel grid dimensions overflow".into()))?;
    if count > 64_000_000 {
        return Err(IoError(
            "VDB voxel grid exceeds 64,000,000 voxel safety limit".into(),
        ));
    }
    let density_bytes = count
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| IoError("VDB voxel grid size overflow".into()))?;
    let expected_len = 44usize
        .checked_add(density_bytes)
        .ok_or_else(|| IoError("VDB voxel grid size overflow".into()))?;
    if bytes.len() < expected_len {
        return Err(IoError("truncated VDB voxel grid data".into()));
    }
    let mut fs = [0.0f32; 6];
    for (i, slot) in fs.iter_mut().enumerate() {
        let off = 20 + i * 4;
        *slot = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    }
    if !fs.iter().all(|v| v.is_finite()) {
        return Err(IoError("VDB voxel grid bounds must be finite".into()));
    }
    let mut densities = Vec::new();
    densities
        .try_reserve_exact(count)
        .map_err(|e| IoError(format!("cannot allocate VDB voxel grid: {e}")))?;
    for chunk in bytes[44..expected_len].as_chunks::<4>().0 {
        densities.push(f32::from_le_bytes(*chunk));
    }
    Ok(VoxelGrid {
        dims,
        bounds_min: Vec3::new(fs[0], fs[1], fs[2]),
        bounds_max: Vec3::new(fs[3], fs[4], fs[5]),
        densities,
    })
}

/// Exports an Umbra JSON geometry cache (`umbra/abc/v1`, not binary Alembic Ogawa).
pub fn export_alembic_cache(scene: &CompiledScene, path: &str) -> Result<(), IoError> {
    let mut pos = Vec::new();
    let mut idx = Vec::new();
    let mut next = 0u32;
    if !scene.triangles.is_empty() {
        for t in &scene.triangles {
            for p in [t.v0, t.v0 + t.e1, t.v0 + t.e2] {
                pos.push([p.x, p.y, p.z]);
                idx.push(next);
                next += 1;
            }
        }
    } else {
        for inst in &scene.tlas.instances {
            if inst.singular {
                continue;
            }
            if let Some(b) = scene.blases.get(inst.blas_id as usize) {
                for t in &b.tris {
                    for p in [
                        inst.transform.transform_point(t.v0),
                        inst.transform.transform_point(t.v0 + t.e1),
                        inst.transform.transform_point(t.v0 + t.e2),
                    ] {
                        pos.push([p.x, p.y, p.z]);
                        idx.push(next);
                        next += 1;
                    }
                }
            }
        }
    }
    let payload = json!({
        "schema": "umbra/abc/v1",
        "fps": 24,
        "samples": [{ "frame": 0, "positions": pos, "indices": idx }],
    });
    std::fs::write(
        path,
        serde_json::to_string(&payload).map_err(|e| IoError(e.to_string()))?,
    )
    .map_err(|e| IoError(format!("failed to write ABC cache '{path}': {e}")))
}

pub fn import_alembic_cache(path: &str) -> Result<ImportedAsset, IoError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| IoError(format!("cannot read ABC cache '{path}': {e}")))?;
    decode_alembic_cache(&text)
}

fn decode_alembic_cache(text: &str) -> Result<ImportedAsset, IoError> {
    let v: Value =
        serde_json::from_str(text).map_err(|e| IoError(format!("invalid ABC cache JSON: {e}")))?;
    if v.get("schema").and_then(Value::as_str) != Some("umbra/abc/v1") {
        return Err(IoError("unsupported ABC cache schema".into()));
    }
    let sample = v
        .get("samples")
        .and_then(Value::as_array)
        .and_then(|samples| samples.first())
        .ok_or_else(|| IoError("ABC cache has no samples".into()))?;
    let position_values = sample
        .get("positions")
        .and_then(Value::as_array)
        .ok_or_else(|| IoError("ABC missing positions".into()))?;
    let mut positions = Vec::with_capacity(position_values.len());
    for (vertex, value) in position_values.iter().enumerate() {
        let components = value
            .as_array()
            .filter(|components| components.len() == 3)
            .ok_or_else(|| IoError(format!("ABC position {vertex} must have 3 components")))?;
        let mut xyz = [0.0; 3];
        for (axis, component) in components.iter().enumerate() {
            xyz[axis] = component
                .as_f64()
                .map(|value| value as f32)
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    IoError(format!(
                        "ABC position {vertex} component {axis} is not finite"
                    ))
                })?;
        }
        positions.push(Vec3::new(xyz[0], xyz[1], xyz[2]));
    }
    let index_values = sample
        .get("indices")
        .and_then(Value::as_array)
        .ok_or_else(|| IoError("ABC missing indices".into()))?;
    let indices: Vec<u32> = index_values
        .iter()
        .enumerate()
        .map(|(offset, value)| {
            let index = value
                .as_u64()
                .ok_or_else(|| IoError(format!("ABC index {offset} is not an unsigned integer")))?;
            u32::try_from(index)
                .map_err(|_| IoError(format!("ABC index {offset} exceeds the supported range")))
        })
        .collect::<Result<_, _>>()?;
    if indices.len() % 3 != 0 {
        return Err(IoError(
            "ABC triangle index count must be divisible by 3".into(),
        ));
    }
    if let Some((offset, index)) = indices
        .iter()
        .enumerate()
        .find(|(_, index)| **index as usize >= positions.len())
    {
        return Err(IoError(format!(
            "ABC index {offset} references missing vertex {index}"
        )));
    }
    let normals = vec![Vec3::Y; positions.len()];
    let uvs = vec![umbra_math::Vec2::new(0.0, 0.0); positions.len()];
    Ok(ImportedAsset {
        lights: Vec::new(),
        meshes: vec![ImportedMesh {
            name: "abc_mesh".into(),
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

    fn vdb_header(dims: [u32; 3]) -> Vec<u8> {
        let mut bytes = UVDB_MAGIC.to_vec();
        for dim in dims {
            bytes.extend_from_slice(&dim.to_le_bytes());
        }
        for _ in 0..6 {
            bytes.extend_from_slice(&0.0f32.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn vdb_import_rejects_zero_dimensions() {
        let err = decode_vdb_grid(&vdb_header([0, 1, 1])).unwrap_err();
        assert!(err.to_string().contains("dimensions must be non-zero"));
    }

    #[test]
    fn vdb_import_rejects_dimension_overflow() {
        let err = decode_vdb_grid(&vdb_header([u32::MAX; 3])).unwrap_err();
        assert!(err.to_string().contains("dimensions overflow"));
    }

    #[test]
    fn vdb_import_rejects_truncated_density_data() {
        let err = decode_vdb_grid(&vdb_header([2, 2, 2])).unwrap_err();
        assert!(err.to_string().contains("truncated"));
    }

    #[test]
    fn abc_import_rejects_unknown_schema() {
        let text = serde_json::json!({
            "schema": "alembic",
            "samples": [{"positions": [], "indices": []}]
        })
        .to_string();
        let err = decode_alembic_cache(&text).unwrap_err();
        assert!(err.to_string().contains("schema"));
    }

    #[test]
    fn abc_import_rejects_malformed_positions() {
        let text = serde_json::json!({
            "schema": "umbra/abc/v1",
            "samples": [{"positions": [[0, 1]], "indices": []}]
        })
        .to_string();
        let err = decode_alembic_cache(&text).unwrap_err();
        assert!(err.to_string().contains("3 components"));
    }

    #[test]
    fn abc_import_rejects_indices_outside_vertex_array() {
        let text = serde_json::json!({
            "schema": "umbra/abc/v1",
            "samples": [{
                "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "indices": [0, 1, 3]
            }]
        })
        .to_string();
        let err = decode_alembic_cache(&text).unwrap_err();
        assert!(err.to_string().contains("references missing vertex"));
    }

    #[test]
    fn abc_import_rejects_incomplete_triangle_indices() {
        let text = serde_json::json!({
            "schema": "umbra/abc/v1",
            "samples": [{
                "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "indices": [0, 1]
            }]
        })
        .to_string();
        let err = decode_alembic_cache(&text).unwrap_err();
        assert!(err.to_string().contains("divisible by 3"));
    }

    #[test]
    fn vdb_and_alembic_roundtrip_work() {
        let grid = VoxelGrid {
            dims: [2, 2, 2],
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ONE,
            densities: vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        };
        let gp = std::env::temp_dir().join("umbra_test.vdb");
        export_vdb_grid(&grid, gp.to_str().unwrap()).unwrap();
        let imp_g = import_vdb_grid(gp.to_str().unwrap()).unwrap();
        assert_eq!(imp_g.dims, [2, 2, 2]);
        assert!((imp_g.sample_trilinear(Vec3::ZERO) - 0.1).abs() < 1e-5);
        assert!((imp_g.sample_trilinear(Vec3::splat(0.5)) - 0.45).abs() < 1e-5);
        assert!((imp_g.sample_trilinear(Vec3::new(0.5, 0.0, 0.0)) - 0.15).abs() < 1e-5);
        assert_eq!(imp_g.sample_trilinear(Vec3::splat(-0.1)), 0.0);
        let _ = std::fs::remove_file(&gp);

        let src = r#"
            camera main { pos [0, 1, 3]; target [0, 0, 0]; }
            part "box" { mesh box 1 1 1; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, _) = build_from_document(&doc);
        let scene = compile(&graph).unwrap();
        let ap = std::env::temp_dir().join("umbra_test.abc");
        export_alembic_cache(&scene, ap.to_str().unwrap()).unwrap();
        let imp_a = import_alembic_cache(ap.to_str().unwrap()).unwrap();
        assert_eq!(imp_a.meshes[0].indices.len(), 36);
        let _ = std::fs::remove_file(&ap);
    }
}
