#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::path::{Component, Path};

use serde_json::{json, Value};
use umbra_math::{Mat4, Onb, Vec2, Vec3};
use umbra_scene::{CompiledScene, Trs};

use crate::IoError;

#[derive(Clone, Debug)]
pub struct ImportedMesh {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub indices: Vec<u32>,
    pub material: usize,
}

#[derive(Clone, Debug)]
pub struct ImportedMaterial {
    pub name: String,
    pub base: Vec3,
    pub opacity: f32,
    pub metallic: f32,
    pub roughness: f32,
    pub emission: Vec3,
    pub ior: f32,
    pub transmission: f32,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
}

impl Default for ImportedMaterial {
    fn default() -> Self {
        Self {
            name: "default".into(),
            base: Vec3::splat(0.8),
            opacity: 1.0,
            metallic: 0.0,
            roughness: 0.5,
            emission: Vec3::ZERO,
            ior: 1.5,
            transmission: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.1,
        }
    }
}

#[derive(Clone, Debug)]
pub enum ImportedLightKind {
    Area {
        width: f32,
        height: f32,
        direction: Vec3,
    },
    Directional {
        direction: Vec3,
        angle: f32,
    },
    Point {
        radius: f32,
    },
}

#[derive(Clone, Debug)]
pub struct ImportedLight {
    pub name: String,
    pub kind: ImportedLightKind,
    pub position: Vec3,
    pub color: Vec3,
    pub power: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ImportedAsset {
    pub meshes: Vec<ImportedMesh>,
    pub materials: Vec<ImportedMaterial>,
    pub lights: Vec<ImportedLight>,
}

struct MeshAccessors {
    pos: u32,
    nor: u32,
    uv: Option<u32>,
    idx: u32,
}

pub fn export_glb(scene: &CompiledScene, path: &str) -> Result<(), IoError> {
    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut meshes: Vec<Value> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();
    let mut materials: Vec<Value> = Vec::new();
    let mut root_nodes: Vec<u32> = Vec::new();

    if !scene.instances.is_empty() && !scene.meshes.is_empty() {
        let mut mat_map: HashMap<u32, usize> = HashMap::new();
        let mut mesh_acc_map: HashMap<usize, MeshAccessors> = HashMap::new();
        let mut prim_mesh_map: HashMap<(usize, u32), u32> = HashMap::new();

        for inst in &scene.instances {
            if let (Some(mesh_id), Some(mat_id)) = (inst.mesh_id, inst.material_id) {
                let Some(src_mesh) = scene.meshes.get(mesh_id) else {
                    continue;
                };
                if src_mesh.indices.is_empty() || src_mesh.positions.is_empty() {
                    continue;
                }
                let gltf_mat_idx = *mat_map.entry(mat_id).or_insert_with(|| {
                    let idx = materials.len();
                    let mat = &scene.materials[mat_id as usize];
                    materials.push(material_to_json(mat));
                    idx
                });
                let accs = mesh_acc_map.entry(mesh_id).or_insert_with(|| {
                    let pos = push_vec3(
                        &mut bin,
                        &mut views,
                        &mut accessors,
                        &src_mesh.positions,
                        true,
                    );
                    let nor = push_vec3(
                        &mut bin,
                        &mut views,
                        &mut accessors,
                        &src_mesh.normals,
                        false,
                    );
                    let uv = if src_mesh.uvs.len() == src_mesh.positions.len() {
                        Some(push_vec2(
                            &mut bin,
                            &mut views,
                            &mut accessors,
                            &src_mesh.uvs,
                        ))
                    } else {
                        None
                    };
                    let idx = push_indices(&mut bin, &mut views, &mut accessors, &src_mesh.indices);
                    MeshAccessors { pos, nor, uv, idx }
                });
                prim_mesh_map.entry((mesh_id, mat_id)).or_insert_with(|| {
                    let gltf_mesh_idx = meshes.len() as u32;
                    let mut attrs = json!({ "POSITION": accs.pos, "NORMAL": accs.nor });
                    if let Some(uv_acc) = accs.uv {
                        attrs["TEXCOORD_0"] = json!(uv_acc);
                    }
                    meshes.push(json!({
                        "name": inst.name,
                        "primitives": [{
                            "attributes": attrs,
                            "indices": accs.idx,
                            "material": gltf_mat_idx,
                            "mode": 4,
                        }],
                    }));
                    gltf_mesh_idx
                });
            }
        }

        let mut children_map: Vec<Vec<u32>> = vec![Vec::new(); scene.instances.len()];
        for (i, inst) in scene.instances.iter().enumerate() {
            if let Some(parent) = inst.parent {
                if parent < children_map.len() {
                    children_map[parent].push(i as u32);
                }
            } else {
                root_nodes.push(i as u32);
            }
        }

        for (i, inst) in scene.instances.iter().enumerate() {
            let mut node = json!({ "name": inst.name });
            write_trs_fields(&mut node, inst.local_trs);
            if let (Some(mesh_id), Some(mat_id)) = (inst.mesh_id, inst.material_id) {
                if let Some(&gltf_mesh_idx) = prim_mesh_map.get(&(mesh_id, mat_id)) {
                    node["mesh"] = json!(gltf_mesh_idx);
                }
            }
            if !children_map[i].is_empty() {
                node["children"] = json!(children_map[i]);
            }
            nodes.push(node);
        }
    } else {
        for (mat_id, mat) in scene.materials.iter().enumerate() {
            let mut pos: Vec<Vec3> = Vec::new();
            let mut nor: Vec<Vec3> = Vec::new();
            let mut uv: Vec<Vec2> = Vec::new();
            let mut idx: Vec<u32> = Vec::new();
            for tri in &scene.triangles {
                if tri.material_id as usize != mat_id {
                    continue;
                }
                let base = pos.len() as u32;
                pos.extend_from_slice(&[tri.v0, tri.v0 + tri.e1, tri.v0 + tri.e2]);
                nor.extend_from_slice(&[tri.n0, tri.n1, tri.n2]);
                uv.extend_from_slice(&[tri.uv0, tri.uv1, tri.uv2]);
                idx.extend_from_slice(&[base, base + 1, base + 2]);
            }
            if idx.is_empty() {
                continue;
            }
            let mesh_index = meshes.len() as u32;
            let pos_acc = push_vec3(&mut bin, &mut views, &mut accessors, &pos, true);
            let nor_acc = push_vec3(&mut bin, &mut views, &mut accessors, &nor, false);
            let uv_acc = push_vec2(&mut bin, &mut views, &mut accessors, &uv);
            let idx_acc = push_indices(&mut bin, &mut views, &mut accessors, &idx);
            meshes.push(json!({
                "name": mat.name,
                "primitives": [{
                    "attributes": { "POSITION": pos_acc, "NORMAL": nor_acc, "TEXCOORD_0": uv_acc },
                    "indices": idx_acc,
                    "material": materials.len(),
                    "mode": 4,
                }],
            }));
            let node_idx = nodes.len() as u32;
            nodes.push(json!({ "name": format!("mesh_{}", mat.name), "mesh": mesh_index }));
            root_nodes.push(node_idx);
            materials.push(material_to_json(mat));
        }
    }

    let mut extensions_used: Vec<String> = Vec::new();
    for ext_name in [
        "KHR_materials_emissive_strength",
        "KHR_materials_transmission",
        "KHR_materials_ior",
        "KHR_materials_clearcoat",
    ] {
        if materials
            .iter()
            .any(|m| m.get("extensions").and_then(|e| e.get(ext_name)).is_some())
        {
            extensions_used.push(ext_name.to_string());
        }
    }
    let mut punctual_lights: Vec<Value> = Vec::new();
    for light in &scene.lights {
        if light.name.ends_with(":emitter") {
            continue;
        }
        let (kind, intensity) = match &light.kind {
            umbra_scene::LightKind::Directional { .. } => ("directional", light.power),
            umbra_scene::LightKind::Point { .. } => {
                ("point", light.power / (4.0 * std::f32::consts::PI))
            }
            umbra_scene::LightKind::Area { .. } => ("point", light.power / std::f32::consts::PI),
        };
        let idx = punctual_lights.len() as u32;
        punctual_lights.push(json!({
            "name": light.name,
            "type": kind,
            "color": [light.color.x, light.color.y, light.color.z],
            "intensity": intensity,
        }));
        let mut node = json!({
            "name": format!("light_{}", light.name),
            "translation": [light.position.x, light.position.y, light.position.z],
            "extensions": { "KHR_lights_punctual": { "light": idx } },
        });
        if let umbra_scene::LightKind::Directional { direction, .. } = &light.kind {
            let d = direction.normalize();
            let onb = Onb::from_normal(-d);
            node["rotation"] = json!(quat_from_basis(onb.tangent, onb.bitangent, onb.normal));
        }
        let node_idx = nodes.len() as u32;
        nodes.push(node);
        root_nodes.push(node_idx);
    }
    if !punctual_lights.is_empty() {
        extensions_used.push("KHR_lights_punctual".to_string());
    }

    let cam = &scene.camera;
    let camera_idx = match cam.orthographic_size {
        Some(size) => {
            json!({ "type": "orthographic", "orthographic": { "xmag": size, "ymag": size, "znear": 0.01, "zfar": 1000.0 } })
        }
        None => {
            json!({ "type": "perspective", "perspective": { "yfov": cam.fov_y.to_radians(), "znear": 0.01, "zfar": 1000.0 } })
        }
    };
    let cam_node_idx = nodes.len() as u32;
    nodes.push(json!({
        "name": "camera",
        "translation": [cam.pos.x, cam.pos.y, cam.pos.z],
        "rotation": quat_from_basis(cam.right, cam.up, -cam.forward),
        "camera": 0,
    }));
    root_nodes.push(cam_node_idx);

    let pad = (4 - bin.len() % 4) % 4;
    bin.extend(std::iter::repeat_n(0u8, pad));
    let mut doc = json!({
        "asset": { "version": "2.0", "generator": "Umbra 0.1.0" },
        "scene": 0,
        "scenes": [{ "nodes": root_nodes }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{ "byteLength": bin.len() }],
        "cameras": [camera_idx],
    });
    if !extensions_used.is_empty() {
        doc["extensionsUsed"] = json!(extensions_used);
    }
    if !punctual_lights.is_empty() {
        doc["extensions"] = json!({ "KHR_lights_punctual": { "lights": punctual_lights } });
    }

    let mut json_bytes = serde_json::to_vec(&doc).map_err(|e| IoError(e.to_string()))?;
    let json_pad = (4 - json_bytes.len() % 4) % 4;
    json_bytes.extend(std::iter::repeat_n(b' ', json_pad));

    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    std::fs::write(path, &glb).map_err(|e| IoError(format!("failed to write '{path}': {e}")))
}

fn material_to_json(mat: &umbra_scene::Material) -> Value {
    let mut mat_json = json!({
        "name": mat.name,
        "pbrMetallicRoughness": {
            "baseColorFactor": [mat.base.x, mat.base.y, mat.base.z, mat.opacity],
            "metallicFactor": mat.metallic,
            "roughnessFactor": mat.roughness,
        },
    });
    let mut exts = serde_json::Map::new();
    let rad = mat.radiance();
    if rad.max_elem() > 1e-4 {
        let strength = rad.max_elem().max(1.0);
        let emissive = rad / strength;
        mat_json["emissiveFactor"] = json!([emissive.x, emissive.y, emissive.z]);
        exts.insert(
            "KHR_materials_emissive_strength".into(),
            json!({ "emissiveStrength": strength }),
        );
    }
    if mat.transmission > 1e-4 {
        exts.insert(
            "KHR_materials_transmission".into(),
            json!({ "transmissionFactor": mat.transmission }),
        );
    }
    if (mat.ior - 1.5).abs() > 1e-4 || mat.transmission > 1e-4 {
        exts.insert("KHR_materials_ior".into(), json!({ "ior": mat.ior }));
    }
    if mat.clearcoat > 1e-4 {
        exts.insert(
            "KHR_materials_clearcoat".into(),
            json!({
                "clearcoatFactor": mat.clearcoat,
                "clearcoatRoughnessFactor": mat.clearcoat_roughness,
            }),
        );
    }
    if !exts.is_empty() {
        mat_json["extensions"] = Value::Object(exts);
    }
    mat_json
}

fn write_trs_fields(node: &mut Value, trs: Trs) {
    if trs.translation != Vec3::ZERO {
        node["translation"] = json!([trs.translation.x, trs.translation.y, trs.translation.z]);
    }
    if let Some(q) = trs.rotation_quat {
        node["rotation"] = json!([q.x, q.y, q.z, q.w]);
    } else if trs.rotation_deg != Vec3::ZERO {
        let m = Mat4::from_euler_xyz_deg(trs.rotation_deg);
        let c0 = Vec3::new(m.m[0], m.m[1], m.m[2]);
        let c1 = Vec3::new(m.m[4], m.m[5], m.m[6]);
        let c2 = Vec3::new(m.m[8], m.m[9], m.m[10]);
        node["rotation"] = json!(quat_from_basis(c0, c1, c2));
    }
    if trs.scale != Vec3::ONE {
        node["scale"] = json!([trs.scale.x, trs.scale.y, trs.scale.z]);
    }
}

pub fn import_gltf(path: &str) -> Result<ImportedAsset, IoError> {
    let file = std::fs::read(path).map_err(|e| IoError(format!("cannot read '{path}': {e}")))?;
    let (doc, buffers) = if file.len() >= 12 && &file[0..4] == b"glTF" {
        let total = u32::from_le_bytes(file[8..12].try_into().unwrap()) as usize;
        if total > file.len() {
            return Err(IoError("truncated GLB file".into()));
        }
        let mut offset = 12;
        let mut json_val: Option<Value> = None;
        let mut bin_data: Vec<u8> = Vec::new();
        while offset + 8 <= total {
            let len = u32::from_le_bytes(file[offset..offset + 4].try_into().unwrap()) as usize;
            let ty = u32::from_le_bytes(file[offset + 4..offset + 8].try_into().unwrap());
            offset += 8;
            if offset.checked_add(len).is_none_or(|end| end > total) {
                return Err(IoError("truncated GLB chunk".into()));
            }
            match ty {
                0x4E4F534A => {
                    json_val = Some(
                        serde_json::from_slice(&file[offset..offset + len])
                            .map_err(|e| IoError(format!("invalid glTF JSON: {e}")))?,
                    );
                }
                0x004E4942 => bin_data.extend_from_slice(&file[offset..offset + len]),
                _ => {}
            }
            offset += len;
        }
        (
            json_val.ok_or_else(|| IoError("GLB missing JSON chunk".into()))?,
            vec![bin_data],
        )
    } else {
        let doc: Value = serde_json::from_slice(&file)
            .map_err(|e| IoError(format!("invalid glTF JSON: {e}")))?;
        let base = Path::new(path)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut buffers = Vec::new();
        if let Some(arr) = doc.get("buffers").and_then(Value::as_array) {
            for buf in arr {
                let bytes = match buf.get("uri").and_then(Value::as_str) {
                    Some(uri) => {
                        if let Some(rest) = uri.strip_prefix("data:") {
                            let b64 = rest.split(',').next_back().unwrap_or("");
                            decode_base64(b64)?
                        } else {
                            let rel = Path::new(uri);
                            if rel.is_absolute()
                                || rel.components().any(|c| {
                                    matches!(
                                        c,
                                        Component::ParentDir
                                            | Component::RootDir
                                            | Component::Prefix(_)
                                    )
                                })
                            {
                                return Err(IoError(format!(
                                    "unsafe glTF buffer URI '{uri}' escapes scene directory"
                                )));
                            }
                            let canon_base = std::fs::canonicalize(base)
                                .map_err(|e| IoError(format!("cannot resolve base dir: {e}")))?;
                            let canon_buf = std::fs::canonicalize(canon_base.join(rel))
                                .map_err(|e| IoError(format!("cannot read buffer '{uri}': {e}")))?;
                            if !canon_buf.starts_with(&canon_base) {
                                return Err(IoError(format!(
                                    "unsafe glTF buffer URI '{uri}' escapes scene directory"
                                )));
                            }
                            std::fs::read(&canon_buf)
                                .map_err(|e| IoError(format!("cannot read buffer '{uri}': {e}")))?
                        }
                    }
                    None => Vec::new(),
                };
                buffers.push(bytes);
            }
        }
        (doc, buffers)
    };

    let mut materials = Vec::new();
    if let Some(arr) = doc.get("materials").and_then(Value::as_array) {
        for m in arr {
            let pbr = m.get("pbrMetallicRoughness");
            let base = pbr
                .and_then(|p| p.get("baseColorFactor"))
                .and_then(as_vec4)
                .unwrap_or([1.0, 1.0, 1.0, 1.0]);
            let emission = m
                .get("emissiveFactor")
                .and_then(as_vec3)
                .unwrap_or([0.0, 0.0, 0.0]);
            let exts = m.get("extensions");
            let strength = exts
                .and_then(|e| e.get("KHR_materials_emissive_strength"))
                .and_then(|e| e.get("emissiveStrength"))
                .and_then(as_f32)
                .unwrap_or(1.0);
            let transmission = exts
                .and_then(|e| e.get("KHR_materials_transmission"))
                .and_then(|e| e.get("transmissionFactor"))
                .and_then(as_f32)
                .unwrap_or(0.0);
            let ior = exts
                .and_then(|e| e.get("KHR_materials_ior"))
                .and_then(|e| e.get("ior"))
                .and_then(as_f32)
                .unwrap_or(1.5);
            let cc_ext = exts.and_then(|e| e.get("KHR_materials_clearcoat"));
            let clearcoat = cc_ext
                .and_then(|e| e.get("clearcoatFactor"))
                .and_then(as_f32)
                .unwrap_or(0.0);
            let clearcoat_roughness = cc_ext
                .and_then(|e| e.get("clearcoatRoughnessFactor"))
                .and_then(as_f32)
                .unwrap_or(0.1);
            materials.push(ImportedMaterial {
                name: m
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("material")
                    .into(),
                base: Vec3::new(base[0], base[1], base[2]),
                opacity: base[3],
                metallic: pbr
                    .and_then(|p| p.get("metallicFactor"))
                    .and_then(as_f32)
                    .unwrap_or(1.0),
                roughness: pbr
                    .and_then(|p| p.get("roughnessFactor"))
                    .and_then(as_f32)
                    .unwrap_or(1.0),
                emission: Vec3::new(emission[0], emission[1], emission[2]) * strength,
                ior,
                transmission,
                clearcoat,
                clearcoat_roughness,
            });
        }
    }
    if materials.is_empty() {
        materials.push(ImportedMaterial {
            name: "default".into(),
            base: Vec3::ONE,
            ..Default::default()
        });
    }

    let meshes = doc
        .get("meshes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let nodes = doc
        .get("nodes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let punctual_lights = doc
        .get("extensions")
        .and_then(|e| e.get("KHR_lights_punctual"))
        .and_then(|k| k.get("lights"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut out = ImportedAsset {
        meshes: Vec::new(),
        materials,
        lights: Vec::new(),
    };

    let roots: Vec<u32> = doc
        .get("scenes")
        .and_then(Value::as_array)
        .and_then(|s| s.first())
        .and_then(|s| s.get("nodes"))
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64().map(|n| n as u32))
                .collect()
        })
        .unwrap_or_else(|| (0..nodes.len() as u32).collect());
    let ctx = GltfCtx {
        nodes: &nodes,
        meshes: &meshes,
        punctual_lights: &punctual_lights,
        doc: &doc,
        buffers: &buffers,
    };
    let mut visited = vec![false; nodes.len()];
    for root in roots {
        visit_node(root, &ctx, Mat4::IDENTITY, &mut visited, &mut out, 0)?;
    }
    Ok(out)
}

struct GltfCtx<'a> {
    nodes: &'a [Value],
    meshes: &'a [Value],
    punctual_lights: &'a [Value],
    doc: &'a Value,
    buffers: &'a [Vec<u8>],
}

fn visit_node(
    idx: u32,
    ctx: &GltfCtx<'_>,
    parent: Mat4,
    visited: &mut [bool],
    out: &mut ImportedAsset,
    depth: usize,
) -> Result<(), IoError> {
    if depth > 512 {
        return Err(IoError("glTF node hierarchy exceeds 512 levels".into()));
    }
    let Some(node) = ctx.nodes.get(idx as usize) else {
        return Ok(());
    };
    if visited[idx as usize] {
        return Ok(());
    }
    visited[idx as usize] = true;
    let local = node_matrix(node);
    let world = parent * local;
    let normal_m = world.normal_matrix();

    if let Some(mesh_idx) = node.get("mesh").and_then(Value::as_u64) {
        if let Some(mesh) = ctx.meshes.get(mesh_idx as usize) {
            let name = node.get("name").and_then(Value::as_str).unwrap_or("mesh");
            if let Some(prims) = mesh.get("primitives").and_then(Value::as_array) {
                for (pi, prim) in prims.iter().enumerate() {
                    if prim.get("mode").and_then(Value::as_u64).unwrap_or(4) != 4 {
                        continue;
                    }
                    let attrs = prim.get("attributes");
                    let Some(pos_acc) = attrs
                        .and_then(|a| a.get("POSITION"))
                        .and_then(Value::as_u64)
                    else {
                        continue;
                    };
                    let mut positions = read_accessor_vec3(ctx.doc, ctx.buffers, pos_acc as u32)?;
                    let normals = match attrs.and_then(|a| a.get("NORMAL")).and_then(Value::as_u64)
                    {
                        Some(acc) => read_accessor_vec3(ctx.doc, ctx.buffers, acc as u32)?,
                        None => Vec::new(),
                    };
                    let uvs = match attrs
                        .and_then(|a| a.get("TEXCOORD_0"))
                        .and_then(Value::as_u64)
                    {
                        Some(acc) => read_accessor_vec2(ctx.doc, ctx.buffers, acc as u32)?,
                        None => vec![Vec2::new(0.0, 0.0); positions.len()],
                    };
                    let indices: Vec<u32> = match prim.get("indices").and_then(Value::as_u64) {
                        Some(acc) => read_accessor_scalar(ctx.doc, ctx.buffers, acc as u32)?,
                        None => (0..positions.len() as u32).collect(),
                    };
                    if indices.iter().any(|&idx| idx as usize >= positions.len()) {
                        return Err(IoError(format!(
                            "glTF primitive '{name}' index out of range"
                        )));
                    }
                    if !positions.iter().all(|p| p.is_finite()) {
                        return Err(IoError(format!(
                            "glTF primitive '{name}' contains non-finite positions"
                        )));
                    }
                    for p in &mut positions {
                        *p = world.transform_point(*p);
                    }
                    let mut normals = if normals.len() == positions.len() {
                        normals
                            .iter()
                            .map(|&n| normal_m.transform_vec(n).normalize_or(Vec3::Y))
                            .collect()
                    } else {
                        compute_normals(&positions, &indices)
                    };
                    if normals.len() != positions.len() {
                        normals = compute_normals(&positions, &indices);
                    }
                    let uvs = if uvs.len() == positions.len() {
                        uvs
                    } else {
                        vec![Vec2::new(0.0, 0.0); positions.len()]
                    };
                    let material =
                        prim.get("material").and_then(Value::as_u64).unwrap_or(0) as usize;
                    out.meshes.push(ImportedMesh {
                        name: if prims.len() > 1 {
                            format!("{name}_{pi}")
                        } else {
                            name.into()
                        },
                        positions,
                        normals,
                        uvs,
                        indices,
                        material,
                    });
                }
            }
        }
    }
    if let Some(light_idx) = node
        .get("extensions")
        .and_then(|e| e.get("KHR_lights_punctual"))
        .and_then(|k| k.get("light"))
        .and_then(Value::as_u64)
    {
        if let Some(ld) = ctx.punctual_lights.get(light_idx as usize) {
            let lname = ld
                .get("name")
                .and_then(Value::as_str)
                .or_else(|| node.get("name").and_then(Value::as_str))
                .unwrap_or("light")
                .to_string();
            let c = ld
                .get("color")
                .and_then(Value::as_array)
                .map(|a| {
                    Vec3::new(
                        a.first().and_then(as_f32).unwrap_or(1.0),
                        a.get(1).and_then(as_f32).unwrap_or(1.0),
                        a.get(2).and_then(as_f32).unwrap_or(1.0),
                    )
                })
                .unwrap_or(Vec3::ONE);
            let intensity = ld.get("intensity").and_then(as_f32).unwrap_or(1.0).max(0.0);
            let ltype = ld.get("type").and_then(Value::as_str).unwrap_or("point");
            let position = world.transform_point(Vec3::ZERO);
            let (kind, power) = if ltype == "directional" {
                let dir = world.transform_vec(-Vec3::Z).normalize_or(-Vec3::Y);
                (
                    ImportedLightKind::Directional {
                        direction: dir,
                        angle: 0.0,
                    },
                    intensity,
                )
            } else {
                (
                    ImportedLightKind::Point { radius: 0.1 },
                    intensity * (4.0 * std::f32::consts::PI),
                )
            };
            out.lights.push(ImportedLight {
                name: lname,
                kind,
                position,
                color: c,
                power,
            });
        }
    }

    if let Some(children) = node.get("children").and_then(Value::as_array) {
        for c in children {
            if let Some(id) = c.as_u64() {
                visit_node(id as u32, ctx, world, visited, out, depth + 1)?;
            }
        }
    }
    Ok(())
}

fn node_matrix(node: &Value) -> Mat4 {
    if let Some(m) = node.get("matrix").and_then(Value::as_array) {
        if m.len() == 16 {
            let v: Vec<f32> = m.iter().filter_map(as_f32).collect();
            if v.len() == 16 {
                return Mat4 {
                    m: v.try_into().unwrap(),
                };
            }
        }
    }
    let t = node
        .get("translation")
        .and_then(as_vec3)
        .unwrap_or([0.0, 0.0, 0.0]);
    let r = node
        .get("rotation")
        .and_then(as_vec4)
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = node
        .get("scale")
        .and_then(as_vec3)
        .unwrap_or([1.0, 1.0, 1.0]);
    Mat4::from_translation(Vec3::new(t[0], t[1], t[2]))
        * quat_to_mat4(r)
        * Mat4::from_scale(Vec3::new(s[0], s[1], s[2]))
}

fn quat_to_mat4(q: [f32; 4]) -> Mat4 {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let n = (x * x + y * y + z * z + w * w).sqrt();
    let (x, y, z, w) = if n > 0.0 {
        (x / n, y / n, z / n, w / n)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    Mat4::from_cols(
        Vec3::new(
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + z * w),
            2.0 * (x * z - y * w),
        ),
        Vec3::new(
            2.0 * (x * y - z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + x * w),
        ),
        Vec3::new(
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y),
        ),
        Vec3::ZERO,
    )
}

fn quat_from_basis(right: Vec3, up: Vec3, back: Vec3) -> [f32; 4] {
    let m00 = right.x;
    let m01 = up.x;
    let m02 = back.x;
    let m10 = right.y;
    let m11 = up.y;
    let m12 = back.y;
    let m20 = right.z;
    let m21 = up.z;
    let m22 = back.z;
    let trace = m00 + m11 + m22;
    let (x, y, z, w) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    };
    let n = (x * x + y * y + z * z + w * w).sqrt().max(1e-8);
    [x / n, y / n, z / n, w / n]
}

fn read_accessor_vec3(doc: &Value, buffers: &[Vec<u8>], idx: u32) -> Result<Vec<Vec3>, IoError> {
    let (data, count, comp, stride, offset) = accessor_layout(doc, buffers, idx, "VEC3")?;
    if comp != 5126 {
        return Err(IoError(format!(
            "VEC3 accessor {idx} expects f32 (5126), got {comp}"
        )));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = offset + i * stride; // bounded by accessor_layout checked math
        let x = read_component(data, base, comp)?;
        let y = read_component(data, base + 4, comp)?;
        let z = read_component(data, base + 8, comp)?;
        out.push(Vec3::new(x, y, z));
    }
    Ok(out)
}

fn read_accessor_vec2(doc: &Value, buffers: &[Vec<u8>], idx: u32) -> Result<Vec<Vec2>, IoError> {
    let (data, count, comp, stride, offset) = accessor_layout(doc, buffers, idx, "VEC2")?;
    if comp != 5126 {
        return Err(IoError(format!(
            "VEC2 accessor {idx} expects f32 (5126), got {comp}"
        )));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = offset + i * stride; // bounded by accessor_layout checked math
        let x = read_component(data, base, comp)?;
        let y = read_component(data, base + 4, comp)?;
        out.push(Vec2::new(x, y));
    }
    Ok(out)
}

fn read_accessor_scalar(doc: &Value, buffers: &[Vec<u8>], idx: u32) -> Result<Vec<u32>, IoError> {
    let (data, count, comp, stride, offset) = accessor_layout(doc, buffers, idx, "SCALAR")?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(read_component(data, offset + i * stride, comp)? as u32); // bounded by accessor_layout
    }
    Ok(out)
}

fn accessor_layout<'a>(
    doc: &Value,
    buffers: &'a [Vec<u8>],
    idx: u32,
    expected_type: &str,
) -> Result<(&'a [u8], usize, u32, usize, usize), IoError> {
    let acc = doc
        .get("accessors")
        .and_then(Value::as_array)
        .and_then(|a| a.get(idx as usize))
        .ok_or_else(|| IoError(format!("glTF accessor {idx} missing")))?;
    let count = usize::try_from(acc.get("count").and_then(Value::as_u64).unwrap_or(0))
        .map_err(|_| IoError(format!("glTF accessor {idx} count overflow")))?;
    if count > 16_000_000 {
        return Err(IoError(format!(
            "glTF accessor {idx} count exceeds safety limit"
        )));
    }
    let comp = acc
        .get("componentType")
        .and_then(Value::as_u64)
        .unwrap_or(5126) as u32;
    let ty = acc.get("type").and_then(Value::as_str).unwrap_or("SCALAR");
    if ty != expected_type {
        return Err(IoError(format!(
            "glTF accessor {idx} has type {ty}, expected {expected_type}"
        )));
    }
    let view_idx = usize::try_from(acc.get("bufferView").and_then(Value::as_u64).unwrap_or(0))
        .map_err(|_| IoError("glTF bufferView index overflow".into()))?;
    let view = doc
        .get("bufferViews")
        .and_then(Value::as_array)
        .and_then(|a| a.get(view_idx))
        .ok_or_else(|| IoError(format!("glTF bufferView {view_idx} missing")))?;
    let buf_idx = usize::try_from(view.get("buffer").and_then(Value::as_u64).unwrap_or(0))
        .map_err(|_| IoError("glTF buffer index overflow".into()))?;
    let bin = buffers
        .get(buf_idx)
        .ok_or_else(|| IoError(format!("glTF buffer {buf_idx} missing")))?;
    let view_off = usize::try_from(view.get("byteOffset").and_then(Value::as_u64).unwrap_or(0))
        .map_err(|_| IoError("glTF bufferView byteOffset overflow".into()))?;
    let view_len = match view.get("byteLength").and_then(Value::as_u64) {
        Some(n) => {
            usize::try_from(n).map_err(|_| IoError("glTF bufferView byteLength overflow".into()))?
        }
        None => bin.len().saturating_sub(view_off),
    };
    let view_end = view_off
        .checked_add(view_len)
        .filter(|&end| end <= bin.len())
        .ok_or_else(|| IoError(format!("glTF bufferView {view_idx} out of bounds")))?;
    let acc_off = usize::try_from(acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0))
        .map_err(|_| IoError("glTF accessor byteOffset overflow".into()))?;
    let stride = usize::try_from(view.get("byteStride").and_then(Value::as_u64).unwrap_or(0))
        .map_err(|_| IoError("glTF byteStride overflow".into()))?;
    let elem_size = match comp {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => return Err(IoError(format!("unsupported glTF componentType {comp}"))),
    };
    let comps = match ty {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        _ => return Err(IoError(format!("unsupported glTF accessor type {ty}"))),
    };
    let default_stride = elem_size * comps;
    if stride != 0 && stride < default_stride {
        return Err(IoError(format!(
            "glTF accessor {idx} byteStride {stride} is smaller than element size {default_stride}"
        )));
    }
    let stride = if stride == 0 { default_stride } else { stride };
    let offset = view_off
        .checked_add(acc_off)
        .ok_or_else(|| IoError("glTF accessor offset overflow".into()))?;
    if count > 0 {
        // Checked throughout: a crafted byteStride near usize::MAX must
        // be a typed error, never an overflow panic / wrapped bound.
        let last_end = (count - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(default_stride))
            .and_then(|n| offset.checked_add(n))
            .ok_or_else(|| IoError("glTF accessor size overflow".into()))?;
        if last_end > view_end {
            return Err(IoError(format!(
                "glTF accessor {idx} exceeds bufferView {view_idx}"
            )));
        }
    }
    Ok((&bin[..view_end], count, comp, stride, offset))
}

fn read_component(data: &[u8], offset: usize, comp: u32) -> Result<f32, IoError> {
    let n = match comp {
        5120 => data.get(offset).map(|&b| b as i8 as f32),
        5121 => data.get(offset).map(|&b| b as f32),
        5122 => data
            .get(offset..offset + 2)
            .map(|s| i16::from_le_bytes(s.try_into().unwrap()) as f32),
        5123 => data
            .get(offset..offset + 2)
            .map(|s| u16::from_le_bytes(s.try_into().unwrap()) as f32),
        5125 => data
            .get(offset..offset + 4)
            .map(|s| u32::from_le_bytes(s.try_into().unwrap()) as f32),
        5126 => data
            .get(offset..offset + 4)
            .map(|s| f32::from_le_bytes(s.try_into().unwrap())),
        _ => None,
    };
    n.ok_or_else(|| IoError("glTF accessor out of bounds".into()))
}

pub(crate) fn compute_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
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

fn push_vec3(
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    accessors: &mut Vec<Value>,
    vecs: &[Vec3],
    with_bounds: bool,
) -> u32 {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let start = bin.len();
    let mut min = Vec3::splat(f32::MAX);
    let mut max = Vec3::splat(f32::MIN);
    for v in vecs {
        bin.extend_from_slice(&v.x.to_le_bytes());
        bin.extend_from_slice(&v.y.to_le_bytes());
        bin.extend_from_slice(&v.z.to_le_bytes());
        if with_bounds {
            min = min.min(*v);
            max = max.max(*v);
        }
    }
    views.push(json!({ "buffer": 0, "byteOffset": start, "byteLength": bin.len() - start }));
    let mut acc = json!({
        "bufferView": views.len() - 1,
        "componentType": 5126,
        "count": vecs.len(),
        "type": "VEC3",
    });
    if with_bounds && !vecs.is_empty() {
        acc["min"] = json!([min.x, min.y, min.z]);
        acc["max"] = json!([max.x, max.y, max.z]);
    }
    accessors.push(acc);
    (accessors.len() - 1) as u32
}

fn push_vec2(
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    accessors: &mut Vec<Value>,
    vecs: &[Vec2],
) -> u32 {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let start = bin.len();
    for v in vecs {
        bin.extend_from_slice(&v.x.to_le_bytes());
        bin.extend_from_slice(&v.y.to_le_bytes());
    }
    views.push(json!({ "buffer": 0, "byteOffset": start, "byteLength": bin.len() - start }));
    accessors.push(json!({
        "bufferView": views.len() - 1,
        "componentType": 5126,
        "count": vecs.len(),
        "type": "VEC2",
    }));
    (accessors.len() - 1) as u32
}

fn push_indices(
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    accessors: &mut Vec<Value>,
    indices: &[u32],
) -> u32 {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let start = bin.len();
    let wide = indices.iter().any(|&i| i > u16::MAX as u32);
    if wide {
        for &i in indices {
            bin.extend_from_slice(&i.to_le_bytes());
        }
    } else {
        for &i in indices {
            bin.extend_from_slice(&(i as u16).to_le_bytes());
        }
    }
    views.push(json!({ "buffer": 0, "byteOffset": start, "byteLength": bin.len() - start }));
    accessors.push(json!({
        "bufferView": views.len() - 1,
        "componentType": if wide { 5125 } else { 5123 },
        "count": indices.len(),
        "type": "SCALAR",
    }));
    (accessors.len() - 1) as u32
}

fn as_f32(v: &Value) -> Option<f32> {
    v.as_f64().map(|n| n as f32)
}

fn as_vec3(v: &Value) -> Option<[f32; 3]> {
    let a = v.as_array()?;
    Some([as_f32(a.first()?)?, as_f32(a.get(1)?)?, as_f32(a.get(2)?)?])
}

fn as_vec4(v: &Value) -> Option<[f32; 4]> {
    let a = v.as_array()?;
    Some([
        as_f32(a.first()?)?,
        as_f32(a.get(1)?)?,
        as_f32(a.get(2)?)?,
        as_f32(a.get(3)?)?,
    ])
}

fn decode_base64(s: &str) -> Result<Vec<u8>, IoError> {
    const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::new();
    let mut acc = 0u32;
    let mut bits = 0;
    for b in s.bytes().filter(|b| !b.is_ascii_whitespace() && *b != b'=') {
        let val = TABLE
            .iter()
            .position(|&t| t == b)
            .ok_or_else(|| IoError("invalid base64".into()))? as u32;
        acc = (acc << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crafted_byte_stride_overflow_is_typed_error() {
        // count 3, byteStride near u64::MAX: (count-1)*stride must not
        // overflow-panic or wrap into a small in-bounds end.
        let doc = json!({
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36, "byteStride": u64::MAX - 3 }],
        });
        let buffers = vec![vec![0u8; 36]];
        let err = read_accessor_vec3(&doc, &buffers, 0).unwrap_err();
        assert!(
            err.0.contains("overflow") || err.0.contains("exceeds"),
            "{err:?}"
        );
        // Huge byteOffset likewise.
        let doc = json!({
            "accessors": [{ "bufferView": 0, "byteOffset": u64::MAX - 1, "componentType": 5126, "count": 1, "type": "VEC3" }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
        });
        assert!(read_accessor_vec3(&doc, &buffers, 0).is_err());
    }

    fn parse_glb_json(bytes: &[u8]) -> Value {
        assert!(bytes.len() >= 20 && &bytes[0..4] == b"glTF");
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        serde_json::from_slice(&bytes[20..20 + json_len]).unwrap()
    }

    #[test]
    fn glb_export_preserves_hierarchy_instancing_uvs_and_alignment() {
        let src = r#"
            scene "Mechanical" {
                camera main { pos [0, 1, 4]; target [0, 0.5, 0]; fov 40; }
                material gold { base [1.0, 0.77, 0.34]; metallic 1.0; roughness 0.2; }
                material lamp { emission [5.0, 4.0, 3.0]; }
                group "assembly" {
                    pos [1, 0, 0];
                    part "bolt" { mesh box 0.2 0.4 0.2; material gold; pos [-0.5, 0.2, 0]; }
                    instance "bolt" { pos [0.5, 0.2, 0]; }
                }
                part "bulb" { mesh box 0.4 0.1 0.4; material lamp; pos [0, 2.5, 0]; }
                light sun { type directional; direction [0, -1, 0]; power 2.0; }
            }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = umbra_scene::build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let compiled = umbra_scene::compile(&graph).unwrap();

        let path = std::env::temp_dir().join("umbra_gltf_hierarchy.glb");
        let path_str = path.to_string_lossy().to_string();
        export_glb(&compiled, &path_str).unwrap();

        let glb_bytes = std::fs::read(&path).unwrap();
        let doc_json = parse_glb_json(&glb_bytes);

        // Two instances of "bolt" share 1 glTF mesh + "bulb" = 2 glTF meshes total
        assert_eq!(doc_json["meshes"].as_array().unwrap().len(), 2);
        // Hierarchy preserved: "assembly" has 2 children
        let nodes = doc_json["nodes"].as_array().unwrap();
        let assembly = nodes.iter().find(|n| n["name"] == "assembly").unwrap();
        assert_eq!(assembly["children"].as_array().unwrap().len(), 2);
        assert_eq!(assembly["translation"], json!([1.0, 0.0, 0.0]));

        // Every bufferView starts on a 4-byte boundary and TEXCOORD_0 exists
        for view in doc_json["bufferViews"].as_array().unwrap() {
            assert_eq!(view["byteOffset"].as_u64().unwrap() % 4, 0);
        }
        for mesh in doc_json["meshes"].as_array().unwrap() {
            assert!(mesh["primitives"][0]["attributes"]["TEXCOORD_0"].is_u64());
        }

        // Round-trip import preserves triangles and UVs
        let imported = import_gltf(&path_str).unwrap();
        assert_eq!(imported.meshes.len(), 3);
        let total_tris: usize = imported.meshes.iter().map(|m| m.indices.len() / 3).sum();
        assert_eq!(total_tris, compiled.stats.triangles);
        assert!(imported
            .meshes
            .iter()
            .all(|m| m.uvs.len() == m.positions.len()));
        assert!(imported
            .meshes
            .iter()
            .any(|m| m.uvs.iter().any(|uv| uv.x > 0.5 || uv.y > 0.5)));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn gltf_hierarchical_node_and_base64_import() {
        let mut bin = Vec::new();
        let verts = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let uvs = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0];
        for v in verts {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let uv_offset = bin.len();
        for u in uvs {
            bin.extend_from_slice(&u.to_le_bytes());
        }
        let b64 = encode_base64(&bin);
        let doc = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [
                { "name": "parent", "translation": [2.0, 0.0, 0.0], "children": [1] },
                { "name": "tri", "mesh": 0, "translation": [0.0, 3.0, 0.0] }
            ],
            "meshes": [{
                "primitives": [{ "attributes": { "POSITION": 0, "TEXCOORD_0": 1 }, "mode": 4 }]
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": uv_offset },
                { "buffer": 0, "byteOffset": uv_offset, "byteLength": bin.len() - uv_offset }
            ],
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{b64}") }]
        });
        let path = std::env::temp_dir().join("umbra_gltf_hier.gltf");
        std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
        let imported = import_gltf(path.to_str().unwrap()).unwrap();
        assert_eq!(imported.meshes.len(), 1);
        assert_eq!(imported.meshes[0].positions[0], Vec3::new(2.0, 3.0, 0.0));
        assert_eq!(imported.meshes[0].positions[1], Vec3::new(3.0, 3.0, 0.0));
        assert_eq!(imported.meshes[0].normals.len(), 3);
        assert_eq!(imported.meshes[0].uvs[1], Vec2::new(1.0, 0.0));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn gltf_rejects_buffer_uri_path_traversal() {
        let doc = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 12, "uri": "../secret.bin" }]
        });
        let path = std::env::temp_dir().join("umbra_gltf_traversal.gltf");
        std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
        let err = import_gltf(path.to_str().unwrap()).unwrap_err();
        assert!(err.0.contains("unsafe glTF buffer URI"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn gltf_rejects_truncated_glb_and_oob_buffer_view() {
        let truncated = std::env::temp_dir().join("umbra_gltf_trunc.glb");
        std::fs::write(&truncated, b"glTF\x02\x00\x00\x00\x14\x00\x00\x00").unwrap();
        assert!(import_gltf(truncated.to_str().unwrap()).is_err());
        let _ = std::fs::remove_file(&truncated);

        let oob_doc = json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 4 }] }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 64 }],
            "buffers": [{ "byteLength": 12, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAA" }]
        });
        let oob_path = std::env::temp_dir().join("umbra_gltf_oob.gltf");
        std::fs::write(&oob_path, serde_json::to_vec(&oob_doc).unwrap()).unwrap();
        assert!(import_gltf(oob_path.to_str().unwrap()).is_err());
        let _ = std::fs::remove_file(&oob_path);
    }

    fn encode_base64(bytes: &[u8]) -> String {
        const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = *chunk.get(1).unwrap_or(&0) as u32;
            let b2 = *chunk.get(2).unwrap_or(&0) as u32;
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    #[test]
    fn glb_preserves_transmission_ior_and_clearcoat_extensions() {
        let src = r#"
            camera main { pos [0, 1, 4]; target [0, 0.5, 0]; }
            material glass { base [0.9, 0.98, 1.0]; roughness 0.04; transmission 0.92; ior 1.49; }
            material paint { base [0.8, 0.1, 0.1]; metallic 0.7; roughness 0.25; clearcoat 0.65; clearcoat_roughness 0.08; }
            part g { mesh sphere 0.5; material glass; pos [-0.8, 0.5, 0]; }
            part p { mesh box 0.8 0.8 0.8; material paint; pos [0.8, 0.5, 0]; }
            light sun { type directional; direction [0, -1, 0]; power 2.0; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = umbra_scene::build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let compiled = umbra_scene::compile(&graph).unwrap();

        let path = std::env::temp_dir().join(format!("umbra_gltf_ext_{}.glb", std::process::id()));
        let path_str = path.to_string_lossy().to_string();
        export_glb(&compiled, &path_str).unwrap();

        let json_doc = parse_glb_json(&std::fs::read(&path).unwrap());
        let exts = json_doc["extensionsUsed"].as_array().unwrap();
        assert!(exts.iter().any(|e| e == "KHR_materials_transmission"));
        assert!(exts.iter().any(|e| e == "KHR_materials_ior"));
        assert!(exts.iter().any(|e| e == "KHR_materials_clearcoat"));

        let imported = import_gltf(&path_str).unwrap();
        let imp_glass = imported
            .materials
            .iter()
            .find(|m| m.name == "glass")
            .unwrap();
        assert!((imp_glass.transmission - 0.92).abs() < 1e-4);
        assert!((imp_glass.ior - 1.49).abs() < 1e-4);
        let imp_paint = imported
            .materials
            .iter()
            .find(|m| m.name == "paint")
            .unwrap();
        assert!((imp_paint.clearcoat - 0.65).abs() < 1e-4);
        assert!((imp_paint.clearcoat_roughness - 0.08).abs() < 1e-4);

        let _ = std::fs::remove_file(&path);
    }
}
