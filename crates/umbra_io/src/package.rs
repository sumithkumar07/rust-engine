#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Component, Path};

use crate::zip_store::{read_stored_zip, write_stored_zip};
use crate::{sha256_hex, IoError};

#[derive(Clone, Debug)]
pub struct PackageReport {
    pub bundle_sha256: String,
    pub file_count: usize,
    pub bytes: usize,
}

fn is_safe_rel(path: &str) -> bool {
    let p = Path::new(path);
    !path.is_empty()
        && !p.is_absolute()
        && !p.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
}

/// Packs a `.umbra` scene script plus all referenced relative assets into a deterministic `.upkg` bundle with SHA-256 manifest.
pub fn pack_scene(script_path: &str, out_upkg: &str) -> Result<PackageReport, IoError> {
    let script = Path::new(script_path);
    let base_dir = script
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let source = std::fs::read(script)
        .map_err(|e| IoError(format!("cannot read script '{script_path}': {e}")))?;

    let mut files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    files.insert("scene.umbra".into(), source.clone());

    let text = std::str::from_utf8(&source)
        .map_err(|_| IoError("scene script is not valid UTF-8".into()))?;
    if let Ok(doc) = umbra_dsl::parse(text) {
        collect_doc_assets(&doc.statements, base_dir, &mut files)?;
    }

    let mut manifest_files = String::from("[\n");
    for (idx, (name, data)) in files.iter().enumerate() {
        let sha = sha256_hex(data);
        if idx > 0 {
            manifest_files.push_str(",\n");
        }
        manifest_files.push_str(&format!(
            "    {{\"path\": \"{name}\", \"sha256\": \"{sha}\", \"bytes\": {}}}",
            data.len()
        ));
    }
    manifest_files.push_str("\n  ]");
    let manifest = format!(
        "{{\n  \"schema\": \"umbra/package/v1\",\n  \"entry\": \"scene.umbra\",\n  \"files\": {manifest_files}\n}}\n"
    );
    files.insert("umbra_manifest.json".into(), manifest.into_bytes());

    let entries: Vec<(&str, &[u8])> = files
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    let archive = write_stored_zip(&entries);
    std::fs::write(out_upkg, &archive)
        .map_err(|e| IoError(format!("failed to write package '{out_upkg}': {e}")))?;

    Ok(PackageReport {
        bundle_sha256: sha256_hex(&archive),
        file_count: files.len(),
        bytes: archive.len(),
    })
}

fn collect_doc_assets(
    stmts: &[umbra_dsl::Statement],
    base_dir: &Path,
    files: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), IoError> {
    for stmt in stmts {
        for e in &stmt.entries {
            let is_asset_key = matches!(
                e.key.as_str(),
                "path"
                    | "hdri"
                    | "base_texture"
                    | "roughness_texture"
                    | "metallic_texture"
                    | "normal_texture"
                    | "emission_texture"
            );
            if is_asset_key {
                if let Some(rel) = e.value.as_str() {
                    if !is_safe_rel(rel) {
                        return Err(IoError(format!(
                            "referenced asset '{rel}' must be a safe relative path"
                        )));
                    }
                    let full = base_dir.join(rel);
                    if let Ok(bytes) = std::fs::read(&full) {
                        let norm = rel.replace('\\', "/");
                        files.insert(norm, bytes);
                    }
                }
            }
        }
        collect_doc_assets(&stmt.children, base_dir, files)?;
    }
    Ok(())
}

/// Verifies CRCs & SHA-256 digests of a `.upkg` bundle and unpacks entries into `dest_dir`.
pub fn verify_and_unpack(upkg_path: &str, dest_dir: &str) -> Result<PackageReport, IoError> {
    let bytes = std::fs::read(upkg_path)
        .map_err(|e| IoError(format!("cannot read package '{upkg_path}': {e}")))?;
    let bundle_sha256 = sha256_hex(&bytes);
    let entries = read_stored_zip(&bytes)?;
    let manifest_bytes = entries
        .iter()
        .find(|(n, _)| n == "umbra_manifest.json")
        .map(|(_, d)| d.clone())
        .ok_or_else(|| IoError("package missing umbra_manifest.json".into()))?;
    let manifest_text = std::str::from_utf8(&manifest_bytes)
        .map_err(|_| IoError("invalid UTF-8 manifest".into()))?;

    let dest = Path::new(dest_dir);
    std::fs::create_dir_all(dest)
        .map_err(|e| IoError(format!("cannot create unpack dir '{dest_dir}': {e}")))?;

    for (name, data) in &entries {
        if !is_safe_rel(name) {
            return Err(IoError(format!("unsafe package entry '{name}'")));
        }
        if name != "umbra_manifest.json" {
            let sha = sha256_hex(data);
            if !manifest_text.contains(&sha) {
                return Err(IoError(format!("SHA-256 verification failed for '{name}'")));
            }
        }
        let target = dest.join(name);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        std::fs::write(&target, data)
            .map_err(|e| IoError(format!("failed to unpack '{name}': {e}")))?;
    }

    Ok(PackageReport {
        bundle_sha256,
        file_count: entries.len(),
        bytes: bytes.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_and_verify_unpack_is_deterministic() {
        let dir = std::env::temp_dir().join("umbra_pkg_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let tex = dir.join("tex.png");
        crate::write_png_rgb(tex.to_str().unwrap(), 2, 2, &[255u8; 12]).unwrap();
        let script = dir.join("scene.umbra");
        std::fs::write(
            &script,
            r#"
            camera main { pos [0, 1, 3]; target [0, 0, 0]; }
            material m { base_texture "tex.png"; }
            part "p" { mesh plane 4; material m; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
            "#,
        )
        .unwrap();

        let pkg_a = dir.join("a.upkg");
        let pkg_b = dir.join("b.upkg");
        let ra = pack_scene(script.to_str().unwrap(), pkg_a.to_str().unwrap()).unwrap();
        let rb = pack_scene(script.to_str().unwrap(), pkg_b.to_str().unwrap()).unwrap();
        assert_eq!(ra.bundle_sha256, rb.bundle_sha256);
        assert_eq!(ra.file_count, 3);

        let unpacked = dir.join("unpacked");
        let ru = verify_and_unpack(pkg_a.to_str().unwrap(), unpacked.to_str().unwrap()).unwrap();
        assert_eq!(ru.bundle_sha256, ra.bundle_sha256);
        assert!(unpacked.join("scene.umbra").exists());
        assert!(unpacked.join("tex.png").exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
