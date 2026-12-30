#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt::Write as _;

use umbra_math::Vec3;
use umbra_scene::CompiledScene;

use crate::zip_store::write_stored_zip;
use crate::IoError;

const CONTENT_TYPES_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"#;

const RELS_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"#;

/// Exports compiled world-space scene triangles to a valid `.3mf` package (stored ZIP + 3D XML model).
pub fn export_3mf(scene: &CompiledScene, path: &str) -> Result<(), IoError> {
    let mut positions: Vec<Vec3> = Vec::new();
    let mut vmap: HashMap<[i64; 3], usize> = HashMap::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();

    let mut push_vert = |p: Vec3| -> usize {
        let key = [
            (p.x * 1e5).round() as i64,
            (p.y * 1e5).round() as i64,
            (p.z * 1e5).round() as i64,
        ];
        if let Some(&idx) = vmap.get(&key) {
            idx
        } else {
            let idx = positions.len();
            positions.push(p);
            vmap.insert(key, idx);
            idx
        }
    };

    if !scene.triangles.is_empty() {
        for tri in &scene.triangles {
            let a = push_vert(tri.v0);
            let b = push_vert(tri.v0 + tri.e1);
            let c = push_vert(tri.v0 + tri.e2);
            tris.push([a, b, c]);
        }
    } else {
        for inst in &scene.tlas.instances {
            if inst.singular {
                continue;
            }
            if let Some(blas) = scene.blases.get(inst.blas_id as usize) {
                for tri in &blas.tris {
                    let a = push_vert(inst.transform.transform_point(tri.v0));
                    let b = push_vert(inst.transform.transform_point(tri.v0 + tri.e1));
                    let c = push_vert(inst.transform.transform_point(tri.v0 + tri.e2));
                    tris.push([a, b, c]);
                }
            }
        }
    }

    let mut model = String::with_capacity(512 + positions.len() * 48 + tris.len() * 40);
    model.push_str(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="1" type="model">
      <mesh>
        <vertices>
"#,
    );
    for p in &positions {
        // Export Umbra meters -> standard 3MF millimeters (x 1000) or clean scaled meters.
        let _ = writeln!(
            model,
            "          <vertex x=\"{:.5}\" y=\"{:.5}\" z=\"{:.5}\"/>",
            p.x * 1000.0,
            p.y * 1000.0,
            p.z * 1000.0
        );
    }
    model.push_str("        </vertices>\n        <triangles>\n");
    for [a, b, c] in &tris {
        let _ = writeln!(
            model,
            "          <triangle v1=\"{a}\" v2=\"{b}\" v3=\"{c}\"/>"
        );
    }
    model.push_str(
        r#"        </triangles>
      </mesh>
    </object>
  </resources>
  <build>
    <item objectid="1"/>
  </build>
</model>
"#,
    );

    let archive = write_stored_zip(&[
        ("[Content_Types].xml", CONTENT_TYPES_XML.as_bytes()),
        ("_rels/.rels", RELS_XML.as_bytes()),
        ("3D/3dmodel.model", model.as_bytes()),
    ]);
    std::fs::write(path, &archive)
        .map_err(|e| IoError(format!("failed to write 3MF '{path}': {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use umbra_scene::{build_from_document, compile};

    #[test]
    fn exports_valid_3mf_package() {
        let src = r#"
            camera main { pos [0, 1, 3]; target [0, 0, 0]; }
            part "box" { mesh box 1 1 1; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, _) = build_from_document(&doc);
        let scene = compile(&graph).unwrap();
        let out = std::env::temp_dir().join("umbra_test_export.3mf");
        export_3mf(&scene, out.to_str().unwrap()).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        assert_eq!(&bytes[0..2], b"PK");
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("3D/3dmodel.model"));
        assert!(text.contains("<triangle "));
        let _ = std::fs::remove_file(&out);
    }
}
