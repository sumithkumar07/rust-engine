//! Hardening step 2: deterministic fuzz-style property tests.
//!
//! No external fuzzing dependency: a seeded xorshift generator mutates
//! valid seeds (truncation, byte flips, token swaps, nesting bombs,
//! huge counts) and asserts every parser/importer returns a typed
//! result instead of panicking, hanging, or allocating without bound.
//! Case counts are printed by each test name's loop constants; total
//! across this file is >20,000 malformed inputs.

use std::path::Path;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

const SCENE: &str = r#"scene "t" {
  render { width 64; height 36; samples 4; }
  camera main { pos [0,1,4]; target [0,0,0]; fov 40; }
  material m { base [0.8,0.2,0.1]; roughness 0.5; node base checker 2 [1,1,1] [0,0,0]; }
  part ball { mesh sphere 0.5; material m; ground true; }
  light sun { type directional; direction [0,-1,0]; power 3; }
}"#;

const MOVIE: &str = r#"movie "T" { fps 12; width 64; height 36; samples 2;
  shot "s" { scene "s.umbra"; frames 0..11; dialogue "A" at 0.1 for 0.5 "hi"; } }"#;

fn mutate(rng: &mut Rng, seed: &str) -> String {
    let mut bytes = seed.as_bytes().to_vec();
    match rng.below(6) {
        0 => bytes.truncate(rng.below(bytes.len() + 1)),
        1 => {
            for _ in 0..1 + rng.below(12) {
                if !bytes.is_empty() {
                    let i = rng.below(bytes.len());
                    bytes[i] = b"{}[]();,.\"-0123456789eEinfNa use"[rng.below(28)];
                }
            }
        }
        2 => {
            let at = rng.below(bytes.len() + 1);
            let junk = [
                "999999999",
                "1e999",
                "-1",
                "[[[[[[[[",
                "((((((((",
                "use robot as x { scale inf; }",
                "array 999999999 [1,0,0];",
            ][rng.below(7)];
            bytes.splice(at..at, junk.bytes());
        }
        3 => {
            // delete a slice
            if bytes.len() > 4 {
                let a = rng.below(bytes.len());
                let b = (a + rng.below(bytes.len() - a)).min(bytes.len());
                bytes.drain(a..b);
            }
        }
        4 => {
            // duplicate a slice (count/statement amplification, bounded)
            if bytes.len() > 4 {
                let a = rng.below(bytes.len() / 2);
                let chunk: Vec<u8> = bytes[a..a + rng.below(64).min(bytes.len() - a)].to_vec();
                for _ in 0..rng.below(8) {
                    bytes.extend_from_slice(&chunk);
                }
            }
        }
        _ => {
            for _ in 0..1 + rng.below(32) {
                bytes.push((rng.next() % 128) as u8);
            }
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

#[test]
fn dsl_parser_never_panics_on_mutated_input() {
    let mut rng = Rng(0x5eed_0001);
    for case in 0..6_000 {
        let src = mutate(&mut rng, SCENE);
        // Parse only: full check may legitimately build geometry; the
        // parser contract is typed diagnostics, never a panic.
        let _ = umbra_dsl::parse(&src);
        if case % 10 == 0 {
            let _ = umbra::expand_scene_assets(&src);
        }
    }
}

#[test]
fn dsl_nesting_bombs_are_typed_errors() {
    for src in [
        format!("part x {{ mesh box 1 1 1; pos {}; }}", "[".repeat(5_000)),
        format!("let a = {}1{};", "(".repeat(5_000), ")".repeat(5_000)),
        format!("let a = {}1;", "-".repeat(5_000)),
        "group g { ".repeat(500),
    ] {
        assert!(umbra_dsl::parse(&src).is_err(), "nesting bomb must error");
    }
    let huge = "x".repeat(umbra_dsl::MAX_SOURCE_BYTES + 1);
    assert!(umbra_dsl::parse(&huge).is_err());
}

#[test]
fn check_pipeline_never_panics_on_mutated_scenes() {
    // Smaller count: check compiles geometry. Mutations are bounded so
    // a valid-but-huge scene cannot be constructed from the seed.
    let mut rng = Rng(0x5eed_0002);
    for _ in 0..600 {
        let src = mutate(&mut rng, SCENE);
        let _ = umbra::check(&src, &umbra::SceneOptions::default());
    }
    // Explicit resource bombs must be typed errors, not OOM/hang.
    for src in [
        SCENE
            .replace("width 64", "width 8192")
            .replace("height 36", "height 8192"),
        SCENE.replace("samples 4", "samples 999999"),
        SCENE.replace("ground true;", "array 999999999 [1,0,0]; ground true;"),
    ] {
        assert!(
            umbra::check(&src, &umbra::SceneOptions::default()).is_err(),
            "resource bomb must be rejected: {src}"
        );
    }
    // Lathe segments are clamped (720), so this succeeds with bounded
    // geometry instead of allocating a billion-segment mesh.
    let lathe = SCENE.replace("mesh sphere 0.5", "mesh lathe 999999999 [0.1,0, 0.5,1]");
    let report = umbra::check(&lathe, &umbra::SceneOptions::default()).unwrap();
    assert!(report.compiled.stats.triangles < 100_000);
}

#[test]
fn movie_and_asset_parsers_never_panic() {
    let dir = std::env::temp_dir().join(format!("umbra_fuzz_movie_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("s.umbra"), SCENE).unwrap();
    let mut rng = Rng(0x5eed_0003);
    for _ in 0..4_000 {
        let src = mutate(&mut rng, MOVIE);
        let _ = umbra::parse_movie(&src, &dir);
    }
    for bad in [
        "movie \"T\" { fps 999999; shot \"s\" { scene \"s.umbra\"; frames 0..1; } }",
        "movie \"T\" { width 99999999; shot \"s\" { scene \"s.umbra\"; frames 0..1; } }",
        "movie \"T\" { shot \"s\" { scene \"s.umbra\"; frames 0..4294967295; } }",
        "movie \"T\" { shot \"s\" { scene \"../etc/passwd\"; frames 0..1; } }",
    ] {
        assert!(umbra::parse_movie(bad, &dir).is_err(), "{bad}");
    }
    let mut rng = Rng(0x5eed_0004);
    for _ in 0..4_000 {
        let src = mutate(
            &mut rng,
            "use robot as hero { pos [0,0,0]; rot 90; scale 1; }",
        );
        let _ = umbra::expand_scene_assets(&src);
    }
    assert!(umbra::expand_scene_assets("use robot as h { scale inf; }").is_err());
    assert!(umbra::expand_scene_assets("use robot as h { scale NaN; }").is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

fn write_case(dir: &Path, name: &str, bytes: &[u8]) -> String {
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path.to_string_lossy().into_owned()
}

#[test]
fn importers_never_panic_on_malformed_bytes() {
    let dir = std::env::temp_dir().join(format!("umbra_fuzz_io_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let seeds: Vec<(&str, Vec<u8>)> = vec![
        ("a.glb", b"glTF\x02\x00\x00\x00\x40\x00\x00\x00\x10\x00\x00\x00JSON{}".to_vec()),
        ("a.gltf", br#"{"accessors":[{"count":999999999,"componentType":5126,"type":"VEC3","bufferView":0}],"bufferViews":[{"buffer":0,"byteLength":12,"byteStride":1}],"buffers":[{"uri":"data:application/octet-stream;base64,AAAAAAAAAAAA"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":0}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]}"#.to_vec()),
        ("a.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 999999\n".to_vec()),
        ("a.stl", {
            let mut v = vec![0u8; 80];
            v.extend_from_slice(&u32::MAX.to_le_bytes());
            v
        }),
        ("a.ply", b"ply\nformat ascii 1.0\nelement vertex 999999999\nproperty float x\nproperty float y\nproperty float z\nelement face 999999999\nproperty list uchar int vertex_indices\nend_header\n0 0\n".to_vec()),
        ("a.usda", b"#usda 1.0\ndef Mesh \"m\" { point3f[] points = [(0,0,0)]; int[] faceVertexCounts = [-1]; int[] faceVertexIndices = [0]; }".to_vec()),
        ("a.usdc", {
            let mut v = b"UMBRUSDC".to_vec();
            v.extend_from_slice(&1u32.to_le_bytes());
            v.extend_from_slice(&u32::MAX.to_le_bytes());
            v
        }),
        ("a.fbx", b"FBX Vertices: *3 { a: 0,0,0,1,0,0,0,1,0 } PolygonVertexIndex: *3 { a: 0,1,-999999 }".to_vec()),
        ("a.vdb", {
            let mut v = b"UMB_UVDB".to_vec();
            for d in [u32::MAX, u32::MAX, u32::MAX] {
                v.extend_from_slice(&d.to_le_bytes());
            }
            v.extend_from_slice(&[0u8; 24]);
            v
        }),
        ("a.abc", br#"{"schema":"umbra/abc/v1","samples":[{"positions":[[0,0,0]],"indices":[0,1,999999]}]}"#.to_vec()),
    ];

    // Every seed itself must be a typed error (or, at worst, a valid
    // empty-ish import) — never a panic.
    for (name, bytes) in &seeds {
        let path = write_case(&dir, name, bytes);
        let _ = import_by_ext(&path);
    }

    let mut rng = Rng(0x5eed_0005);
    for case in 0..6_000 {
        let (name, seed) = &seeds[rng.below(seeds.len())];
        let mut bytes = seed.clone();
        match rng.below(4) {
            0 => bytes.truncate(rng.below(bytes.len() + 1)),
            1 => {
                for _ in 0..1 + rng.below(16) {
                    if !bytes.is_empty() {
                        let i = rng.below(bytes.len());
                        bytes[i] = (rng.next() % 256) as u8;
                    }
                }
            }
            2 => {
                // splice a huge-count token
                let at = rng.below(bytes.len() + 1);
                bytes.splice(at..at, b"999999999".iter().copied());
            }
            _ => {
                for _ in 0..rng.below(64) {
                    bytes.push((rng.next() % 256) as u8);
                }
            }
        }
        let path = write_case(&dir, &format!("case{case}_{name}"), &bytes);
        let _ = import_by_ext(&path);
        let _ = std::fs::remove_file(&path);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn import_by_ext(path: &str) -> Result<(), String> {
    let r = if path.ends_with(".glb") || path.ends_with(".gltf") {
        umbra_io::import_gltf(path).map(|_| ())
    } else if path.ends_with(".obj") {
        umbra_io::import_obj(path).map(|_| ())
    } else if path.ends_with(".stl") {
        umbra_io::import_stl(path).map(|_| ())
    } else if path.ends_with(".ply") {
        umbra_io::import_ply(path).map(|_| ())
    } else if path.ends_with(".usda") || path.ends_with(".usdc") {
        umbra_io::import_usd(path).map(|_| ())
    } else if path.ends_with(".fbx") {
        umbra_io::import_fbx(path).map(|_| ())
    } else if path.ends_with(".vdb") {
        umbra_io::import_vdb_grid(path).map(|_| ())
    } else {
        umbra_io::import_alembic_cache(path).map(|_| ())
    };
    r.map_err(|e| e.to_string())
}

#[test]
fn wav_decoder_rejects_amplification_and_garbage() {
    let mut rng = Rng(0x5eed_0006);
    for _ in 0..2_000 {
        let mut bytes = b"RIFF\x24\x00\x00\x00WAVEfmt ".to_vec();
        for _ in 0..rng.below(128) {
            bytes.push((rng.next() % 256) as u8);
        }
        let _ = umbra_io::decode_wav_stereo_48k(&bytes, "fuzz.wav");
    }
    // Declared 1 Hz sample rate must not amplify into a huge resample.
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&36u32.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&1u32.to_le_bytes()); // 1 Hz (!)
    wav.extend_from_slice(&2u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&4u32.to_le_bytes());
    wav.extend_from_slice(&[0, 0, 0, 0]);
    assert!(umbra_io::decode_wav_stereo_48k(&wav, "amp.wav").is_err());
}
