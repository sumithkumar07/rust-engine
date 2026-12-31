//! Benchmark harness (hardening step 1). See docs/BENCHMARKS.md.
//!
//! Run from the repo root:
//!   cargo run --release --example bench
//!   cargo run --release --example bench -- --quick   (skip final preset)
//!
//! Times check, preview/draft/final presets, raster, and sequences on
//! the audit scenes. Numbers are machine-specific; record them with
//! the machine labelled, never as universal claims.

use std::path::{Path, PathBuf};
use std::time::Instant;

use umbra::{
    check, render, render_frames, Backend, QualityPreset, RenderOptions, SceneOptions, SeedMode,
};

fn timeit(label: &str, runs: usize, mut f: impl FnMut()) {
    let mut times = Vec::new();
    for _ in 0..runs {
        let t = Instant::now();
        f();
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let best = times.iter().copied().fold(f64::INFINITY, f64::min);
    println!("{label:<52} best {best:>9.1} ms   runs {times:.1?}");
}

fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let scenes: [(&str, &str); 4] = [
        ("cornell", "examples/cornell.umbra"),
        ("mechanical", "examples/mechanical.umbra"),
        ("rigged shot1", "examples/short_rigged/shot1_opening.umbra"),
        ("lost lamp shot3", "examples/lost_lamp/shot3_closeup.umbra"),
    ];
    println!(
        "umbra bench ({} mode)",
        if quick { "quick" } else { "full" }
    );
    for (name, rel) in scenes {
        let path = root.join(rel);
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let opts = SceneOptions {
            base_dir: Some(path.parent().unwrap_or(Path::new(".")).to_path_buf()),
            ..Default::default()
        };
        println!("-- {name} ({rel})");
        timeit("  check", 3, || {
            let _ = check(&source, &opts);
        });
        timeit("  preview preset cpu (480x270/16spp)", 2, || {
            let _ = render(
                &source,
                &opts,
                &RenderOptions::quality(QualityPreset::Preview),
            );
        });
        timeit("  preview raster (480x270)", 3, || {
            let _ = render(
                &source,
                &opts,
                &RenderOptions {
                    backend: Some(Backend::Raster),
                    ..RenderOptions::quality(QualityPreset::Preview)
                },
            );
        });
        if !quick {
            timeit("  draft preset cpu (960x540/32spp)", 1, || {
                let _ = render(
                    &source,
                    &opts,
                    &RenderOptions::quality(QualityPreset::Draft),
                );
            });
            timeit("  final preset cpu (1280x720/128spp)", 1, || {
                let _ = render(
                    &source,
                    &opts,
                    &RenderOptions::quality(QualityPreset::Final),
                );
            });
        }
        // Sequences: raster 24f (compile/audit overhead visible) and
        // cpu preview 12f stable-seed.
        let dir = std::env::temp_dir().join("umbra_bench_frames");
        let _ = std::fs::create_dir_all(&dir);
        timeit("  sequence raster 24f 480x270", 2, || {
            let _ = render_frames(
                &source,
                &opts,
                &RenderOptions {
                    backend: Some(Backend::Raster),
                    ..RenderOptions::quality(QualityPreset::Preview)
                },
                0..=23,
                &dir.join("f_{frame}.png"),
            );
        });
        timeit("  sequence cpu preview 12f stable seed", 1, || {
            let _ = render_frames(
                &source,
                &opts,
                &RenderOptions {
                    seed_mode: SeedMode::Stable,
                    ..RenderOptions::quality(QualityPreset::Preview)
                },
                0..=11,
                &dir.join("f_{frame}.png"),
            );
        });
    }
}
