//! Phase B proof: rigged remake: render the example 15-second animated short end-to-end
//! through the director layer (`umbra::movie`).
//!
//! ```bash
//! cargo run --release --example short -- [out_dir] [backend]
//! ffmpeg -framerate 12 -i <out_dir>/frames/frame_%04d.png \
//!   -c:v libx264 -pix_fmt yuv420p <out_dir>/short.mp4
//! ```
//!
//! Defaults: out_dir `short-out`, backend `cpu` (path-traced, denoised).
//! Use backend `raster` for a fast preview pass.

use std::path::PathBuf;

use umbra::{render_movie, Backend, Movie, RenderOptions, SceneOptions, Shot};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out_dir = PathBuf::from(args.first().map(String::as_str).unwrap_or("short-out"));
    let backend = args
        .get(1)
        .and_then(|name| Backend::from_name(name))
        .unwrap_or(Backend::Cpu);

    let scenes = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/short_rigged");
    let read = |name: &str| {
        std::fs::read_to_string(scenes.join(name))
            .unwrap_or_else(|e| panic!("cannot read example scene {name}: {e}"))
    };

    let movie = Movie::new(
        "The Little Robot and the Star (rigged)",
        12,
        vec![
            Shot::new("opening", read("shot1_opening.umbra"), 0..=59)
                .with_camera_note("wide, slow dolly; robot walks in, star falls"),
            Shot::new("closeup", read("shot2_closeup.umbra"), 0..=59)
                .with_camera_note("close-up push-in; robot lifts the star"),
            Shot::new("finale", read("shot3_finale.umbra"), 0..=59)
                .with_camera_note("wide pull-back; star rises back to the sky"),
        ],
    );

    let render_opts = RenderOptions {
        backend: Some(backend),
        denoise: backend == Backend::Cpu,
        ..Default::default()
    };
    let out = render_movie(&movie, &SceneOptions::default(), &render_opts, &out_dir)
        .unwrap_or_else(|e| panic!("movie render failed: {}", e.message()));

    println!(
        "{}: {} frames @ {} fps = {:.1}s, rendered in {} ms",
        out.title, out.total_frames, out.fps, out.duration_seconds, out.total_duration_ms
    );
    for shot in &out.shots {
        println!(
            "  shot {:<8} frames {}..={} backend {} in {} ms",
            shot.name,
            shot.first_frame,
            shot.first_frame + shot.frames.len() as u64 - 1,
            shot.backend,
            shot.duration_ms
        );
    }
    println!("manifest: {}", out.manifest_path.display());
    println!(
        "assemble: ffmpeg -framerate {} -i {}/frames/frame_%04d.png -c:v libx264 -pix_fmt yuv420p {}/short.mp4",
        out.fps,
        out_dir.display(),
        out_dir.display()
    );
}
