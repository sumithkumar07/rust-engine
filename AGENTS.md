# Umbra — Agent Usage Contract

Umbra is a pure-headless, deterministic Rust 3D engine built for AI agents.
There is no GUI and no editor. The loop is:

**write -> check -> read diagnostics -> render/export -> inspect -> iterate**

## Use it as a library (preferred for Rust agents)

Depend on the single facade crate `umbra` (in `crates/umbra`). Do not depend
on the internal crates (`umbra_dsl`, `umbra_scene`, `umbra_render`, …); they
are implementation details and may change.

```toml
[dependencies]
umbra = { git = "https://github.com/sumithkumar07/rust-engine" }
```

```rust
let scene = std::fs::read_to_string("scene.umbra")?;
let opts = umbra::SceneOptions::default();

// 0. Live DSL/CLI spec, generated from the parser tables (<900 tokens).
let spec = umbra::spec();

// 1. Check first. Never render a scene you have not checked.
//    Err carries structured diagnostics; Ok carries diagnostics + spatial audit.
let report = match umbra::check(&scene, &opts) {
    Ok(r) => r,
    Err(e) => {
        for d in e.diagnostics() {
            // d.code (stable, e.g. "SCN001"), d.span.line/column,
            // d.message, d.hint (often lists the valid choices)
            eprintln!("{}[{}] {}:{} {}", d.severity, d.code, d.span.line, d.span.column, d.message);
        }
        std::process::exit(e.exit_code()); // fix the script using the hints, then check again
    }
};
let _audit = &report.audit; // per-part coverage/visibility, penetration warnings

// 2. Render a preview for visual inspection (denoised; raw previews are noisy).
let render_opts = umbra::RenderOptions { denoise: true, ..umbra::RenderOptions::preview() };
let render = umbra::render(&scene, &opts, &render_opts).map_err(|e| e.message())?;
let _quality = &render.quality; // luminance/coverage oracle; strict mode gates on it

// 3. Export for other tools (Blender, UE5, web viewers).
let export = umbra::export(&scene, &opts, umbra::ExportFormat::Glb, std::path::Path::new("scene.glb"))
    .map_err(|e| e.message())?;
println!("{} bytes, sha256 {}", export.bytes, export.sha256);
```

All fallible calls return `Result<_, umbra::UmbraError>`; the error carries
`diagnostics()`, `exit_code()`, and `message()` (it does not implement
`std::error::Error`, so map it explicitly as above). `SceneOptions { strict: true, .. }` turns
spatial-audit and render-quality findings into errors. File-based variants
(`check_file`, `render_file`, `render_to_png`, `render_frames`, `export_file`,
`pack`) resolve
relative asset paths against the scene file's directory, sandboxed so paths
cannot escape it.

## Make a movie (director layer)

Umbra's direction is the engine agents make movies in. The thin director
layer is `umbra::movie`: a `Movie` is ordered `Shot`s; each shot is one DSL
scene (modeling + `animate` keyframes + camera) plus an inclusive frame
range. A cut is simply the next shot's scene.

```rust
let opening_scene = std::fs::read_to_string("shot1.umbra")?;
let closeup_scene = std::fs::read_to_string("shot2.umbra")?;
let movie = umbra::Movie::new("My Short", 12, vec![
    umbra::Shot::new("opening", opening_scene, 0..=59)
        .with_camera_note("wide, slow dolly"),
    umbra::Shot::new("closeup", closeup_scene, 0..=59),
]);
let out = umbra::render_movie(&movie, &opts, &render_opts, std::path::Path::new("short-out"))
    .map_err(|e| e.message())?;
// out.shots[i].frames, out.total_frames, out.manifest_path (umbra/movie/v1)
```

`render_movie` validates the movie (`MOV*` diagnostics), checks **every**
shot before rendering anything (fail fast; diagnostics name the shot),
writes globally numbered `frames/frame_0000.png` … plus `manifest.json`
(per-frame sha256 + timings). Assemble video with ffmpeg, or render a
single scene straight to `.mp4` via `--frames A:B --fps N -o movie.mp4`
(external ffmpeg on PATH). Movie DSL features: easing curves
(`linear|step|ease_in|ease_out|smooth|bounce`), animated lights/materials,
camera/light `track` + auto-focus, `subdiv`/`tube`/`taper`/`bend`/
`cyclorama`, `--shutter` motion blur, `--storyboard N` contact sheets.
Working example: `examples/short/` (15 s, 3 shots) via
`cargo run --release --example short -- short-out cpu`.
Characters (Phase B): declare `character "robot" { height 1.9; leg 0.8;
arm 0.7; pos [0,0,0]; rot [0,90,0]; }` for the standard biped rig
(root/hips/spine/chest/neck/head/shoulder/elbow/wrist_l/r/hip/knee/ankle_l/r),
attach parts rigidly with `attach "robot.shoulder_r"` (pos = offset from
the joint, so limbs pivot at the shoulder/hip), and place clips by intent:
`play "robot" { clip walk; from 0; to 59; speed 0.8; move [3.05,0,0]; }`
then `play "robot" { clip wave; from 60; to 83; crossfade 6; }`.
Clips: idle, walk, wave, point, lift, look_at (yaw/pitch params).
Diagnostics `CHR*`: unknown character/clip/joint, overlapping clips,
foot-slide warning. Working example: `examples/short_rigged/`.
Asset library (Phase C): `use robot|alien|star|tree|cottage|lamp|rock|signpost|set_day|set_night as <name> { pos [x,y,z]; rot yaw; scale s; color [r,g,b]; }`
inside any scene; characters are rigged, so `play "<name>" { clip walk; ... }`
works immediately. Movie DSL: one `.movie` file with shots + timed dialogue,
rendered end-to-end (burned subtitles scaled to output height, sidecar
`.srt`, muxed audio mixing every shot's scene `audio` tracks with dialogue,
loudness-normalized together; user WAV per line via `audio "line.wav"`, else
placeholder tones — not speech): `umbra movie film.movie -o film.mp4 --json`
(progress events on stderr — structured `umbra/progress/v1` lines in JSON
mode; `--resume` reuses existing valid frame PNGs). Example:
`examples/lost_lamp/`. Single-render `render scene.umbra -o mix.wav` mixes
the full scene audio timeline without rendering an image.
AI-Director Steps 1-3: scene `audio` tracks (WAV clip / synth, loudness-
normalized mixer, `-o mix.wav`), `overlay` title/subtitle/fade/bars,
`mesh sdf` sculpting, `physics dynamic|static` rigid bodies, particle
`emitter` blocks, 2-bone `ik` chains (biped preset: arm_l/r, leg_l/r —
`animate "<char>.arm_r" { pos F [x,y,z]; }`), squash morphs.
Honest scope: no facial/lip-sync, cloth, or TTS yet; GPU temporal
denoise/parity unverified on real GPU hardware.
Step 4 neural rendering (experimental): `--neural` / `--upscale 1|2`
(CLI, MCP/worker args, DSL `render { neural true; upscale 2; }`,
facade `RenderOptions { neural, upscale }`) runs an embedded
~1.39 MB neural denoiser / 2x super-resolution. GPU backend + adapter
= WGSL inference with temporal history (author RTX 3050 numbers
unverified); CPU backend or no adapter = pure-Rust CPU inference with
the same weights (deterministic, stateless per frame, much slower —
budget seconds per preview frame); raster backends and <8px frames
fall back to À-Trous. `--upscale 2` implies neural and traces at half
resolution (quarter rays); other upscale values are a usage error.
Off by default; telemetry reports `neural`/`upscale` and the actual
`backend` used. Below 16 spp a `RND006` warning fires: dense/dark
unseen scenes keep grain and lifted blacks at low spp (limit test);
use 16+ spp there. Overlay text scales with the upscale factor so it
keeps its relative size. Weights provenance:
crates/umbra_gpu/weights/README.md.
Materials: procedural nodes inside a material block —
`node base marble 3 [0.92,0.88,0.82] [0.25,0.42,0.58];`
`node base checker|noise|voronoi <scale> [r,g,b] [r,g,b];`
`node roughness|metallic noise <scale> <min> <max>;`
`node base ramp <scale> <t> [r,g,b] ...;`
`node base fresnel <ior> [r,g,b] [r,g,b]; node bump noise <scale> <amt>;`
plus `clearcoat`/`clearcoat_roughness` (0..1) and
`environment { hdri "sky.exr"; strength 1.0; }` (sandboxed relative path).
Feature status (solid vs experimental: VDB library-only, Python/plugin
untested, GPU unverified): docs/FEATURES.md.

## Use it as a CLI (any language)

```bash
cargo run --release --bin umbra -- check  scene.umbra --json
cargo run --release --bin umbra -- render scene.umbra --preview --denoise -o preview.png --json
cargo run --release --bin umbra -- export scene.umbra --format glb -o scene.glb --json
cargo run --release --bin umbra -- info   scene.umbra --json
cargo run --release --bin umbra -- pack   scene.umbra -o scene.upkg --json
cargo run --release --bin umbra -- batch  a.umbra b.umbra -o out_dir --json
cargo run --release --bin umbra -- spec   --json
cargo run --release --bin umbra -- render scene.umbra --frames 0:59 --storyboard 6 -o board.png --json
cargo run --release --bin umbra -- render scene.umbra --frames 0:59 --fps 12 -o movie.mp4 --json # needs ffmpeg on PATH
cargo run --release --bin umbra -- movie  film.movie -o film.mp4 --json # shots+dialogue -> MP4, needs ffmpeg
cargo run --release --bin umbra -- mcp    # stdio MCP server, 7 tools: umbra_spec/check/render/render_sequence/storyboard/movie/export (render/storyboard return PNG image blocks)
cargo run --release --bin umbra -- worker # persistent worker, keeps GPU state warm
```

With `--json`, stdout is exactly one JSON object (`umbra/report/v1`), nothing
else. Human diagnostics go to stderr. See [docs/CLI.md](docs/CLI.md) for the
full schema and [docs/DSL.md](docs/DSL.md) for the scene language.

## Rules for agents

- **Check before render.** `check` never writes files. Fix every error
  diagnostic before rendering; warnings are allowed.
- **Read diagnostics, don't guess.** Codes are stable (`DSL*` syntax,
  `SCN*` scene/references, `GEO*` geometry, `MAT*` materials, `IO*` files,
  `RND*` render). Spans point at the exact line/column; hints often list the
  valid names (e.g. available materials). Use them to self-correct.
- **Exit codes / `UmbraError::exit_code` are hard signals:** 0 ok, 1 validation,
  2 parse, 3 I/O, 4 render, 5 invalid usage.
- **Determinism:** with a fixed `seed`, identical scripts produce
  byte-identical PNGs and exports across runs on the same backend (CPU
  backend verified byte-identical across Windows/Linux for the Cornell
  example; do not expect CPU/GPU byte parity). Compare `output_sha256` to
  verify nothing changed.
- **Preview first, presets not guesses:** `--quality preview|draft|final`
  (facade `RenderOptions::quality(QualityPreset::…)`, MCP `quality` arg,
  `.movie` `quality` key) bundles resolution+samples+denoise: preview
  480x270/16spp, draft 960x540/32spp, final 1280x720/128spp. Explicit
  width/height/samples override a preset. `--preview` remains the legacy
  480x270/16spp flag. For animation at preview/draft spp use
  `--seed-mode stable` (same seed every frame) to avoid temporal noise
  boiling; `temporal` (default) decorrelates noise per frame. Measured
  preset/sequence costs: docs/BENCHMARKS.md (`cargo run --release
  --example bench`).
- **Backends:** `cpu` (deterministic path tracer, default), `raster` (fast
  CPU rasterizer, lighting differs from path tracer — framing/blocking
  preview, not look-development), `gpu` / `gpu-raster` (headless wgpu;
  tries a hardware adapter first, then a wgpu software fallback adapter,
  and fails cleanly with `RND003` only when neither exists — a fallback
  adapter is much slower and is not GPU performance evidence).
- **Long MCP jobs:** `umbra_render_sequence` and `umbra_movie` report
  per-frame progress when the client supplies `_meta.progressToken`.
  Cancellation takes effect between frames. Completed sequence frames are
  returned with their hashes; movie frames are retained and can be reused by
  calling `umbra_movie` with `resume: true`. A single still render cannot be
  interrupted mid-frame.
- **Strict means one thing everywhere:** `strict: true` / `--strict`
  applies the same spatial-audit gate (penetration, camera-inside-solid,
  nothing visible, truncated audit) plus render-quality gate in check,
  render, frame sequences, storyboard, and movie — same scene, same
  verdict. Non-strict, those spatial findings are `SCN008` warnings in
  top-level diagnostics (status `warning`), because assembled parts
  legitimately interpenetrate; strict is the opt-in hard gate and
  tolerates intentional contact up to 0.1 m penetration depth (wall
  corners, seated bolts), rejecting only deeper interpenetration.
  Non-strict reports cap penetration warnings at the deepest 20 plus a
  summary (intentional intra-asset contact is omitted); JSON audit
  parts/issues are capped with explicit `*_total`/`*_truncated` counts.
  The library audit and strict verdict stay complete and exact.
- **Emitter lights are grouped:** each emissive mesh is one mesh light
  sampled area-proportionally on CPU (light count scales with emissive
  meshes, not triangles). The GPU path still expands groups to
  per-triangle lights internally. `--restir` is single-point RIS
  candidate resampling, not temporal/spatial ReSTIR; the sky is a
  stylised analytic model, not a physical atmosphere.
- **Formats:** `glb`, `obj`, `stl`, `usda`, `ply`, `fbx` target
  standard open interchange (fbx = 7.4 ASCII mesh subset); `3mf` export is
  experimental. `usdc` and `abc`
  are Umbra-specific container subsets, not OpenUSD Crate / Alembic Ogawa.
  Do not claim otherwise.
- **Assets are sandboxed:** `import`/texture paths must be relative and stay
  inside the scene directory. No `..`, no absolute paths.
- **Honest scope:** Umbra is not Blender or UE5 and does not try to be. It is
  the headless, deterministic, agent-drivable subset: procedural/CSG scenes,
  path-traced stills, animation frames, and interchange export. Known gaps
  are listed in [docs/PLAN.md](docs/PLAN.md).

## Developing Umbra itself

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Keep the facade API in `crates/umbra` small and stable; put new capability in
the internal crates and expose it through the facade deliberately. Every
behavior change needs a test. Diagnostics must stay deterministic (sort
anything built from hash-map iteration).
