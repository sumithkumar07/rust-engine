# Umbra v1

Pure-headless, deterministic Rust 3D engine designed for AI agents (`write -> check -> render/export -> inspect`), licensed under [Apache-2.0](LICENSE).

## What Umbra v1 Does

- **Procedural, Movie & CSG Scene Engine:** `.umbra` DSL with `let` variables, arithmetic expressions (`+ - * /`), spatial alignment (`on "<part>.<face>"`, `ground`), span-tracked diagnostics (`DSL*`/`SCN*`/`MAT*`/`GEO*`), spatial/visibility audit (`umbra check --json`), parametric primitives, `cyclorama` studio cove, 3D Catmull-Rom spline `tube`, `extrude`, `lathe`/`revolve`, Catmull-Clark `subdiv 1..3`, `bevel`, `taper`, `bend`, `array`/`radial_array`, `mirror`, deterministic BSP + T-junction CSG (`union`/`subtract`/`intersect`), mesh repair, printability checks, procedural `MaterialGraph`, keyframe animation (`--frame`, `--frames`, `--storyboard`, `--shutter`, `--fps`) with easing (`linear|step|ease_in|ease_out|smooth|bounce`), `track` cameras/lights with auto-focus, animated lights & materials, and 4-bone auto-skinning + morph targets.
- **Deterministic Rendering:**
  - `CpuPathTracer` (`--backend cpu`): zero-GPU SAH BVH with `intersect_any` fast shadow occlusion + two-level `Blas`/`Tlas` (`Bvh8`), NEE + MIS, 2-stratum explicit/emitter RIS/ReSTIR (`--restir`), GGX/Lambert, clearcoat, stochastic `opacity` cutouts/transparency, dielectric transmission + dispersion, HDRI CDF sampling, physical Rayleigh+Mie sky, volumetric fog, `ground_fade`, EV `--exposure`, shutter motion blur (`--shutter`), pure-Rust À-Trous denoiser (`--denoise`), AgX/ACES/None.
  - `SoftRasterBackend` (`--backend raster`): scanline-binned shadow-mapped CPU PBR rasterizer.
  - `GpuPathTracer` (`--backend gpu`) & `GpuRasterPreview` (`--backend gpu-raster`): optional headless `wgpu` backend with cached device/pipelines, persistent BLAS/geometry & pooled output buffers, two-level GPU TLAS+BLAS instancing, procedural `MaterialGraph`, physical sky, volumetric fog, `ground_fade`, stochastic `opacity`, dispersion, RIS, EV exposure, shutter motion blur, and `--denoise`.
- **Headless Agent Library, CLI, MCP & Worker:** Unified `crates/umbra` Rust facade (`gpu` feature-gated), CLI `umbra spec|check|info|render|export|pack|batch --json` (`umbra/report/v1` with `--strict` render quality telemetry, `--storyboard N` contact sheets, and optional `.mp4` output via `ffmpeg` on PATH), stdio `umbra mcp` server (6 tools: `umbra_spec`, `umbra_check`, `umbra_render`, `umbra_render_sequence`, `umbra_storyboard`, `umbra_export`), persistent `umbra worker` mode keeping GPU hot, in-process `umbra_plugin` post passes (`--post-pass bloom|vignette`), and `crates/umbra_py` Python bindings.

## Movie Engine (Phase A + B)

Direction: the engine an AI agent makes movies in — connect an agent via
MCP/library, prompt in simple scenes, and it models, animates, and renders
natively in Umbra. Phase A ships a thin director layer (`umbra::movie`:
ordered `Shot`s, fail-fast checks, globally numbered frames + JSON manifest)
and a 15-second example short in `examples/short/`:

```bash
cargo run --release --example short -- short-out cpu
ffmpeg -framerate 12 -i short-out/frames/frame_%04d.png -c:v libx264 -pix_fmt yuv420p short-out/short.mp4
```

Phase B adds the character system: `character` biped rig preset, rigid
`attach "robot.shoulder_r"` part attachment (limbs pivot at joints), and a
clip library (`idle|walk|wave|point|lift|look_at`) placed by intent —
`play "robot" { clip walk; from 0; to 59; move [3.05, 0, 0]; }` — with
crossfades and `CHR*` diagnostics. Rigged remake of the short:
`examples/short_rigged/` via
`cargo run --release --example short_rigged -- short-out cpu`.
Phase C adds the asset library (`use robot|alien|star|tree|cottage|lamp|
rock|signpost|set_day|set_night as <name> { pos rot scale color }`), a
`.movie` DSL (shots + timed dialogue in one file), and
`umbra movie film.movie -o film.mp4` — burned-in subtitles, sidecar `.srt`,
and a muxed audio track (user WAV per line, else placeholder tones; no TTS
yet). Acceptance short: `examples/lost_lamp/` (30 s, presets only).
Honest scope: no IK, facial/lip-sync, cloth, or speech synthesis yet,
see [docs/PLAN.md](docs/PLAN.md). M1-M3 movie upgrade (easing,
track/auto-focus, storyboard, subdiv/tube/cyclorama, shutter, .mp4 via
external ffmpeg) is merged; GPU parity/speed claims are not yet
independently verified on real GPU hardware.

## Supported Formats (v1)

- **Standard open interchange formats:** glTF 2.0 (`.glb`/`.gltf`), OBJ + MTL, STL (ASCII & binary), `.3mf`, `.usda` (USD ASCII 1.0 + `UsdPreviewSurface`), ASCII `.ply`, FBX 7.4 ASCII mesh subset, PNG/EXR/HDR/JPEG textures.
- **Umbra-specific container subsets (not external OpenUSD Crate / OpenVDB / Alembic Ogawa binary parsers):** `.usdc` (`UMBRUSDC`), `.vdb` (`UMB_UVDB`), `.abc` (`umbra/abc/v1` JSON), `.upkg` (`umbra/package/v1` SHA-256 bundle).

## Architecture (11 Crates)

`umbra` (unified facade, `gpu` feature-gated), `umbra_math`, `umbra_dsl`, `umbra_geom`, `umbra_scene`, `umbra_render`, `umbra_gpu`, `umbra_io`, `umbra_plugin`, `umbra_py`, `umbra_cli` (`#![forbid(unsafe_code)]` in all 10 pure-Rust crates; `umbra_py` wraps `pyo3` C-API FFI).

## Quick Commands

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run --release --bin umbra -- check examples/cornell.umbra --json
cargo run --release --bin umbra -- render examples/cornell.umbra --preview -o preview.png --json
cargo run --release --bin umbra -- export examples/mechanical.umbra --format glb -o mech.glb --json
```

See [docs/PLAN.md](docs/PLAN.md), [docs/DSL.md](docs/DSL.md), [docs/CLI.md](docs/CLI.md), and [AGENTS.md](AGENTS.md).
