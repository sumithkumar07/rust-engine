# Umbra v1

Pure-headless, deterministic Rust 3D engine designed for AI agents (`write -> check -> render/export -> inspect`), licensed under [Apache-2.0](LICENSE).

## What Umbra v1 Does

- **Procedural & CSG Scene Engine:** `.umbra` DSL with `let` variables, arithmetic expressions (`+ - * /`), spatial alignment (`on "<part>.<face>"`, `ground`), span-tracked diagnostics (`DSL*`/`SCN*`/`MAT*`/`GEO*`), spatial/visibility audit (`umbra check --json`), parametric primitives, `extrude`, `lathe`/`revolve`, manifold `bevel`, `array`, `mirror`, deterministic BSP + T-junction CSG (`union`/`subtract`/`intersect`), mesh repair, printability checks, procedural `MaterialGraph`, keyframe animation (`--frame`, `--frames`), and 4-bone auto-skinning + morph targets.
- **Deterministic Rendering:**
  - `CpuPathTracer` (`--backend cpu`): zero-GPU SAH BVH with `intersect_any` fast shadow occlusion + two-level `Blas`/`Tlas` (`Bvh8`), NEE + MIS, RIS/ReSTIR (`--restir`), GGX/Lambert, clearcoat, dielectric transmission + dispersion, HDRI CDF sampling, physical Rayleigh+Mie sky, volumetric fog, EV `--exposure`, pure-Rust À-Trous denoiser (`--denoise`), AgX/ACES/None.
  - `SoftRasterBackend` (`--backend raster`): scanline-binned shadow-mapped CPU PBR rasterizer.
  - `GpuPathTracer` (`--backend gpu`) & `GpuRasterPreview` (`--backend gpu-raster`): optional headless `wgpu` backend with cached device/pipelines, procedural `MaterialGraph`, physical sky, volumetric fog, dispersion, RIS, EV exposure, and `--denoise`.
- **Headless Agent Library, CLI, MCP & Worker:** Unified `crates/umbra` Rust facade (`gpu` feature-gated), CLI `umbra spec|check|info|render|export|pack|batch --json` (`umbra/report/v1` with `--strict` render quality telemetry), stdio `umbra mcp` server (4 tools), persistent `umbra worker` mode keeping GPU hot, in-process `umbra_plugin` post passes (`--post-pass bloom|vignette`), and `crates/umbra_py` Python bindings.

## Movie Engine (Phase A)

Direction: the engine an AI agent makes movies in — connect an agent via
MCP/library, prompt in simple scenes, and it models, animates, and renders
natively in Umbra. Phase A ships a thin director layer (`umbra::movie`:
ordered `Shot`s, fail-fast checks, globally numbered frames + JSON manifest)
and a 15-second example short in `examples/short/`:

```bash
cargo run --release --example short -- short-out cpu
ffmpeg -framerate 12 -i short-out/frames/frame_%04d.png -c:v libx264 -pix_fmt yuv420p short-out/short.mp4
```

Honest scope: characters are still keyframed primitives; rigged characters
(Phase B) and asset library / movie DSL / video+audio export (Phase C) are
roadmap, see [docs/PLAN.md](docs/PLAN.md).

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
