# Umbra v1

Pure-headless, deterministic Rust 3D engine designed for AI agents (`write -> check -> render/export -> inspect`). See [LICENSE](LICENSE).

## What Umbra v1 Does

- **Procedural & CSG Scene Engine:** `.umbra` DSL with span-tracked diagnostics (`DSL*`/`SCN*`/`MAT*`/`GEO*`), parametric primitives, `extrude`, `lathe`/`revolve`, manifold `bevel`, `array`, `mirror`, deterministic BSP + T-junction CSG (`union`/`subtract`/`intersect`), mesh repair, printability checks, procedural `MaterialGraph`, keyframe animation (`--frame`, `--frames`), and 4-bone auto-skinning + morph targets.
- **Deterministic Rendering:**
  - `CpuPathTracer` (`--backend cpu`): zero-GPU SAH BVH + two-level `Blas`/`Tlas` (`Bvh8`), NEE + MIS, RIS/ReSTIR (`--restir`), GGX/Lambert, clearcoat, dielectric transmission + dispersion, HDRI CDF sampling, physical Rayleigh+Mie sky, volumetric fog, pure-Rust À-Trous denoiser (`--denoise`), AgX/ACES/None.
  - `SoftRasterBackend` (`--backend raster`): shadow-mapped CPU PBR rasterizer.
  - `GpuPathTracer` (`--backend gpu`) & `GpuRasterPreview` (`--backend gpu-raster`): optional headless `wgpu` backend with cached device/pipelines.
- **Headless Agent CLI & Python:** `umbra check|info|render|export|pack|batch --json` (`umbra/report/v1`), in-process `umbra_plugin` post passes (`--post-pass bloom|vignette`), and `crates/umbra_py` Python bindings (`Scene` builder emitting DSL + `render_script`).

## Supported Formats (v1)

- **Standard open interchange formats:** glTF 2.0 (`.glb`/`.gltf`), OBJ + MTL, STL (ASCII & binary), `.3mf`, `.usda` (USD ASCII 1.0 + `UsdPreviewSurface`), ASCII `.ply`, FBX 7.4 ASCII mesh subset, PNG/EXR/HDR/JPEG textures.
- **Umbra-specific container subsets (not external OpenUSD Crate / OpenVDB / Alembic Ogawa binary parsers):** `.usdc` (`UMBRUSDC`), `.vdb` (`UMB_UVDB`), `.abc` (`umbra/abc/v1` JSON), `.upkg` (`umbra/package/v1` SHA-256 bundle).

## Architecture (11 Crates)

`umbra` (facade library — the single entry point for agents), `umbra_math`, `umbra_dsl`, `umbra_geom`, `umbra_scene`, `umbra_render`, `umbra_gpu`, `umbra_io`, `umbra_plugin`, `umbra_py`, `umbra_cli` (`#![forbid(unsafe_code)]` in all pure-Rust crates; `umbra_py` wraps `pyo3` C-API FFI). Internal crates are implementation details; depend only on `umbra`.

## Use as a Library

```toml
[dependencies]
umbra = { git = "https://github.com/sumithkumar07/rust-engine" }
```

```rust
let report = umbra::check(scene_source);
assert!(report.ok(), "{:?}", report.diagnostics);
let render = umbra::render(scene_source, std::path::Path::new("preview.png"), &umbra::Options::preview());
let export = umbra::export(scene_source, umbra::ExportFormat::Glb, std::path::Path::new("scene.glb"), &umbra::Options::default());
```

Agents: read [AGENTS.md](AGENTS.md) first — it is the usage contract (check before render, diagnostic codes/hints, exit codes, determinism, honest scope).

## Quick Commands

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run --release --bin umbra -- check examples/cornell.umbra --json
cargo run --release --bin umbra -- render examples/cornell.umbra --preview --denoise -o preview.png --json
cargo run --release --bin umbra -- export examples/mechanical.umbra --format glb -o mech.glb --json
```

See [docs/PLAN.md](docs/PLAN.md), [docs/DSL.md](docs/DSL.md), [docs/CLI.md](docs/CLI.md), and [RULES.md](RULES.md).
