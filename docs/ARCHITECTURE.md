# Umbra — Architecture

Status: current as of the P1 audit fixes (2027-01). Solid vs experimental
surfaces are listed in [FEATURES.md](FEATURES.md); this file describes
structure only.

## What Umbra is
Pure-headless, deterministic Rust 3D engine for AI agents:
write -> check -> diagnostics -> render/export -> inspect -> iterate.
Direction: the engine an AI agent makes movies in. No GUI. CPU path
tracing is the certified core; GPU (wgpu) is optional acceleration.

## Crates (11)
| Crate | Role |
|---|---|
| `umbra` | Facade API: spec/check/render/frames/movie/assets/overlay, quality presets, strict contract |
| `umbra_cli` | CLI (`umbra/report/v1` JSON), MCP stdio server (7 tools, image blocks, progress/cancel), worker |
| `umbra_dsl` | Lexer/parser, span diagnostics, live spec tables |
| `umbra_geom` | Meshes, primitives, CSG, SDF + marching cubes, modeling ops, repair |
| `umbra_scene` | SceneGraph build/animate/compile, characters/clips, rigging/IK, physics, particles, audit |
| `umbra_render` | CPU path tracer, rasterizer, À-Trous denoise, CPU neural inference |
| `umbra_gpu` | wgpu path/raster, temporal denoise, WGSL neural + embedded weights |
| `umbra_io` | glTF/OBJ/STL/3MF/USD/PLY/FBX/ABC/VDB/package IO, audio WAV/synth/mix, PNG |
| `umbra_math` | Vec/Mat/Quat/Aabb |
| `umbra_plugin` | Experimental in-process post passes |
| `umbra_py` | Experimental Python bindings (untested) |

## Data flow
`.umbra` (+assets) -> parse (diagnostics) -> SceneGraph -> validate/audit
-> evaluate_at_frame (animation, IK, physics trajectory cache, particles)
-> compile (flatten, BVH/BLAS, lights) -> CompiledScene -> backend
(CPU path / raster / GPU) -> denoise/neural -> tonemap -> PNG/MP4/WAV
+ JSON report. `.movie` files compile shots/dialogue/audio onto the same
pipeline with progress + resume.

## Invariants
- Determinism per backend: pixel RNG = hash(seed, x, y, sample).
- One strict contract across check/render/frames/movie.
- Resource caps on parse/import/render work; typed errors, no panics on
  user input (fuzz-tested).
- Diagnostics always carry code + hint; spans where source is known.
