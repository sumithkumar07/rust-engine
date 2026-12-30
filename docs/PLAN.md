# Umbra — Full Development Plan

Design first, code second. This is the complete roadmap; Phase 0 is the first build target. Each phase has explicit acceptance criteria — do not advance until the current phase's criteria pass ([RULES.md](../RULES.md)).

## Guiding constraints
- Primary user: AI agent in a generate → check → render → inspect loop. Human usability is a shared consequence, not a separate product.
- Own engine core from scratch; small commodity libraries only (see [DEPENDENCIES.md](DEPENDENCIES.md)).
- No chaining of Sculta / Hullyeah / BoneDry / Jolteon / Planner; borrow their ideas, not their binaries.
- Headless, deterministic, CPU-capable from day one; GPU is an optional acceleration, never a requirement.

## Phase 0 — Headless renderer + scene graph + DSL (first deliverable)
**Goal:** a real, runnable engine that parses a declarative script, validates a scene, builds a BVH, path-traces PBR stills on CPU with no GPU, and emits PNG + JSON.

Milestones:
- **0.1 Workspace & contracts:** Cargo workspace, `umbra_math`, CLI skeleton, `--json`, exit codes, JSON report schema.
- **0.2 DSL:** lexer, parser, AST, span-tracked diagnostics with hints; `scene`, `camera`, `render`, `material`, `part`, `group`, `instance`, `light`, `environment`, `import` (see [DSL.md](DSL.md)).
- **0.3 Geometry kernel:** `Mesh`, primitives (plane, box, sphere, cylinder, cone, torus, disk), transforms, topology validation (`GEO*` codes), binned SAH BVH.
- **0.4 Scene layer:** `SceneGraph`, `SceneCompiler`, `CompiledScene`, scene diagnostics (`SCN*` codes).
- **0.5 CPU path tracer:** area/directional/point/env lights, NEE + MIS, GGX + Lambert BSDF, deterministic RNG, rayon tile parallelism, firefly clamp, AgX tonemap, PNG output.
- **0.6 CLI & examples:** `check`, `render`, `info`, `--preview`; Cornell Box + mechanical part examples; unit + integration + golden-image tests.

Acceptance criteria:
- `cargo test`, `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check` all pass.
- `umbra check examples/cornell.umbra --json` reports zero errors; intentionally broken scene produces structured errors with line/column and non-zero exit code.
- `umbra render examples/cornell.umbra --preview -o preview.png --json` produces a correct, visually inspectable image with shadows, reflections, and soft area-light falloff.
- Two renders with the same `--seed` produce byte-identical PNGs; different thread counts (`RAYON_NUM_THREADS=1` vs default) produce byte-identical PNGs.
- `umbra` runs on a machine with no GPU and no Blender.

## Phase 1 — Asset pipeline, GPU backend, animation
**Goal:** production-quality rendering and real interchange with Blender/UE5.

Milestones:
- 1.1 glTF 2.0 importer (`import` statements) and `.glb` exporter with PBR, node hierarchy, `KHR_lights_punctual`, cameras.
- 1.2 OBJ/STL importer/exporter; PNG/EXR texture loading; material texture slots (base color, roughness/metallic, normal, emission).
- 1.3 `umbra_gpu`: wgpu compute path tracer implementing `RenderBackend`, plus fast raster preview path.
- 1.4 OIDN denoising, HDRI equirectangular environments, thin-lens DOF, transmission, clearcoat.
- 1.5 Animation: keyframe tracks, transform interpolation, `--frame N` / `--frames A:B` sequence rendering to image sequence.
- 1.6 Instancing acceleration (TLAS/BLAS, BVH8), performance benchmarks and regression tracking (`criterion`).

Acceptance criteria:
- Export a scene to `.glb`, import into Blender/UE5 with intact materials, hierarchy, lights, cameras.
- GPU and CPU backends agree within a defined tolerance on the same fixed-seed scene.
- Render a 1280x720, 128-sample denoised frame in acceptable time on commodity hardware; 60 fps raster preview on mid-range GPU.

## Phase 2 — Modeling kernel & scripting
**Goal:** Sculta-class parametric modeling inside the same engine, no external modeling binaries.

Milestones:
- 2.1 Modeling operators: extrude, bevel, lathe, revolve, array/mirror, transform stack.
- 2.2 Exact manifold CSG booleans (union/subtract/intersect), watertight output passing `GEO*` validation.
- 2.3 Mesh repair & extended validation: non-manifold edges, self-intersection checks, normals orientation, wall thickness / printability checks, automatic焊接/weld option.
- 2.4 Material node graph (procedural + texture-driven nodes, deterministic evaluation).
- 2.5 Python bindings (`pyo3`) for procedural scene generation, importing `umbra` from Python while keeping CLI deterministic.
- 2.6 USD (ASCII/USDC) read/write subset for studio pipelines.

Acceptance criteria:
- A script can build a mechanical part with booleans, validate it as manifold, export `.glb`/`.stl`/`.3mf`, and render a preview in one command.
- Python API can construct the same scene graph as the DSL; round-trip glTF/USD preserves geometry and material parameters.

## Phase 3 — Realtime headless engine & rigging (no GUI)
**Goal:** full content-creation features on the same core, entirely headless. No editor, window, or display server.

Milestones:
- 3.1 Realtime headless PBR raster renderer with shadow maps, deferred/clustered lighting, tone mapping (outputs PNG/frame sequence).
- 3.2 Skeletal rigging, skinning, morph targets, animation frames via DSL/CLI.
- 3.3 Plugin API (native/WASM) for custom nodes, importers, render passes.
- 3.4 Distributed/offline batch rendering, scene packaging, deterministic asset hashing.

Acceptance criteria:
- Full scene (modeling → rig → animate → render) works headlessly with deterministic output and identical results across backends.

## Phase 4 — Hardening & ecosystem (ongoing)
- Broad asset format support (FBX, Alembic, VDB volumes), spectral/volumetric rendering, physically based sky, GPU path-tracing optimizations (ReSTIR, spectral), documentation site, language bindings, reproducible release builds.

## Decision gates
| Gate | Decision required | Timing |
|---|---|---|
| G0 | Approve architecture/dependency docs, start Phase 0 | now |
| G1 | After Phase 0: choose GPU backend scope (wgpu path tracer vs raster-first) | end of Phase 0 |
| G2 | After Phase 1: own CSG kernel vs vetted library; Python API breadth | end of Phase 1 |
| G3 | After Phase 2: headless plugin ABI | end of Phase 2 |

## Umbra v1 Definition (Primary Target)
**Umbra v1** is a pure-headless, deterministic Rust 3D engine whose primary users are **AI agents** in a `write -> check -> render/export -> inspect` loop.
- Build and validate procedural/CSG/rigged scenes without GUI dependencies.
- Render deterministically on CPU (with optional `wgpu` GPU path tracing & raster preview).
- Animate keyframed scenes and exchange geometry/materials reliably using standard open formats.
- Does **not** aim to match all of Blender/UE5 or run external binaries (`Sculta`, Blender, OpenUSD C++, etc.) in v1.

## Current status & honest scope (2026-12-30)
- **Built & passing CI gates (11 crates, 84 workspace tests pass (82 unit/integration + 2 doc); focused `fmt`/`clippy` clean, `LICENSE` Apache-2.0 at repo root):**
  - Core (`umbra_math`, `umbra_dsl`, `umbra_geom`, `umbra_scene`, `umbra_render`, `umbra_gpu`, `umbra_io`, `umbra_plugin`, `umbra_py`, `umbra_cli`).
  - Rendering: deterministic `CpuPathTracer` (NEE + MIS, RIS/ReSTIR, GGX, clearcoat, dielectric transmission + dispersion, HDRI CDF sampling, physical sky, volumetric fog, pure-Rust edge-preserving **À-Trous denoiser** replacing native `oidn` in v1, AgX/ACES/None), `SoftRasterBackend`, and cached-device headless `GpuPathTracer` + `GpuRasterPreview`.
  - Modeling & rigging: `extrude`, `lathe`/`revolve`, manifold `bevel`, `array`, `mirror`, BSP + T-junction manifold CSG, `weld`/`repair` + `GEO001`–`GEO011`, `MaterialGraph`, keyframe tracks (`--frame`, `--frames`), and 4-bone auto-skinning + morph targets.
  - Standard interchange formats: **glTF 2.0 (`.glb`/`.gltf`), OBJ + MTL, STL (ASCII/binary), `.3mf`, `.usda` (USD ASCII), ASCII `.ply`, FBX 7.4 ASCII**, and PNG/EXR/HDR/JPEG textures.
  - Umbra-specific container subsets (not OpenUSD Crate / OpenVDB / Alembic Ogawa binary): **`.usdc` (`UMBRUSDC`), `.vdb` (`UMB_UVDB` with trilinear sampling), `.abc` (`umbra/abc/v1` JSON)**, and **`.upkg` (`umbra/package/v1`)**.
  - Scripting & plugins (v1 scope): `umbra_py` exposes a Python `Scene` builder emitting `.umbra` DSL plus `render_script`; `umbra_plugin` is an in-process Rust trait/registry (`bloom`, `vignette`) — dynamic WASM/native plugin loading is deferred past v1.
- **Unproven / deferred past v1:** cross-engine matched benchmarks vs `Bary`/`Jolteon`/`Bob`/`Sculta`, external DCC round-trip screenshots in Blender/UE5 CI, sustained 60 fps GPU raster target, Intel `oidn` native bindings, and full OpenUSD Crate / OpenVDB / binary FBX / Ogawa parsers.
- **Local interoperability test (2026-12-30):** Blender 5.0.1 imported and re-exported Umbra's Cornell GLB and USDA; Umbra re-imported both with 7 meshes and 1,022 triangles (Blender observed 606 vertices and 1,022 faces). The test exposed/fixed face-varying USDA normal handling. Umbra's USDA importer still drops lights (0 imported vs 12 in the source), and exact material-value fidelity plus Blender/UE5 CI remain unproven.
- **Benchmark evidence (2026-12-30):** one local 480×270, 4-spp CPU comparison was run against `Jolteon`, `Bob`, `Bary`, and Blender. Camera, geometry, and renderer settings were not fully equivalent, so it is indicative only; matched multi-scene, GPU, memory, and image-quality benchmarks remain outstanding.
- **GUI/editor dropped** (D11): pure headless engine; no windowing or UI crates in any phase.
