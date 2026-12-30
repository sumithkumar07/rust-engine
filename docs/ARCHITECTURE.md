# Umbra — Engine Architecture

Status: design v1 (2026-12-30). This document describes the **entire** engine, not just Phase 0. Implementation order is in [PLAN.md](PLAN.md).

## 1. What Umbra is

Umbra is a pure headless, CPU-efficient 3D engine: a scriptable scene/modeling system and physically based renderer with a deterministic CLI, built to deliver UE5-class still quality on machines without a high-end GPU. Its primary consumer is an AI agent in a generate → validate → render → inspect loop; humans use the exact same core through the same CLI/DSL. No GUI/editor in any phase.

It is **not** a wrapper around Sculta, Blender, Hullyeah, BoneDry, Jolteon, or Planner. It owns its own scene representation, language, geometry kernel, and render backends. glTF 2.0 is the interchange format to Blender/UE5 and other tools.

### Non-goals for the core
- No GUI dependency in any core crate.
- No hidden global state, no background services, no telemetry.
- No "magic" implicit scene setup: every light, material, and camera is explicit in the script.

## 2. Architectural principles

1. **Headless core, thin frontends.** The engine is a library first; CLI and Python are clients of the same crates. No windowing or GUI dependency.
2. **Two scene representations.** A mutable hierarchical `SceneGraph` for authoring, and a flattened immutable `CompiledScene` for rendering. This avoids borrow gymnastics, makes CPU and GPU backends trivial to implement, and guarantees a deterministic input to rendering.
3. **Backend trait boundary.** `RenderBackend::render(&CompiledScene, &RenderSettings) -> Result<Framebuffer>` is the only contract between scene and rendering. A CPU path tracer, a GPU path tracer, and a realtime rasterizer can coexist behind it.
4. **Determinism by construction.** Pixel RNG = hash(`seed`, `pixel_x`, `pixel_y`, `sample_index`). Each pixel is owned by one worker and accumulated locally. Output is bit-identical regardless of CPU core count or scheduling.
5. **Validation is a first-class stage.** `check` runs geometry, scene, and material diagnostics before any render or export, with structured JSON output and stable exit codes.
6. **Interchange over lock-in.** glTF 2.0 (`.glb`/`.gltf`) read and write everywhere; UE5 and Blender can import our output natively.
7. **Agent-first interfaces.** Every command has `--json`, structured diagnostics with file/line/column, explicit exit codes, and a `--preview` fast-feedback mode.

## 3. Layered architecture

```
+-------------------------------------------------------------------------+
| FRONTENDS                                                               |
|  umbra CLI   |   Python bindings (Phase 2)   |   MCP / batch jobs (Phase 2+)   |
+-------------------------------------------------------------------------+
| LANGUAGE & ASSET IO                                                     |
|  DSL lexer/parser/evaluator | glTF 2.0 | OBJ | PNG/EXR | USD (Phase 2+) |
+-------------------------------------------------------------------------+
| SCENE LAYER                                                             |
|  SceneGraph -> Validator -> SceneCompiler -> CompiledScene              |
|  Nodes, transforms, materials, lights, cameras, animation tracks        |
+-------------------------------------------------------------------------+
| GEOMETRY KERNEL                                                         |
|  Mesh, primitives, CSG/booleans (Phase 2), manifold/topology checks,    |
|  SAH BVH, triangle/BVH8 acceleration, morph/skin targets (Phase 3)      |
+-------------------------------------------------------------------------+
| RENDER BACKENDS  (impl RenderBackend)                                   |
|  CPU path tracer (Phase 0) -> wgpu GPU path/raster (Phase 1)            |
|  BSDF/PBR: GGX, Lambert, emission, transmission, clearcoat, SSS         |
|  Light transport: NEE + MIS, Russian roulette, DOF, environment/HDRI    |
|  Post: OIDN denoise, AgX/ACES tonemap, bloom, filmic grain              |
+-------------------------------------------------------------------------+
| PLATFORM                                                                |
|  rayon task scheduler, filesystem, progress/tracing, simd (later)       |
+-------------------------------------------------------------------------+
```

## 4. Data flow

```
file.umbra (+ imported assets)
   |  lex -> tokens -> parse -> AST -> evaluate (imports, instances, groups)
   v
SceneGraph (hierarchical, editable, named nodes, component data)
   |  validate() -> Vec<Diagnostic>   [umbra check]
   v
SceneCompiler (flatten world transforms, dedup/instance meshes,
               build BVH, pack material & light tables, resolve camera)
   v
CompiledScene (immutable, Send + Sync)
   |  RenderBackend::render(&scene, &settings)
   v
Framebuffer<f32 RGBA> -> denoise -> tonemap -> encode (PNG / EXR)
   +  JsonReport { schema, timings, stats, diagnostics, outputs }
```

`check` stops after validation; `render` runs validation first and refuses to render on errors (override `--force`, logged as a warning). `export` compiles the scene and writes an interchange file.

## 5. Workspace layout

```
umbra/
  Cargo.toml                  # workspace manifest
  MEMORY.md                   # decisions, state, glossary
  RULES.md                    # engineering + agent-contract rules
  docs/
    ARCHITECTURE.md           # this file
    PLAN.md                   # phases, milestones, acceptance criteria
    DEPENDENCIES.md           # crate inventory, licenses, rationale
    DSL.md                    # language specification
    CLI.md                    # commands, JSON schemas, exit codes
  crates/
    umbra/                    # facade library: check/info/render/export for agents
    umbra_math/               # own Vec3/Mat4/Ray/Aabb/Onb, sampling, deterministic RNG
    umbra_dsl/                # lexer, parser, AST, diagnostics
    umbra_geom/               # Mesh, primitives, CSG/modeling/repair, BVH
    umbra_scene/              # SceneGraph, Material, Light, Camera, compiler
    umbra_io/                 # glTF/OBJ/STL/3MF/USD/PLY/FBX + Umbra subsets, PNG/textures
    umbra_render/             # RenderBackend trait, CPU path tracer, rasterizer
    umbra_gpu/                # wgpu path tracer + raster preview
    umbra_plugin/             # in-process post-pass plugins
    umbra_py/                 # Python bindings (pyo3)
    umbra_cli/                # binary: umbra
  examples/                   # .umbra scenes
  AGENTS.md                   # agent usage contract
```

## 6. Core data model

### `Mesh`
- `positions: Vec<Vec3>`, `normals: Vec<Vec3>`, `uvs: Vec<Vec2>`, `indices: Vec<u32>` (triangle list, indexed).
- `material_slot: u32`.
- Optional `tangents`, `vertex_colors` (Phase 1).
- Invariants: all attribute arrays have equal length; indices in range; no NaN/Inf; finite bounds.

### `SceneGraph`
- Arena of `NodeId` with parent/children, local `Transform` (translation, rotation quaternion, scale), and an optional `NodeKind`:
  - `Mesh(MeshHandle)` — reference to a geometry buffer
  - `Instance(MeshHandle)` — shared geometry, distinct transform/material override
  - `Light(Light)`
  - `Camera(Camera)`
  - `Group` — transform only
- Named lookup by string path (`/room/table/leg_1`).

### `Material` (glTF 2.0 metallic-roughness compatible)
- `base_color: Vec4` (+ optional texture), `metallic: f32`, `roughness: f32`,
  `emission: Vec3`, `emission_strength: f32`, `opacity: f32`, `ior: f32`,
  `normal/texture` slots (Phase 1), `clearcoat`, `transmission`, `subsurface` (Phase 1+).
- Deterministic procedural textures (checker, gradient, noise) evaluated from UV/world position without external files in Phase 0.

### `Light`
- `Area` (rect/disk/sphere with size, color, power), `Directional` (sun angle), `Point` (radius), `Spot` (inner/outer cone), `Environment` (constant or equirectangular HDRI).

### `Camera`
- `Perspective { pos, target, up, fov_y, aperture, focus_distance }`, `Orthographic { pos, target, up, size }`, `exposure`.

### `CompiledScene`
- Flattened `NodeInstance { transform: Mat4, inv_transform: Mat4, normal_matrix: Mat3, mesh_range, material_id }`.
- `Triangle` buffer with precomputed world-space vertices + geometric normals (or instance-transformed on hit, chosen by benchmark).
- `SAH BVH` over triangles (Phase 0) → BVH8 / TLAS+BLAS for instancing (Phase 1).
- `materials: Vec<Material>`, `lights: Vec<Light>`, `active_camera: Camera`, `render_settings: RenderSettings`.

## 7. Geometry kernel design

- **Primitives (Phase 0):** plane, box, sphere (UV), cylinder, cone, torus, disk. All produce watertight, consistently oriented meshes with normals and UVs.
- **Validation (Phase 0):** NaN/Inf, zero-area triangles, out-of-range indices, missing normals, open/non-manifold edges, loose vertices, inverted winding relative to neighbors, negative/zero scale. Each produces `Diagnostic { code, severity, message, span }` with stable codes (`GEO001`, etc.).
- **CSG / booleans (Phase 2):** exact manifold booleans (union, subtract, intersect) with an engine-owned implementation or a vetted MIT/Apache kernel; boundary representation must stay watertight so it passes the same validator.
- **Acceleration:** binned SAH BVH, 8-wide leaf traversal with SIMD later; `Intersect` returns `t`, `u`, `v`, `prim_id`, `inst_id`.

## 8. Renderer design

### Phase 0 — CPU unidirectional path tracer
- Integrator: path tracing with next-event estimation (direct light sampling) and multiple importance sampling (power heuristic), cosine-weighted hemisphere / GGX VNDF sampling, Russian roulette after bounce 3, max depth configurable.
- BSDF: Lambertian diffuse + Cook-Torrance GGX specular (metallic-roughness), emissive surfaces.
- Lights: area, directional, point, environment constant.
- Sampling: deterministic per-pixel PCG/hash RNG seeded by `(seed, x, y, sample)`.
- Parallelism: `rayon` over horizontal tiles, per-thread accumulation buffer, no shared mutable state.
- Post: firefly clamp, exposure, AgX/ACES filmic tonemap, sRGB encode, PNG/EXR output.
- Fast preview: `--preview` = 480x270, 16 samples, single-pass denoise-free image for agent iteration.

### Phase 1 — GPU + quality
- `umbra_gpu` implements `RenderBackend` using `wgpu` (Vulkan/DX12/Metal/WebGPU), compute-shader path tracing with the same deterministic RNG scheme, plus a realtime raster pass for viewport.
- OIDN denoising, HDRI environment maps, texture loading, DOF/thin lens, transmission, clearcoat, normal maps, animation frame sequences.

### Phase 2/3 — modeling + headless realtime
- Modeling operators (extrude, bevel, lathe, array, booleans), Python scripting API (`pyo3`), material node graph.
- Headless realtime PBR raster backend and rigging/animation frame output (PNG sequence).

## 9. Extensibility points

Public traits define the seams so new features never require rewriting the core:
- `RenderBackend` — swap CPU/GPU/realtime.
- `AssetImporter` / `AssetExporter` — add USD, FBX, STL, glTF extensions.
- `GeometrySource` — procedural generators, imported meshes, CSG results.
- `DiagnosticSink` — human text, JSON, structured spans.
- Phase 3 plugin registry (native cdylib or WASM) for custom nodes/materials.

## 10. Determinism & reproducibility contract

- No `SystemTime`, no `RandomState` hash iteration affecting output, no floating-point nondeterminism across threads (each pixel's accumulation is serial within its owning thread).
- `render` reports `seed`, `samples`, `width`, `height`, `backend`, `engine_version`, and an output SHA-256 in JSON.
- Golden-image tests render a fixed scene with a fixed seed and compare within a small tolerance.

## 11. Interchange with Blender / UE5

- Umbra writes glTF 2.0 `.glb` with PBR materials, node hierarchy, lights (`KHR_lights_punctual`), and cameras; both Blender and UE5 import this directly.
- Umbra reads `.glb`/`.gltf` as `import` statements in the DSL, so an AI agent can compose scenes from existing assets.
- No runtime dependency on either tool; Umbra can render and validate entirely on a headless server with no GPU and no Blender install.
