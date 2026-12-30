# Umbra — Project Memory

Living file: update whenever a design decision, constraint, or state change is confirmed. Consult before implementing anything so the project stays coherent.

## Identity
- **Name:** Umbra (working codename).
- **Location:** `C:\Users\sumit\Downloads\ai\umbra`.
- **What it is:** headless-first 3D engine — declarative scene language, own scene graph, own geometry kernel, own PBR renderer, deterministic CLI. Long-term direction: full UE5/Blender-class engine built incrementally.
- **Primary consumer:** AI agents in a write → check → render → inspect loop. Humans use the same core/CLI. **Pure headless: no GUI/editor in any phase (D11).**
- **Real motivation (user, 2026-12-30):** UE5-class visual quality on a machine **without a high-end GPU**. Efficiency/portability is the goal, not agent-CLI novelty. Correct technical route: offline CPU path tracing + lightweight preview; realtime Lumen/Nanite-class GI is GPU-bound regardless of language.

## Reverse-engineering UE5 idea (evaluated 2026-12-30)
- User asked about using `morluto/rea` to reverse-engineer UE5 and build a lighter UE5.
- REA is a general MIT-licensed RE toolkit for agents (MCP/CLI over Hopper/Ghidra/IDA/Frida), not UE5-specific.
- Rejected as a build strategy: UE5's C++ source is already public (`EpicGames/UnrealEngine`, under EULA); decompiling stripped optimized binaries is harder than reading source; the Unreal EULA restricts reverse engineering and derivative engines; and UE5's cost comes from GPU-bound architecture (Lumen/Nanite/VSM), not secret algorithms. Efficiency comes from a leaner architecture, not cloning UE5.

## Confirmed decisions (2026-12-30)

| # | Decision | Why |
|---|---|---|
| D1 | Build our own engine core from scratch (scene graph, DSL, geometry kernel, render backends) | It must be *our* engine, not a pipeline of other tools |
| D2 | Do **not** depend on Sculta / Hullyeah / BoneDry / Jolteon / Planner | Chaining them yields a wrapper with their formats/limits; borrow their ideas instead (declarative scripts, `--scene`, pre-export validation, fast preview render, modular stages) |
| D3 | Small commodity Rust crates allowed (math, PNG, rayon, clap, serde) | Even UE5/Blender use third-party libs; reinventing codecs adds no value. Policy in DEPENDENCIES.md |
| D4 | Rust core + CLI, GNU/MinGW toolchain on this machine | Memory-safe, fast, headless-friendly; no MSVC linker installed |
| D5 | Declarative text scripts + CLI as the primary interface | Agent-first, deterministic, no GUI dependency |
| D6 | First deliverable = headless renderer + scene graph, **not** the full engine | Full engine is multi-year; each phase must produce working software |
| D7 | Phase roadmap: 0 renderer/DSL → 1 assets/GPU/animation → 2 modeling/CSG/Python → 3 headless realtime/rigging → 4 hardening | Explicit gates in PLAN.md; no GUI |
| D8 | glTF 2.0 as interchange with Blender/UE5 | Native import in both; avoids lock-in |
| D9 | Deterministic rendering contract (hashed per-pixel RNG, per-pixel thread ownership, `--seed`) | Reproducibility for agent iteration and golden tests |
| D10 | **Pure own core from scratch** — no external 3D engine binaries/libraries (Bary/Jolteon/Bob/NeoBlender rejected even as adapters) | User wants an authentic own engine; CPU-first path tracing achieves UE5-class still quality on weak/no GPU |
| D11 | **Drop editor/UI entirely** — pure headless engine, no windowing/GUI crates in any phase | Agents use `write → check → render → inspect PNG`; UI adds overhead on weak/no-GPU machines and is never required |

## Current state
- Toolchain installed: Rust `1.101.0`, default `stable-x86_64-pc-windows-gnu` (uses `C:\msys64\mingw64\bin\gcc.exe` as linker).
- Design docs complete: `docs/ARCHITECTURE.md`, `docs/PLAN.md`, `docs/DEPENDENCIES.md`, `docs/DSL.md`, `docs/CLI.md`, `RULES.md`, `MEMORY.md`.
- Phase 0 complete (2026-12-30): 7 crates (`umbra_math`, `umbra_dsl`, `umbra_geom`, `umbra_scene`, `umbra_io`, `umbra_render`, `umbra_cli`); `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` clean.
- Phase 1.1 complete (2026-12-30): `glTF 2.0` (`export_glb` preserving group hierarchy, shared instanced meshes, `TEXCOORD_0` UVs, 4-byte buffer alignment, `KHR_materials_emissive_strength`, `KHR_lights_punctual`, orthonormal directional light basis; `import_gltf` with multi-buffer, `TEXCOORD_0`, `bufferView` bounds checks, and sandboxed buffer URIs), sandboxed `import` + `instance` in `umbra_scene`/`umbra_cli`, and `umbra export --format glb`.
- Phase 1.2 complete (2026-12-30): OBJ + MTL import/export (`obj.rs`, quad fan triangulation, negative indices, sandboxed `mtllib`), ASCII & binary STL import/export (`stl.rs`), PNG/EXR/HDR/JPEG texture loading (`read_texture_rgba32f`), and material texture slots (`base_texture`, `roughness_texture`, `metallic_texture`, `normal_texture`, `emission_texture`) wired through DSL, scene, path tracer, and CLI (`umbra export --format glb|obj|stl`).
- Phase 1.4 complete (2026-12-30): HDRI equirectangular environment maps (`environment { hdri "..."; }`) with 2D solid-angle CDF importance sampling + MIS, thin-lens DOF (`aperture`, `focus_distance`), dielectric `transmission` + `ior` refraction/TIR + tinted shadows, `clearcoat` / `clearcoat_roughness`, and deterministic edge-preserving À-Trous CPU denoiser (`--denoise` / `render { denoise true; }`); **41 unit/integration tests pass**.
- Phase 1.5 complete (2026-12-30): `Quat` (`umbra_math`), `animate <target> { ... }` keyframe blocks (`pos`, `rot` SLERP, `scale`, `target`, `fov`, `linear`/`step` interpolation) in `umbra_dsl` and `umbra_scene::evaluate_at_frame` (idempotent evaluation from base TRS/camera + hierarchy propagation), CLI `--frame N` and `--frames A:B` sequence rendering to image sequence with `render.frames` JSON report; **46 unit/integration tests pass**.
- Phase 1.6 complete (2026-12-30): `Bvh8` 8-wide cache-friendly BVH (`umbra_geom`), two-level `Blas` + `Tlas` instancing acceleration wired into `CompiledScene` + `CpuPathTracer` + `export_stl` (preserving golden Cornell parity while avoiding triangle flattening on instanced scenes), plus `criterion` benchmark harness (`crates/umbra_render/benches/render_bench.rs`); **48 unit/integration tests pass**.
- **Phase 1 complete — Phase 1.3 (`umbra_gpu`) added (2026-12-30):** pure headless `wgpu` crate with `GpuPathTracer` (`--backend gpu`, 4-storage-buffer BVH compute path tracer with GGX/Lambert, clearcoat, transmission, NEE/MIS, DOF, textures, AgX/ACES/None) and `GpuRasterPreview` (`--backend gpu-raster`, offscreen render-target hardware rasterizer), verified against `CpuPathTracer` parity and deterministic output.
- **Umbra v1 Hardening (2026-12-30):** Reconciled scope to Umbra v1 headless engine (deterministic CPU + optional cached-device `wgpu` GPU, CSG/modeling, animation, standard glTF/OBJ/STL/3MF/USDA interchange). Fixed `VoxelGrid::sample_trilinear` to true 8-corner trilinear interpolation, cached `wgpu` device/pipelines in `umbra_gpu::GPU_STATE`, added root `Apache-2.0` `LICENSE`, and separated **Standard Interchange** (glTF 2.0, OBJ/MTL, STL, `.3mf`, `.usda`, ASCII `.ply`, FBX 7.4 ASCII) from **Umbra-specific Subsets** (`.usdc` `UMBRUSDC`, `.vdb` `UMB_UVDB`, `.abc` JSON `umbra/abc/v1`). Denoising in v1 uses built-in pure-Rust À-Trous (`oidn` deferred); plugins use in-process `UmbraPlugin` traits (WASM ABI deferred); `umbra_py` wraps DSL generation.
- **Interchange and benchmark follow-up (2026-12-30):** Hardened custom VDB dimension/payload validation and ABC schema/geometry/index validation. USDA mesh prims apply `MaterialBindingAPI`. Blender 5.0.1 imported Umbra's Cornell GLB and USDA, then re-exported both; Umbra re-imported the Blender GLB and USDA with 7 meshes and 1,022 triangles, matching the original geometry counts. This exposed and fixed USDA face-varying normal handling; the USDA importer still does not preserve lights (0 imported vs 12 in the source), and exact material-value fidelity/CI round trips remain unverified. One 480×270/4-spp local CPU comparison ran against `Jolteon`, `Bob`, `Bary`, and Blender; settings and output quality were not fully matched, so no general performance ranking is established. GPU, memory, quality-targeted, and multi-scene comparisons remain open.
- Backends: `CpuPathTracer`, `GpuPathTracer` (wgpu compute), `SoftRasterBackend` (CPU shadowed PBR raster), and `GpuRasterPreview` (wgpu offscreen rasterizer).
- CLI contract `umbra/report/v1` implemented: `check`, `info`, `render`, `export` (`glb|obj|stl|3mf|usda|usdc|ply|fbx|abc`), `pack`, `batch`, `--json`, `--preview`, `--denoise`, `--restir`, `--frame`, `--frames`, `--post-pass`, `--backend cpu|gpu|raster|gpu-raster`, `--seed`, `--force`, `--schema`, exit codes 0/1/2/3/4/5.

## Vocabulary
- **SceneGraph** — editable hierarchical node tree (authoring form).
- **CompiledScene** — flattened, immutable scene (render form): transformed geometry, BVH, material/light tables.
- **RenderBackend** — trait implemented by CPU path tracer, future GPU backend, future realtime rasterizer.
- **Diagnostic** — structured `{code, severity, message, span, hint}`; codes namespaced `DSL/SCN/GEO/MAT/IO/RND`.
- **Preview** — fast low-res render (`--preview`) for an agent's visual feedback loop.

## Competitive landscape (checked 2026-12-30)
The "headless, agent-first declarative 3D engine" space is already crowded — this is **not** an unexplored idea:
- **Jolteon** (`wrong-nebula/jolteon`) — ~1 MB pure-Rust, zero-dep CPU build, CLI/WASM/MCP, 3 render engines, part of the Sculta ecosystem. Closest to our Phase 0+1.
- **Bary** (`bary-lab/bary`) — pure-Rust headless CAD + CPU/GPU path tracing + MCP, 849 KiB–53 MiB tiers, beats Blender Cycles on many scenes.
- **Bob** (`Bndrwe/bob`) — single ~1.2 MB binary, modeling + path tracing + physics + rigging for agents, Sculta-Pipe compatible, faster than Sculta.
- **Agent3D** (`Osaka-Research/agent3d`) — GPL fork/rebrand of Sculta, polyhedral CSG + STEP/3MF + zero-GPU renderer.
- **pocket3d-rs** — 100% MIT pure-Rust, `.pipe` DSL, topology checks, glTF/STL/STEP, path tracer, MCP.
- **SceneWright**, **NeoBlender**, **Plinth**, **Kiln** (Go), **vork**, **blefast**, **pfx**, **LeopardCraft** — same "scene as text/JSON + check + render + export + MCP" pattern at various maturities.
- **Forma / Sculta** itself — pure-Rust B-rep modeling engine + CLI + MCP.

Implication for Umbra: Phase 0 alone is well-trodden. Our differentiator must be the **full incremental trajectory to a realtime/DCC engine with our own DSL, own core, permissive Apache-2.0 license, and Blender/UE5 glTF interchange** — not being the smallest or fastest CLI renderer. Revisit positioning at decision gate G0/G1 if a different niche is preferred.

## "Build on Bary/Jolteon/Bob/NeoBlender" idea (evaluated 2026-12-30)
- Licenses all permit it: Bob MIT, Jolteon MIT, Bary MIT OR Apache-2.0, NeoBlender Apache-2.0.
- Technically possible, but they are standalone CLI/MCP binaries with four incompatible DSLs (`.bary`, Sculta-Pipe/Bob, Jolteon-Pipe, `.nb`), differing coordinate/units/material conventions, and overlapping features — composing them means subprocess/glTF glue and lossy translation, yielding an integration layer rather than our own engine.
- Viable middle ground: own the DSL/SceneGraph/CompiledScene/`RenderBackend` interface, add **adapter backends** that compile to glTF and invoke one external CPU renderer for immediate results, then replace adapters with our own BVH/path tracer incrementally (strangler-fig migration).

## Open / deferred decisions
- Final license: Apache-2.0 preferred (confirm at first release).
- Phase 1 GPU scope: full GPU path tracer vs raster-first (gate G1).
- Phase 2 CSG: own exact manifold kernel vs `manifold` crate (gate G2).
- Phase 3 headless plugin ABI (gate G3).
