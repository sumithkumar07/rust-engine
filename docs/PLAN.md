# Umbra — Full Development Plan

Design first, code second. This is the complete roadmap; Phase 0 is the first build target. Each phase has explicit acceptance criteria — do not advance until the current phase's criteria pass.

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
- Broad asset format support (FBX, Alembic, VDB volumes), spectral/volumetric rendering, physically based sky, GPU path-tracing optimizations (true temporal/spatial ReSTIR, spectral), documentation site, language bindings, reproducible release builds.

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
- **Built (11 crates; test count at that milestone was 91 workspace tests — see Phase D note for current count; `fmt`/`clippy` clean, `LICENSE` Apache-2.0 and `.gitignore` at repo root, stripped `thin`-LTO `umbra.exe` = `8.35 MB`):**
  - Core facade & crates: `umbra` (`gpu` feature-gated unified Rust facade), `umbra_math`, `umbra_dsl` (`let` variables, arithmetic, live `dsl_spec_text()`), `umbra_geom` (BVH `intersect_any`, T-junction BSP CSG, modeling/repair), `umbra_scene` (spatial/visibility `audit`, `on`/`ground` alignment, `exposure`, rigging), `umbra_render`, `umbra_gpu`, `umbra_io`, `umbra_plugin`, `umbra_py`, `umbra_cli`.
  - Rendering: deterministic `CpuPathTracer` (NEE + MIS, single-point RIS (`--restir` flag), GGX, clearcoat, dielectric transmission + dispersion, HDRI CDF sampling, stylised analytic sky, volumetric fog, EV exposure, pure-Rust edge-preserving **À-Trous denoiser** replacing native `oidn` in v1, AgX/ACES/None), scanline-binned `SoftRasterBackend`, and cached-device headless `GpuPathTracer` (with `MaterialGraph`, stylised analytic sky, volumetric fog, dispersion, RIS, EV exposure, and `--denoise`) + `GpuRasterPreview`.
  - Agent interfaces: `umbra spec` (`2182` chars / `311` words live spec), `umbra check --json` spatial/visibility audit, `umbra render --strict --json` luminance/coverage telemetry, stdio `umbra mcp` JSON-RPC 2.0 server (seven tools; progress and frame-boundary cancellation for long sequence/movie jobs), and persistent `umbra worker` mode keeping GPU hot (`122–135 ms` warm 480×270×16 vs `1,126 ms` cold).
  - Standard interchange formats: **glTF 2.0 (`.glb`/`.gltf` incl. `KHR_lights_punctual`), OBJ + MTL, STL (ASCII/binary), `.3mf`, `.usda` (USD ASCII w/ `MaterialBindingAPI`, `faceVarying` normals/UVs, nested `Xform` + lights), ASCII `.ply`, FBX 7.4 ASCII**, and PNG/EXR/HDR/JPEG textures.
  - Umbra-specific container subsets (not OpenUSD Crate / OpenVDB / Alembic Ogawa binary): **`.usdc` (`UMBRUSDC`), `.vdb` (`UMB_UVDB` with trilinear sampling), `.abc` (`umbra/abc/v1` JSON)**, and **`.upkg` (`umbra/package/v1`)**.
  - Scripting & plugins (v1 scope): `umbra_py` delegates to `umbra` and exposes `spec`, `check_script`, `render_script`, and `Scene` builder (`exposure`, `denoise`, `base_dir`); `umbra_plugin` is an in-process Rust trait/registry (`bloom`, `vignette`, experimental) — dynamic WASM/native plugin loading is deferred past v1. Python bindings are experimental/untested; `.vdb` is a library-only Umbra container, not wired into rendering. See docs/FEATURES.md.
- **Verified parity, quality & benchmarks (2026-12-30, i5-12500H + RTX 3050 Laptop GPU):**
  - CPU-vs-GPU parity across Cornell, Mechanical, Imported GLB, `MaterialGraph`, Sky/Fog/Dispersion/RIS, and `--denoise` passes (`MAE < 18.0`, `PSNR > 18.0 dB`; denoised Cornell `MAE < 14.0`, `PSNR > 20.0 dB`).
  - Release speedups & worker latency (Cornell unless noted): `SoftRasterBackend` 720p = `90 ms` (Cornell) / `58 ms` (Mechanical); `CpuPathTracer` 720p @ 64 spp = `8,516 ms` (`17,837 ms` at 128 spp + `--denoise`); warm `umbra worker` GPU 720p @ 64 spp + `--denoise` = `2,262 ms`, 720p @ 128 spp = `3,326 ms` (`3,460 ms` + `--denoise`), `gpu-raster` 720p = `8 ms`.
  - Matched Cornell Box comparison (`480×270 @ 16 spp` & `1280×720 @ 128 spp`) run against `Bob 1.4`, `Jolteon 0.1`, and `Bary-Pro 2.5.85` on the same machine (`3.43 s` GPU / `18.28 s` CPU at `720p @ 128 spp` for Umbra).
- **Deferred past v1:** UE5 automated CI, multiple external DCC pipelines, native Intel `oidn` C++ bindings, WASM plugin ABI, `crates/umbra` library facade, and full OpenUSD Crate / OpenVDB / binary FBX / Ogawa parsers.
- **GUI/editor dropped** (D11): pure headless engine; no windowing or UI crates in any phase.

## Movie-engine direction (2026-12-31)

**Vision:** Umbra becomes the engine an AI agent makes movies in. A user
connects an agent (e.g. Claude) to Umbra via MCP/library and prompts in
simple scenes ("make a short 3D animated movie"); the agent does everything
natively in Umbra — modeling, animation, lighting, camera, rendering — the
way a human artist uses Blender, but purely by prompt/code, easily and
efficiently. This is real 3D production driven by an agent, not AI-slop
video generation: every frame is a deterministic render of an inspectable
scene the agent can check, audit, and fix.

Build upward, no rewrite. Each phase ships something watchable.

### Phase A — Prove it small (done, 2026-12-31)
- Thin director layer in the facade: `umbra::movie` (`Movie`, `Shot`,
  `render_movie`) — ordered shots, each one DSL scene + inclusive frame
  range; validation with `MOV*` diagnostics; every shot checked before any
  frame renders (fail fast); globally renumbered PNG frames plus a JSON
  manifest (`umbra/movie/v1`) with per-frame hashes and timings.
- Example short: `examples/short/` — "The Little Robot and the Star",
  3 shots x 60 frames @ 12 fps = 15 s, 480x270. Render it with
  `cargo run --release --example short -- <out_dir> [cpu|raster]`, then
  assemble with ffmpeg. No video/audio muxing in-engine yet.
- Honest scope: the "character" is primitives/CSG with keyframed group/part
  transforms. No rigged characters, no dialogue, no editing layer yet.

### Phase B — Character system (done, 2026-12-31)
- `character "robot" { height leg arm shoulder_width hip_width pos rot }`
  generates the standard biped rig (root, hips, spine, chest, neck, head,
  shoulder/elbow/wrist_l/r, hip/knee/ankle_l/r) on the existing skeleton.
- Rigid part attachment: `attach "robot.shoulder_r"` on a part/group pivots
  it at that joint; `pos`/`rot` become offsets from the joint.
- Clip library as data: `idle`, `walk`, `wave`, `point`, `lift`, `look_at`,
  placed with `play "robot" { clip walk; from 0; to 59; speed 0.8;
  move [3.05, 0, 0]; crossfade 6; }`. Placements expand deterministically
  to per-frame bone keyframes on the existing animate evaluation.
- Diagnostics `CHR001`-`CHR006`: unknown character/clip/joint, overlapping
  clips, foot-slide warning, invalid parameters.
- Acceptance met: `examples/short_rigged/` remakes the 15 s short with real
  leg/arm swing, shoulder-pivot lift, and wave finale
  (`cargo run --release --example short_rigged -- <out_dir> [cpu|raster]`).
- Honest scope: no facial/lip-sync, cloth, or talk clip yet; clips are
  procedural joint tracks, not motion capture. (2-bone IK arrived with
  AI-Director Step 3; biped preset ships arm/leg IK chains.)

### Phase C — Asset library, movie DSL, dialogue/audio (done, 2026-12-31)
- Asset library: `use robot|alien|star|tree|cottage|lamp|rock|signpost|
  set_day|set_night as <name> { pos rot scale color }` in any scene,
  expanded deterministically by the facade before parsing (`AST*`
  diagnostics). Characters are rigged; `play "<name>"` clips work at once.
  Listed in `umbra spec` so agents can discover presets.
- Movie DSL: one `.movie` file — title, fps/resolution/samples, shots
  (scene file, frame range, camera note), timed dialogue per shot —
  parsed with `MOV010+` diagnostics, compiling to the director layer.
  `umbra movie film.movie -o film.mp4 --json` renders end-to-end.
- Dialogue/audio: sidecar `.srt`, subtitles burned into the MP4, audio
  track muxed (user PCM16 WAV per line via `audio "line.wav"`, else a
  soft placeholder tone per line). Manifest records dialogue.
- Acceptance met: `examples/lost_lamp/` — new 30 s short built only from
  asset presets + `.movie` file, MP4 with burned subtitles + audio stream.
- Honest scope: placeholder tones are NOT speech; no TTS, lip-sync,
  music, or facial animation yet. ffmpeg (external) does encode/mux.

## M1-M3 Movie Upgrade (merged 2026-12-31)

Sumith's source milestones merged into the workspace on top of Phase A:
M1 easing curves, animated lights/materials, camera/light `track` +
auto-focus, storyboard contact sheets, MCP tools (since expanded to seven);
M2 Catmull-Clark
`subdiv`, spline `tube`, `taper`/`bend`, `cyclorama`, stochastic opacity,
`ground_fade`; M3 cached GPU buffers, `--shutter` motion blur, `--fps` +
`.mp4` encoding via external `ffmpeg`. CPU-side features verified in the
merge; GPU parity/speed claims remain unverified until run on real GPU
hardware.

## AI-Director Steps 1-3 (merged 2026-12-31)

Sumith's source steps merged on top of Phases A/B/C: Step 1 pure-Rust
audio decoder/synth/mixer (BS.1770 loudness, limiter, beat grid),
overlay compositor (title/subtitle/fade/bars), muxed mp4/wav; Step 2
SDF sculpting + marching cubes, deterministic rigid-body physics,
instanced particle emitters; Step 3 2-bone IK, track on
part/instance/group, squash morphs, BLAS caching, GPU WGSL denoise +
temporal reprojection. Overlaps reconciled: his audio/overlay engine
with Phase C dialogue timing/SRT; his IK with Phase B clips (biped
preset includes arm/leg IK chains). CPU-side features verified in the
merge; GPU temporal/parity/speed claims remain unverified until run on
real GPU hardware.

## AI-Director Step 4 — neural rendering (merged 2027-01-01)

Embedded neural denoiser (UmbraMicroNet 1x) + 2x super-resolution
(UmbraSuperNet2x): ~1.39 MB FP16 weights (`UMBRWTS2`) trained on own
procedural captures via `umbra_capture`, pure-WGSL inference with
G-buffer guides (albedo/roughness/normal/metallic/world-pos/hit) and
temporal history on GPU; pure-Rust CPU inference with the same weights
(`umbra_render::neural_cpu`) for `--backend cpu` or no GPU adapter
(deterministic, stateless per frame, much slower). Wired through DSL
`render { neural/upscale }`, CLI `--neural`/`--upscale 1|2`, MCP and
worker args + telemetry, facade `RenderOptions::neural/upscale`.
Off by default; raster/tiny frames fall back to À-Trous; upscale is
capped to 1|2 with output dims under the existing pixel cap. Status:
experimental — author RTX 3050 PSNR/latency numbers attributed and
unverified; CPU path verified (determinism, PSNR vs reference/À-Trous)
on a no-GPU VM. Trained on few procedural families; unseen-scene
quality (character close-ups) needs visual checks.

## Phase D trust & loop closure (2026-12-31)

External-review fixes, verified in workspace: one strict-validation
contract across check/render/frames/storyboard/movie (spatial findings
are `SCN008` warnings non-strict, `SCN007` errors strict, with a
0.1 m intentional-contact tolerance on strict penetration); spatial
audit broadphase sweep with no silent 128-part cap (pair budget
exhaustion reports `audit_truncated`); MCP render/storyboard return
base64 PNG image content blocks and a `umbra_movie` tool exists;
emissive meshes group into one area-sampled mesh light on CPU (GPU
still expands per-triangle internally); documentation truth pass
(RIS not ReSTIR, stylised sky, GPU software-fallback behaviour);
`render_frames` empty range is a typed error, not a panic. Verified at Phase D:
131/131 workspace tests (release, `--locked`), fmt/clippy clean; Cornell golden
hash changed with grouped emitter sampling. A cross-platform workflow checks
formatting, Clippy, locked workspace tests, and the `umbra` facade with default
features disabled. Physical GPU configurations remain uncertified until the
evidence gate in docs/FEATURES.md is met.

Hardening step 1 (2027-01-01, no new features): render quality presets
(preview/draft/final) across facade/CLI/MCP/movie DSL with explicit-flag
override; `--seed-mode stable` against temporal boiling; sequence cache
(static scenes compile+audit once, animated non-strict audits first frame
only, strict still audits every frame); 6-scene exact-hash visual
regression suite (`crates/umbra/tests/visual.rs`); benchmark harness
(`--example bench`) + docs/BENCHMARKS.md baselines. Measured honestly:
sequence cache is within noise on current scenes (PNG encode + raster
render dominate), it removes the part-count-growing audit/compile term.

### Limit-test pipeline fixes (2027-01-01)

Movie pipeline mixes shot scene `audio` with dialogue (loudness-normalized
together), single-render `-o mix.wav` works, `umbra movie` reports per-frame
progress (stderr; structured in JSON mode) and `--resume` reuses valid
frames, penetration diagnostics/reports are capped with summaries and
explicit totals (strict contract unchanged), overlay/subtitle text scales
with neural upscale/output height, and neural below 16 spp warns `RND006`.

## Agent-loop reliability (2027-01-02)

CI checks formatting, Clippy, locked workspace tests on Linux and Windows,
plus a CPU-only `umbra` facade test run. MCP sequence/movie requests support
progress tokens and JSON-RPC cancellation at frame boundaries; completed
sequence frames are returned with hashes, while movie frames remain resumable
with `resume: true`. Single still renders are not interrupted mid-frame.
GPU hardware support remains uncertified until the evidence gate in
docs/FEATURES.md is satisfied. The v1 maintenance boundary defers new work on
Python/plugins and peripheral or Umbra-specific formats until the core agent
loop stays green.
