# Umbra — Dependencies & Libraries

Policy: write our own architecture, algorithms, language, scene graph, geometry kernel, and renderers. Use small, well-maintained libraries for commodity tasks (math types, image codecs, thread pool, CLI parsing). All dependencies must be MIT or Apache-2.0 (dual-license preferred) so the engine can be distributed freely. Any new dependency must be added to this table with a justification before use ([RULES.md](../RULES.md)).

## Actual dependencies (v0.1, verified from Cargo.toml files)

`image` (umbra_io), `clap` (umbra_cli), `serde_json` (umbra_cli/umbra_io/umbra_plugin),
`rayon` (umbra_render), `wgpu` (umbra_gpu), `pyo3` (umbra_py), and `criterion`
(dev-only, umbra_render benches). Everything else in the tables below is
planned/candidate, not currently used — in particular there is no `thiserror`,
`miette`, `serde` derive, `log`/`tracing`, `indicatif`, `gltf`, `oidn`, `half`,
or `insta` in the tree.

## Phase 0 — CPU headless core (planned inventory)

| Crate | Area | Purpose | What we write instead | License |
|---|---|---|---|---|
| *(none)* | `umbra_math` | — | Own `Vec3`, `Mat4`, `Mat3`, `Ray`, `Aabb`, `Onb`, sampling, deterministic `Rng` | — |
| `rayon` | `umbra_render` | Deterministic tile-level parallel accumulation | Own work scheduling/pixel ownership | MIT / Apache-2.0 |
| `image` | `umbra_io` | PNG/EXR/HDR/JPEG encode & decode | Own framebuffer, tonemapping, color conversion | MIT / Apache-2.0 |
| `png` / `exr` | `umbra_io` | Direct PNG/EXR codecs when needed | — | MIT / Apache-2.0 |
| `clap` (derive) | `umbra_cli` | Argument parsing, help, subcommands | Own command dispatch & JSON reports | MIT / Apache-2.0 |
| `thiserror` | all | Typed error enums | Own diagnostics & error codes | MIT / Apache-2.0 |
| `miette` | `umbra_dsl`, CLI | Human-readable errors with source spans | Own span tracking & hint system | MIT / Apache-2.0 |
| `serde`, `serde_json` | all | `--json` reports and config serialization | Own report schema (defined in CLI.md) | MIT / Apache-2.0 |
| `log` + `env_logger` or `tracing` | all | Diagnostics/progress logging | — | MIT / Apache-2.0 |
| `indicatif` | CLI | Terminal progress for human runs | — | MIT / Apache-2.0 |

Owned from scratch in Phase 0: math types (`Vec3`, `Mat4`, `Ray`, `Aabb`, `Onb`, sampling, deterministic `Rng`), DSL lexer/parser/evaluator, `Mesh` + primitives, topology validator, binned SAH BVH, `SceneGraph` + `SceneCompiler` + `CompiledScene`, `RenderBackend` trait, CPU unidirectional path tracer (NEE/MIS, GGX/Lambert, deterministic hashing RNG, Russian roulette), firefly clamp, AgX/ACES tonemap, validation rules, JSON report contract.

## Phase 1 — Assets & GPU

| Crate | Area | Purpose | License |
|---|---|---|---|
| `gltf` / `gltf-json` | `umbra_io` | glTF 2.0 parsing helpers; own `.glb` writer/validator | MIT / Apache-2.0 |
| `wgpu` | `umbra_gpu` | Cross-platform GPU compute/graphics abstraction (Vulkan/DX12/Metal) | MIT / Apache-2.0 |
| `naga` | `umbra_gpu` | Shader IR validation/translation (transitive via wgpu) | MIT / Apache-2.0 |
| `oidn` (bindings) | `umbra_render` | Intel Open Image Denoise (CPU/GPU) | Apache-2.0 |
| `half` | `umbra_render` | f16 framebuffers / EXR | MIT / Apache-2.0 |
| `criterion` | `tests` | Performance benchmarks | MIT / Apache-2.0 |
| `insta` | `tests` | Snapshot tests for diagnostics/JSON | Apache-2.0 |

## Phase 2 — Modeling & scripting

| Crate | Area | Purpose | License |
|---|---|---|---|
| `pyo3` | `umbra_script` | Python bindings to the Rust core | MIT |
| `spade` or own | `umbra_geom` | Spatial structures if needed (own BVH remains primary) | MIT / Apache-2.0 |
| `manifold` (candidate) | `umbra_geom` | Option A: exact manifold CSG; Option B: own CSG kernel — decision gate G2 | Apache-2.0 |

## Phase 3 — Realtime headless

No windowing/UI crates. Realtime raster and rigging reuse the same core crates plus existing image/asset dependencies.

## Explicitly NOT used

- **Blender, UE5, Unity, Godot** — not dependencies, only interoperability targets via glTF/USD.
- **Sculta, Hullyeah, BoneDry, Jolteon, Planner** — separate ecosystems; their design ideas inform Umbra, their binaries are never invoked by the engine.
- **OpenUSD C++ SDK, Embree, OSL, OpenSubdiv, OpenVDB** — deferred until a concrete need justifies build complexity; prefer Rust-native implementations first.
- **CUDA / OptiX / proprietary SDKs** — avoided for portability; `wgpu` covers GPU portability.

## License of Umbra itself
Apache-2.0 (compatible with MIT/Apache dependencies, permissive for commercial and AI-agent use). Final choice confirmed at first release.
