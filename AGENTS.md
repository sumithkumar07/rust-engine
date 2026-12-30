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

// 1. Check first. Never render a scene you have not checked.
let report = umbra::check(&scene);
if !report.ok() {
    for d in &report.diagnostics {
        // d.code (stable, e.g. "SCN001"), d.span.line/column,
        // d.message, d.hint (often lists the valid choices)
        eprintln!("{}[{}] {}:{} {}", d.severity, d.code, d.span.line, d.span.column, d.message);
    }
    // Fix the script using the hints, then check again.
}

// 2. Render a preview for visual inspection (denoised; raw previews are noisy).
let render = umbra::render(
    &scene,
    std::path::Path::new("preview.png"),
    &umbra::Options::preview(),
);
assert!(render.report.ok());

// 3. Export for other tools (Blender, UE5, web viewers).
let export = umbra::export(
    &scene,
    umbra::ExportFormat::Glb,
    std::path::Path::new("scene.glb"),
    &umbra::Options::default(),
);
assert!(export.report.ok());
```

File-based variants (`check_file`, `render_file`, `export_file`) resolve
relative asset paths against the scene file's directory, sandboxed so paths
cannot escape it.

## Use it as a CLI (any language)

```bash
cargo run --release --bin umbra -- check  scene.umbra --json
cargo run --release --bin umbra -- render scene.umbra --preview --denoise -o preview.png --json
cargo run --release --bin umbra -- export scene.umbra --format glb -o scene.glb --json
cargo run --release --bin umbra -- info   scene.umbra --json
cargo run --release --bin umbra -- pack   scene.umbra -o scene.upkg --json
cargo run --release --bin umbra -- batch  a.umbra b.umbra -o out_dir --json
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
- **Exit codes / `Report::exit_code` are hard signals:** 0 ok, 1 validation,
  2 parse, 3 I/O, 4 render, 5 invalid usage.
- **Determinism:** with a fixed `seed`, identical scripts produce
  byte-identical PNGs and exports across runs on the same backend (CPU
  backend verified byte-identical across Windows/Linux for the Cornell
  example; GPU uses a different RNG and feature subset, so do not expect
  CPU/GPU byte parity). Compare `output_sha256` to verify nothing changed.
- **Preview first:** `--preview` / `Options::preview()` is 480x270 at
  16 samples. Always denoise previews. Raise samples/resolution only for
  final renders.
- **Backends:** `cpu` (deterministic path tracer, default), `raster` (fast
  CPU rasterizer, lighting differs from path tracer), `gpu` / `gpu-raster`
  (headless wgpu; fails cleanly with `RND003` when no adapter exists — never
  silently falls back).
- **Formats:** `glb`, `obj`, `stl`, `3mf`, `usda`, `ply`, `fbx` target
  standard open interchange (fbx = 7.4 ASCII mesh subset). `usdc` and `abc`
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
