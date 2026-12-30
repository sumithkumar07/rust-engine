# Umbra — Rules

These rules govern how Umbra is designed and built. Read docs/PLAN.md and docs/ARCHITECTURE.md alongside this file before making changes.

## Process rules
1. **Design before code.** Architecture, plan, dependencies, DSL, and CLI contracts are documented first; code must match them. Update the docs in the same change when a design decision changes.
2. **Phase discipline.** Do not start a later phase's features while the current phase's acceptance criteria in docs/PLAN.md are unmet. Record deviations in docs/PLAN.md.
3. **Verify every change.** Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` before declaring work done. Render smoke tests must produce a real, inspectable image.
4. **Update docs/PLAN.md** when a confirmed decision, constraint, or project state changes.

## Architecture rules
5. **Pure headless (D11).** No crate in any phase may depend on GUI/windowing crates or a display server; there is no editor/UI in Umbra.
6. **Own the core.** Never shell out to Blender, Sculta, Hullyeah, BoneDry, Jolteon, Planner, or any external engine to perform modeling, validation, or rendering.
7. **Trait boundaries.** Backends implement `RenderBackend`; importers/exporters implement `AssetImporter`/`AssetExporter`. Never branch on concrete backend types inside scene code.
8. **Two representations.** Authoring uses `SceneGraph`; rendering/export always uses immutable `CompiledScene`. Do not pass mutable scene graphs into render backends.
9. **Determinism.** No wall-clock time, no nondeterministic hash iteration, no cross-thread shared accumulation affecting output. RNG derives only from `(seed, pixel_x, pixel_y, sample_index)`. Every render must be reproducible with `--seed`.
10. **Interchange.** glTF 2.0 read/write stays compatible with Blender and UE5. Prefer open, documented formats.

## Agent-first interface rules
11. **`--json` on every command**, emitting exactly one JSON object on stdout conforming to `umbra/report/v1` (docs/CLI.md). Human output/progress goes to stderr only.
12. **Stable exit codes** per docs/CLI.md; never change their meanings.
13. **Actionable diagnostics.** Every error has a stable `code`, `severity`, `message`, `span` (line/column), and `hint` when possible. Unknown keys must list valid alternatives (fuzzy suggestions) so an agent can self-correct.
14. **No silent failures.** Missing/unsupported features must produce an explicit diagnostic, never an empty image or guessed default.

## Code rules
15. **Rust edition 2021+**, workspace crates under `crates/`, no circular crate dependencies. Dependency direction: `cli → scene/render/io → geom/dsl → math`.
16. **No panics in library code.** Use `Result` with typed errors; assertions only for internal invariants with clear messages. CLI may report errors cleanly and exit with the proper code.
17. **Minimal comments.** Prefer self-documenting names and strong types; comments only for non-obvious invariants, algorithms, or mathematical derivations.
18. **`#![forbid(unsafe_code)]` by default** in Phase 0. Any future unsafe (e.g. SIMD intrinsics) requires a documented safety invariant and benchmark justification.
19. **Testing.** Unit tests for lexer/parser/validation/BVH/sampling; integration tests for CLI JSON contracts; golden-image tests for deterministic renders.

## Dependency rules
20. **MIT / Apache-2.0 only.** No GPL/AGPL or proprietary-licensed crates.
21. **No heavyweight engine frameworks or external 3D tool binaries as dependencies.**
22. **Every new crate must be recorded** in docs/DEPENDENCIES.md with area, purpose, alternative considered, and license before it is added to Cargo.toml.

## Security & reliability
23. **No secrets, tokens, or absolute user-specific paths** in source or committed files (runtime paths from CLI/input only).
24. **Resource limits.** Bound image dimensions, samples, triangle counts, and recursion depth; reject absurd values with a diagnostic instead of OOM/crash.
25. **Input isolation.** `check` and parse never write files; imports resolve only within allowed paths, no arbitrary code execution from scene scripts.
