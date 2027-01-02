# Contributing to Umbra

Umbra is early (0.1.0). The reliability target is the deterministic CPU
engine and its agent loop; experimental surfaces (GPU, neural GPU,
Python, plugin, VDB, subset formats) should not grow without an owner
and a testable acceptance criterion — see docs/FEATURES.md.

## Workflow

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked
```

- Every behavior change needs a test. Diagnostics must stay
  deterministic (sort anything built from hash-map iteration) and carry
  stable codes, spans where source exists, and a useful hint.
- Keep the facade API in `crates/umbra` small; put capability in the
  internal crates and expose it deliberately.
- Honesty rule: docs and specs must not claim more than tests prove.
  Mark unverified GPU/neural claims as unverified, with hardware named.
- Parsers/importers must return typed errors on malformed input — never
  panic, never allocate without a cap. `--force` never bypasses caps.
- Visual claims need a render at stated settings (preset, spp,
  resolution, backend), not just test counts.

## Pull requests

Small, single-purpose PRs with the test output in the description.
Note any behavior change for agents (JSON schema is additive-only within
`umbra/report/v1`). By contributing you agree your work is licensed
under Apache-2.0.
