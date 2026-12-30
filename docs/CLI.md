# Umbra — CLI Contract (agent-first)

Binary: `umbra` (crate `umbra_cli`). Stable contract version: `umbra/report/v1`.

## Commands

| Command | Description |
|---|---|
| `umbra check <file.umbra> [--json]` | Parse, evaluate, and validate scene; prints diagnostics, never renders |
| `umbra render <file.umbra> [-o out.png] [--preview] [flags] [--json]` | Validate then render a still image |
| `umbra info <file.umbra> [--json]` | Summarize scene stats (nodes, triangles, lights, materials, camera) |
| `umbra export <file.umbra> --format glb\|obj\|stl\|3mf\|usda\|ply\|fbx\|usdc\|abc -o out.glb [--scene] [--json]` | Compile scene and write interchange file (`usdc`/`abc` are Umbra-specific container subsets; `glb`/`obj`/`stl`/`3mf`/`usda`/`ply`/`fbx` target standard open formats) |
| `umbra pack <file.umbra> [-o out.upkg] [--json]` | Bundle script + referenced assets + SHA-256 `umbra_manifest.json` |
| `umbra batch <a.umbra> <b.umbra> -o out_dir [--json]` | Deterministically render multiple scenes in one batch |

### Common flags
- `--json`: machine-readable single JSON object on **stdout**, nothing else. Human progress/diagnostics go to stderr.
- `--force`: render/export even if validation reports errors (errors still listed in report).
- `--seed N`: deterministic RNG seed; overrides script.
- `--samples N`, `--width N`, `--height N`: override script `render` settings.
- `--preview`: 480x270, 16 samples, fast feedback for agent iteration; output defaults to `preview.png`.
- `--backend cpu|gpu|raster|gpu-raster`: select `RenderBackend` (`cpu` path tracer, `gpu` wgpu compute path tracer, `raster` CPU shadow-mapped PBR rasterizer, `gpu-raster` wgpu hardware raster preview).
- `--post-pass <name>`: apply deterministic post-process plugin (`bloom`, `vignette`).
- `--tonemap agx|aces|none`.
- `--denoise`: apply deterministic edge-preserving À-Trous denoising before tonemapping.
- `--restir`: enable RIS / reservoir candidate resampling across multiple scene lights.
- `--frame N`: evaluate keyframe animation at frame `N` before `check`, `info`, `export`, or single-frame `render`.
- `--frames START:END`: render a deterministic frame sequence (up to `1000` frames; writes `<stem>_0000.png` or substitutes `{frame}` in `-o`) and report each frame in `render.frames`.
- `--verbose`: debug logging to stderr.
- `--schema`: print the JSON report schema version and exit.

## Exit codes (stable)

| Code | Meaning |
|---|---|
| `0` | Success (warnings allowed) |
| `1` | Validation failed (`check`, or `render` without `--force`) |
| `2` | Parse / DSL syntax error |
| `3` | I/O error (missing file, unwritable output, unsupported asset) |
| `4` | Render error (backend failure, out of memory) |
| `5` | Unsupported feature / invalid CLI usage |

Agents should treat non-zero codes as hard signals and read the JSON `diagnostics` array for exact fixes.

## JSON report schema (`umbra/report/v1`)

```json
{
  "schema": "umbra/report/v1",
  "command": "render",
  "engine_version": "0.1.0",
  "status": "ok",
  "exit_code": 0,
  "input": "examples/cornell.umbra",
  "diagnostics": [
    {
      "code": "GEO002",
      "severity": "error",
      "message": "degenerate triangle (zero area)",
      "span": { "file": "examples/cornell.umbra", "line": 12, "column": 5 },
      "hint": "check primitive dimensions for zero scale"
    }
  ],
  "scene": {
    "nodes": 8,
    "triangles": 1022,
    "materials": 6,
    "blas_count": 7,
    "tlas_instances": 7,
    "lights": 12,
    "camera": "main",
    "bounds": { "min": [-4.0, 0.0, -4.0], "max": [4.0, 3.0, 4.0] }
  },
  "render": {
    "backend": "cpu",
    "width": 480,
    "height": 270,
    "samples": 16,
    "seed": 42,
    "tonemap": "agx",
    "denoise": true,
    "frame": 0.0,
    "rays": 2073600,
    "duration_ms": 1234,
    "output": "render.png",
    "output_sha256": "..."
  }
}
```

Example values are illustrative. Fields omitted for commands where they don't apply. `export` reports add an `export` object (`format`, `scene`, `output`, `output_sha256`, `bytes`); `pack` adds `package`; `batch` adds `batch` with per-file reports. `status` ∈ `ok | warning | error`. On parse errors, `scene` and `render` may be omitted.

## Diagnostic code namespaces
- `DSL###` — lexing/parsing/syntax
- `SCN###` — scene graph, references, transforms, camera, lights
- `GEO###` — mesh geometry & topology
- `MAT###` — material parameters
- `IO####` — file/asset loading and writing
- `RND###` — render backend failures

## Determinism & agent contract
- With `--json`, stdout is exactly one JSON object; no ANSI escapes, no progress bars.
- With a fixed `--seed`, identical scripts produce byte-identical PNGs and JSON reports (excluding `duration_ms`).
- `check` never writes files or creates directories.
- `render` creates parent directories for `-o` only if explicitly given a path.
