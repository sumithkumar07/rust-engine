# Umbra — CLI Contract (agent-first)

Binary: `umbra` (crate `umbra_cli`). Stable contract version: `umbra/report/v1`.

## Commands

| Command | Description |
|---|---|
| `umbra spec` | Print live <900-token DSL + CLI specification from parser tables |
| `umbra check <file.umbra> [--strict] [--json]` | Parse, evaluate, validate scene, and emit spatial/visibility audit (`camera_clearance`, penetrations, floating, near-miss, coverage) |
| `umbra render <file.umbra> [-o out.png] [--preview] [--strict] [flags] [--json]` | Validate then render a still image with luminance/coverage quality telemetry |
| `umbra info <file.umbra> [--json]` | Summarize scene stats (nodes, triangles, lights, materials, camera) and spatial audit |
| `umbra export <file.umbra> --format glb\|obj\|stl\|3mf\|usda\|ply\|fbx\|usdc\|abc -o out.glb [--scene] [--json]` | Compile scene and write interchange file (`3mf` export is experimental; `usdc`/`abc` are Umbra-specific container subsets) |
| `umbra pack <file.umbra> [-o out.upkg] [--json]` | Bundle script + referenced assets + SHA-256 `umbra_manifest.json` |
| `umbra batch <a.umbra> <b.umbra> -o out_dir [--json]` | Deterministically render multiple scenes in one batch |
| `umbra movie <film.movie> [-o film.mp4] [--resume] [--json]` | Render a `.movie` file (shots + timed dialogue) to MP4 with burned-in subtitles (scaled to output height), sidecar `.srt`, and muxed audio mixing scene `audio` tracks + dialogue (needs ffmpeg). Progress per frame on stderr (`umbra/progress/v1` JSON lines in `--json` mode); `--resume` reuses existing valid frame PNGs |
| `umbra mcp` | Run stdio JSON-RPC 2.0 MCP server (`umbra_spec`, `umbra_check`, `umbra_render`, `umbra_render_sequence`, `umbra_storyboard`, `umbra_movie`, `umbra_export`) |
| `umbra worker` | Run persistent JSON-lines warm worker keeping the `wgpu` device, pipelines, and BLAS caches hot across requests |

### Common flags
- `--json`: machine-readable single JSON object on **stdout**, nothing else. Human progress/diagnostics go to stderr.
- `--force`: render/export even if validation reports errors (errors still listed in report).
- `--seed N`: deterministic RNG seed; overrides script.
- `--samples N`, `--width N`, `--height N`: override script `render` settings.
- `--preview`: 480x270, 16 samples, fast feedback for agent iteration; output defaults to `preview.png`.
- `--quality preview|draft|final`: render-quality preset bundle, all denoised — preview 480x270/16spp, draft (alias review) 960x540/32spp, final 1280x720/128spp. Explicit `--width/--height/--samples/--preview` override the preset. Also `quality`/`seed_mode` keys in `.movie` files and `quality`/`seed_mode` args on MCP render tools. See docs/BENCHMARKS.md for measured preset costs.
- `--seed-mode temporal|stable`: sequence RNG strategy. `temporal` (default) hashes the seed per frame (uncorrelated noise, can boil at low spp); `stable` reuses one seed every frame (screen-space-fixed grain, no boiling). Both deterministic.
- `--backend cpu|gpu|raster|gpu-raster`: select `RenderBackend` (`cpu` path tracer, `gpu` wgpu compute path tracer, `raster` CPU shadow-mapped PBR rasterizer, `gpu-raster` wgpu hardware raster preview).
- `--post-pass <name>`: apply deterministic post-process plugin (`bloom`, `vignette`).
- `--tonemap agx|aces|none`.
- `--exposure EV`: photographic exposure compensation in EV (`-20..20`), applied consistently across `cpu`, `gpu`, `raster`, and `gpu-raster`.
- `--strict`: promote severe spatial/visibility/quality oracle issues (`SCN007`, camera inside solid, 0 visible hero geometry, penetrations, non-finite/clipped render failures) to validation errors.
- `--denoise`: apply deterministic edge-preserving À-Trous denoising before tonemapping (`cpu`, and pure-WGSL GPU À-Trous + variance-clipped temporal reprojection on `--backend gpu` sequences).
- `--neural`: enable the embedded neural denoiser (UmbraMicroNet 1x, ~1.39 MB embedded weights, experimental). On `--backend gpu` with an adapter it runs as WGSL compute with temporal history in sequences; on `--backend cpu`, or `--backend gpu` with no adapter / no `gpu` feature, the same weights run as CPU inference (pure Rust, deterministic, much slower, stateless per frame). Raster backends and frames <8px fall back to À-Trous. Also DSL `render { neural true; }`, MCP `neural` arg, telemetry `render.neural`.
- `--upscale 1|2`: neural super-resolution factor (`1` = native, `2` = half-resolution quarter-ray trace + 2x UmbraSuperNet2x; implies `--neural`). Other values are a usage error (exit 5, `SCN005`); `--upscale 1` alone does not enable neural. 2x needs even output dims ≥16, else it renders 1x. Output dims stay under the existing pixel cap. Also DSL `render { upscale 2; }`, MCP `upscale` arg, telemetry `render.upscale`. Neural below 16 spp warns `RND006` (grain/lifted blacks on dense scenes); overlay text scales with the upscale factor.
- `--restir`: enable single-point RIS candidate resampling across multiple scene lights (flag name kept for compatibility; this is not temporal/spatial ReSTIR).
- `--frame N`: evaluate keyframe animation, rigid-body physics, particles, and 2-bone IK at frame `N` before `check`, `info`, `export`, or single-frame `render`.
- `--frames START:END`: render a deterministic sequence (up to `1000` frames; writes `<stem>_0000.png`, substitutes `{frame}` in `-o`, writes `-o mix.wav`, or muxes H.264+AAC `-o movie.mp4` using `ffmpeg` side-by-side or on PATH) and report each frame in `render.frames`. Without `--frames`, `render scene.umbra -o mix.wav` mixes the full scene audio timeline to WAV (no image rendered).
- `--storyboard COUNT`: with `--frames START:END`, sample `COUNT` (`1..=64`) frames evenly into one labeled contact-sheet PNG (`render.columns`, `render.rows`, `render.tiles`).
- `--shutter VAL`: shutter duration in frames (`0.0..=1.0`, default `0.0`) for sub-frame camera/object/light motion blur (accumulated in VRAM on `--backend gpu`).
- `--fps N`: frame rate (`1..=120`, default `24`) for `.mp4` sequence video encoding.
- `--verbose`: debug logging to stderr.
- `--schema`: print the JSON report schema version and exit.

MCP sequence and movie calls accept progress tokens via `_meta.progressToken`
and emit per-frame `notifications/progress`. `notifications/cancelled` stops
these jobs at a frame boundary; completed PNG frames are retained. For a
cancelled movie, call `umbra_movie` again with `"resume": true` to reuse
completed frames. Single-image renders are not interruptible mid-frame.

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
    "nodes": 9,
    "triangles": 428,
    "materials": 5,
    "lights": 1,
    "camera": "main",
    "bounds": { "min": [-1.25, 0.0, -1.55], "max": [1.25, 3.0, 1.5] }
  },
  "render": {
    "backend": "cpu",
    "width": 640,
    "height": 480,
    "samples": 64,
    "seed": 42,
    "tonemap": "agx",
    "rays": 19660800,
    "duration_ms": 1234,
    "output": "render.png",
    "output_sha256": "..."
  }
}
```

Fields omitted for commands where they don't apply. `status` ∈ `ok | warning | error`. On parse errors, `scene` and `render` may be omitted.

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
