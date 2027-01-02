# Feature truth table

Status as of hardening step 2. "Solid" = tested, used by the movie/agent
path, documented for agents. "Experimental" = exists and compiles, thin
tests or not wired into the main path; do not promise it to users.
Removal candidates are flagged for the maintainer's decision, not deleted
silently.

| Feature | Status | Evidence / notes |
|---|---|---|
| DSL + diagnostics + `spec` + audit/strict | Solid | Fuzz/property tests (`crates/umbra/tests/fuzz_hardening.rs`), one strict contract |
| Director / movie DSL / dialogue / SRT | Solid | Phase A/C + limit-fix tests; subtitles burned via ffmpeg (scaled to output height), sidecar `.srt`; scene `audio` + dialogue mixed together; per-frame progress + `--resume` |
| Overlay title/subtitle/fade/bars | Solid | In-engine compositor; distinct from dialogue SRT burn (different output, both kept deliberately) |
| Characters, clips, IK, attach | Solid | Phase B + Step 3 tests |
| Asset presets (`use robot as hero`) | Solid | Phase C tests, expansion fuzzed |
| MCP 7 tools (image blocks, movie, job control) | Solid | stdio protocol tests; per-frame progress, frame-boundary cancellation, retained sequence output, and movie resume tests |
| CSG / subdiv / tube / cyclorama / SDF | Solid | Geometry + visual golden tests |
| Physics, particles | Solid | Step 2 tests + visual golden |
| Audio synth/mixer/WAV, loudness | Solid | Step 1 tests; WAV decoder fuzzed, rate/output capped |
| Material nodes (`node base marble …`) | Solid | CPU+GPU evaluation; `feature_truth.rs` tests; spec + AGENTS documented |
| Clearcoat, transmission, dispersion | Solid | Render + glTF extension round-trip tests |
| HDRI environment (`environment { hdri "…" }`) | Solid | CDF sampling; render test with injected texture; file loading sandboxed |
| CPU path tracer, raster preview | Solid | Determinism + visual goldens |
| GPU path tracer / raster / temporal denoise | Experimental (unverified) | Code + WGSL exist, tests skip without adapter; parity/speed not verified on real GPU |
| Neural denoiser + 2x upscale (`--neural`, `--upscale 1|2`) | Experimental | Embedded ~1.39 MB weights (own procedural captures, `crates/umbra_gpu/weights/README.md`); GPU WGSL inference + temporal history unverified on real GPU (author RTX 3050 numbers attributed, unverified); CPU inference (`umbra_render::neural_cpu`, same weights) verified deterministic + PSNR-tested on no-GPU VM, much slower, stateless per frame. Off by default; raster/tiny frames fall back to À-Trous. 1x fine-tuned 2027-01-01 on dense/dark own captures + 50/50 blend with original (held-out log-PSNR +1.13/+0.71/+0.34 dB at 4/8/16 spp, Cornell not regressed; see weights README); still may soften/hallucinate on unseen scenes; `RND006` warns below 16 spp (grain/lifted blacks on dense scenes) |
| glTF/GLB import+export | Solid | Khronos-validated externally; importer fuzzed, accessor/index caps |
| OBJ/STL/PLY/FBX/USDA import | Solid (subsets) | ASCII/subset importers, fuzzed; FBX = ASCII mesh subset only |
| 3MF export | Experimental | Export-only, one round-trip test |
| `.usdc` / `.abc` containers | Experimental | Umbra-specific subsets, not OpenUSD Crate / Alembic Ogawa |
| `.vdb` (`UMB_UVDB`) voxel grid | Experimental, library-only | Dense-grid container + trilinear sampling in `umbra_io`; **not** OpenVDB, **not** wired into CLI/renderer/movie. Decision: keep library-only until a volume-rendering need is approved |
| `.upkg` pack | Experimental | SHA-256 bundle; missing-asset behaviour is a known gap |
| Plugin post-passes (`--post-pass bloom\|vignette`) | Experimental | In-process Rust registry only; no dynamic/WASM loading. Removal candidate if unused |
| Python bindings (`umbra_py`) | Experimental, untested | Thin pyo3 wrapper, no pyproject/stubs/tests. Removal-or-invest candidate for maintainer decision |
| Worker mode | Solid | Persistent stdio worker; warm-GPU benefit unverified |
| Facade file API (`check_file`, `render_file`, `export_file`, `load_and_compile`, `resolve_backend`, `sample_storyboard_frames`, `find_ffmpeg`, `ffmpeg_available`) | Solid | Plausible library API, now covered by `feature_truth.rs`; kept public deliberately |

## GPU verification gate

GPU support is optional and is not certified for any physical adapter until a
hardware run is recorded. A successful software/fallback-adapter run proves
that the code path can start; it is not evidence of hardware parity or speed.

Before calling a GPU configuration supported, record the Umbra commit, OS,
GPU model/vendor, driver, `wgpu` backend/adapter, and whether the adapter is
hardware or software. Run the GPU path-tracer, raster, denoiser, temporal
sequence, and neural smoke tests on that adapter; require finite output and
no device validation errors. For CPU/GPU parity use the fixed Cornell,
Mechanical, imported-GLB, material-graph, and sky/fog scenes: MAE < 18 and
PSNR > 18 dB for the general set; denoised Cornell MAE < 14 and PSNR > 20 dB.
These are correctness gates, not a claim of cross-device bit identity.
Publish performance numbers only with the full hardware/driver/backend
metadata and workload settings. The current verified-hardware matrix is
empty; software adapters and unverified author measurements do not count.

Software adapters (WARP/Microsoft Basic Render Driver, llvmpipe,
SwiftShader) are rejected by default with a typed `RND003` error: on
GPU-less Windows CI runners, compute dispatch on WARP aborted the process
with empty stdout/stderr instead of returning a report. Set
`UMBRA_GPU_ALLOW_SOFTWARE=1` to opt in, or `UMBRA_DISABLE_GPU=1` to force
the no-GPU path.

## v1 maintenance boundary

The v1 reliability target is the deterministic CPU engine and its agent loop:
the Rust facade, DSL/check diagnostics, CLI JSON contract, seven MCP tools,
and core scene/movie rendering. Keep GLB, OBJ, and STL as the primary
interchange path. Do not expand peripheral formats or integrations until CI
and this core workflow remain green.

Existing experimental APIs are retained for compatibility, but are not v1
support commitments and should not receive feature expansion before the core
gate is met: Python bindings and plugins; 3MF; `.usdc`, `.abc`, `.vdb`, and
`.upkg` Umbra-specific containers; and unverified GPU/neural-GPU paths. Their
status must remain explicit in release notes and agent-facing specs. Revisit
each surface only with an owner, a testable acceptance criterion, and a
decision to invest, deprecate, or remove it.

## Safety limits (malformed-input hardening)

Parsers/importers return typed errors instead of panicking or allocating
without bound: scene source ≤ 8 MiB, movie source ≤ 1 MiB, list/expression
nesting caps, render ≤ 8192×8192 and ≤ 33,177,600 pixels, samples ≤ 4096,
neural `upscale` ∈ {1,2} with output dims under the same pixel cap, array result ≤ 2M vertices/triangles, importer header counts capped by
file size / element limits, glTF node depth ≤ 512, WAV rate 1–384 kHz with
resample output capped. `--force` bypasses scene validation, never these
allocation limits.
