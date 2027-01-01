# Benchmarks

Run from the repo root:

```bash
cargo run --release --example bench            # full (incl. draft/final presets)
cargo run --release --example bench -- --quick # check/preview/raster/sequences
```

Numbers are **machine-specific**. Record the machine with the numbers;
never quote them as universal. Baseline below: Roman's Linux VM,
4 vCPU, ~7 GB RAM, release build, 2027-01-01, hardening step 1.
The repo owner's PC measured ~4-10x faster (external review:
CPU preview 437 ms, raster 19 ms); GPU unverified on this VM.

## Quality presets (hardening step 1)

| Preset | Resolution | Samples | Denoise | Use |
|---|---|---|---|---|
| `preview` | 480x270 | 16 | yes | agent iteration (pair with `--backend raster` for framing) |
| `draft` (alias `review`) | 960x540 | 32 | yes | review cuts |
| `final` | 1280x720 | 128 | yes | delivery (prefer GPU where available) |

Explicit `--width/--height/--samples/--preview` override a preset.
`--seed-mode stable` reuses one seed per sequence (no temporal
boiling at low spp); `temporal` (default) decorrelates per frame.

Live preset cost, rigged shot1, this VM (CLI wall time):
preview 2.2 s, draft 15.2 s, final 99.4 s. A 15 s film at final
preset on this VM is hours of CPU; that is what GPU/owner hardware
is for. Preview exists so agents iterate at seconds, not minutes.

## Baseline (bench --quick, best of runs, ms)

| Scene | check | preview CPU | preview raster | seq raster 24f | seq CPU preview 12f |
|---|---|---|---|---|---|
| Cornell | 5.0 | 4896 | 20 | 843 | 63788 |
| Mechanical | 4.4 | 2178 | 21 | 633 | 24984 |
| Rigged shot1 | 19.6 | 1818 | 39 | 828 | 24500 |
| Lost Lamp shot3 | 48.2 | 3394 | 90 | 1396 | 41476 |

## Sequence overhead (before/after hardening step 1)

CLI wall time, 480x270 raster, 24 frames, this VM:

| Sequence | Before | After |
|---|---|---|
| Rigged shot1 (animated) | 0.99-1.05 s | 1.00-1.08 s |
| Cornell (static) | 1.02-1.06 s | 0.92-1.00 s |
| Rigged CPU 12f 16spp denoise | 24.6-25.7 s | 24.0-24.5 s |

Honest read: on these scenes compile+audit was **not** the dominant
sequence cost (raster render + PNG encode is), so the cache is
within noise here. It still removes per-frame audit (animated,
non-strict) and per-frame compile+audit (static scenes), which is
the term that grows with part count — `check` on Lost Lamp shot3
(parse+build+compile+audit) is already 48 ms. Strict sequences
still audit every frame by design (one strict contract).

## Quality reference (from hardening audit)

Cornell 480x270 PSNR vs 512 spp denoised reference: 8 spp 37.0 dB,
16 spp 43.1, 64 spp 50.9, 256 spp 56.4 (denoised). Perceived blur
at preview settings is mostly resolution upscale + aggressive
denoise at low spp + temporal boiling; presets + stable seeds are
the mitigation, final preset is the cure.

## Neural rendering (Step 4, experimental)

CPU inference measured on a 4-core no-GPU VM (release, Cornell,
2 spp, total render incl. trace): 240x136 neural 1x ~1.0 s,
480x270 neural 1x ~3.9 s, 480x270 output via 2x (240x135 trace)
~1.0 s, 960x540 output via 2x (480x270 trace) ~4.3 s. Deterministic
(byte-identical reruns). Quality at 240x136/2spp vs 512 spp CPU
reference: raw 15.0 dB, À-Trous 26.7 dB, neural 1x 27.9 dB,
neural 2x 25.1 dB PSNR. GPU inference is expected to be far faster
(author-measured on RTX 3050: 720p 2x in 139–175 ms, 2-spp Cornell
PSNR 18.4 dB À-Trous → 26.0 dB neural 1x) — **unverified** on other
hardware. CPU neural is for correctness/no-GPU use, not speed.
