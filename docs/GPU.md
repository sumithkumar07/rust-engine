# GPU evidence matrix

GPU support is optional and experimental. Nothing here certifies a
configuration until the gate in FEATURES.md is met (commit, OS, GPU,
driver, backend recorded; parity scenes within MAE/PSNR bounds).

## Verified (author hardware, outputs independently checked)

| Date | Hardware | Workload | Result |
|---|---|---|---|
| 2027-01-01 | RTX 3050 (driver not recorded) | Cornell, GPU neural 2x, 640x360 out, 4 spp | 94 ms, exit 0, finite pixels, strict pass |
| 2027-01-01 | RTX 3050 | Cornell, GPU plain, 640x360, 4 spp | 577 ms (neural 2x ~6x faster at this size) |
| 2027-01-01 | RTX 3050 | Lost Lamp close-up, GPU neural 2x, 8 spp | 98 ms, exit 0, strict pass |

## Verified (no-GPU environments)

- CPU neural inference (same embedded weights) is deterministic and
  PSNR-tested: Cornell 240x136/2spp raw 15.00 dB, À-Trous 26.73 dB,
  neural 1x 27.89 dB vs 512 spp reference.
- Software adapters (WARP/Microsoft Basic Render, llvmpipe,
  SwiftShader) are rejected by default with typed `RND003`
  (`UMBRA_GPU_ALLOW_SOFTWARE=1` opts in, `UMBRA_DISABLE_GPU=1` forces
  no-GPU). Windows CI proved WARP compute dispatch aborts the process.

## Unverified — do not claim

- Formal CPU/GPU parity (MAE/PSNR gate) on any adapter.
- GPU temporal denoising quality/stability over sequences.
- GPU neural parity vs CPU neural; 2x weights not retrained.
- Any GPU speed claim beyond the three rows above; driver/backend
  metadata for those rows was not recorded, so they are evidence the
  path works and is fast on one card, not a support commitment.

## To certify a configuration

Record commit, OS, GPU model/vendor, driver, wgpu backend/adapter,
hardware vs software. Run GPU path tracer, raster, denoiser, temporal
sequence, and neural smoke tests; require finite output and no device
validation errors; parity scenes (Cornell, Mechanical, imported GLB,
material-graph, sky/fog) MAE < 18 and PSNR > 18 dB (denoised Cornell
MAE < 14, PSNR > 20 dB). Add the row here with full metadata.
