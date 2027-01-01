# Embedded neural weights

`umbra_1x.uwts.b64` and `umbra_2x.uwts.b64` are the trained weights
for Umbra's embedded neural denoiser (1x) and neural 2x
super-resolution, stored **base64-encoded as UTF-8 text** so the
repository contains no binary blobs. They are embedded via
`include_str!` and decoded once at runtime
(`umbra_render::neural_cpu::embedded_weights`, shared by the GPU
loader); decoded sizes are 790,272 and 665,640 bytes (~1.39 MB
combined; no runtime download, no external ML runtime — inference is
hand-written WGSL on GPU and a pure-Rust forward pass on CPU, see
`crates/umbra_render/src/neural_cpu.rs`). Raw `*.uwts` binaries are
gitignored; do not commit them.

## Provenance

- Trained by the project author on **own procedural captures** only:
  synthetic G-buffer + clean-reference frames (`.ucap`) exported from
  Umbra itself with the `umbra_capture` tool
  (`crates/umbra/src/bin/umbra_capture.rs`) from procedural scene
  families generated for training. No third-party datasets, no
  pretrained third-party model weights.
- 1x weights fine-tuned 2027-01-01 for dense/dark scenes: CPU
  G-buffer captures (256x144, 2-16 spp inputs, 128 spp references)
  from 14 own scenes (showcase cottage variants, forest/cottage/
  interior/character-closeup asset scenes, Lost Lamp, physics,
  mechanical); 1,500 Adam steps (64x64 patches, Charbonnier +
  gradient loss on log irradiance, flips/exposure augmentation,
  NumPy trainer mirroring `neural_cpu.rs`), then blended 50/50 with
  the original weights. Held-out frames (showcase f80, IK close-up,
  forest, Cornell; 192 spp references): mean log-PSNR improved at
  4/8/16 spp (29.89->31.02 / 31.99->32.70 / 33.28->33.62 dB) with
  Cornell not regressed; darkest-decile blacks remain somewhat
  lifted on dense scenes. 2x weights unchanged.
- License: same as the repository (Apache-2.0).
- SHA-256 of the **decoded** bytes (verify:
  `base64 -d umbra_1x.uwts.b64 | sha256sum`):
  - `umbra_1x.uwts` `4484bd1c06ef0608c6be0d3345618d6cc8914f9c1fffeee09561fe0117e6d15e`
  - `umbra_2x.uwts` `ca02b7d6447f1063473f4e3073dc6fcea8dd35933bf0235750213452c8b4d3e9`

## Format (`UMBRWTS2`)

Little-endian. 32-byte header: magic `UMBRWTS2`, kind id (1 = 1x
denoiser, 2 = 2x upscale), base/mid/deep channel widths (48/64/96),
layer count (12 for 1x, 11 for 2x), reserved. Then per layer: a
24-byte header (`out_c`, `in_c`, `kh`, `kw`, weight word count, bias
word count), followed by f16 weights packed two per u32 word in
`[out_v4][tap][in_v4][out_lane][in_lane]` order, then f32 biases.
Both loaders (GPU `neural.rs`, CPU `neural_cpu.rs`) validate magic,
shapes, payload sizes, and finiteness before use.

## Status: experimental

The nets were trained on a small set of procedural scene families, so
quality on unseen scene types (e.g. character close-ups) is not
guaranteed and may soften or hallucinate detail. Author-measured GPU
numbers (RTX 3050: 2-spp Cornell PSNR 18.4 dB À-Trous → 26.0 dB neural
1x; 720p 2x in 139–175 ms vs 1,391 ms 16-spp À-Trous) are
**unverified** on other hardware. CPU inference is verified for
correctness/determinism but is much slower than GPU. Neural rendering
is off by default; deterministic CPU goldens are unaffected.

Regenerating weights: capture training data with `umbra_capture`
(requires a GPU adapter), train externally, then base64-encode the
result (`base64 -w 76 umbra_1x.uwts > umbra_1x.uwts.b64`) and update
the SHA-256s above — the format above is the contract. Consider Git
LFS if weights grow substantially; at ~1.9 MB of base64 text plain git
storage is acceptable.
