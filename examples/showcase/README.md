# The Lamplighter — showcase scene

Art-directed proof scene: a rigged robot walks a stone path to a cottage
lamp at dusk and waves. Procedural geometry + material nodes only — no
external assets, no texture maps. ~170k triangles, 27 lights.

```bash
# Check it (fast, no render):
cargo run --release --bin umbra -- check examples/showcase/showcase.umbra --json
# Preview frame (480x270):
cargo run --release --bin umbra -- render examples/showcase/showcase.umbra --quality preview --frame 80 -o lamplighter.png --json
# Final still (1280x720, 128 spp — minutes on CPU, faster on GPU):
cargo run --release --bin umbra -- render examples/showcase/showcase.umbra --quality final --frame 80 -o lamplighter-final.png --json
```

Techniques: biped rig + walk/wave clips, SDF trees/rocks, subdiv/bevel
cottage, lathe lamp, procedural material nodes (noise/marble/voronoi),
clearcoat paint, emissive practicals, fog, thin-lens DOF, camera dolly,
particle fireflies. Honest ceiling: stylized-cute and sharp at
draft/final — not photoreal. No facial rig, cloth, or texture maps.
