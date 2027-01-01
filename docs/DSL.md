# Umbra — Declarative Scene Language (`.umbra`)

Design goals: small, unambiguous, deterministic, easy for an LLM to generate correctly, easy for a human to read. No control flow, no undefined behavior, no implicit globals. Every value is an explicit literal or a named reference.

## Lexical rules
- Comments: `//` to end of line.
- Whitespace: spaces/tabs/newlines; statements end with `;`.
- Identifiers: `[A-Za-z_][A-Za-z0-9_]*` (case-sensitive for keywords; names are quoted strings where spaces are allowed).
- Literals: `f32`/`i32` numbers, quoted strings `"..."`, booleans `true`/`false`, vectors `[x, y, z]` and `[x, y, z, w]`.
- Blocks: `{ ... }` with optional trailing `;` after closing brace.
- Spans: every token carries `(line, column, byte_offset)` for diagnostics.

## Top-level structure

```
import "assets/chair.glb" as chair;   // Phase 1; Phase 0 parses and reports as unsupported
scene "Cornell Box" { ... }           // optional wrapper; top-level statements also allowed
```

Inside a `scene` block (or at top level), statements:

| Statement | Meaning |
|---|---|
| `render { ... }` | Output resolution, samples, seed, tonemap, backend, output path |
| `camera <name> { ... }` | Camera definition; first camera is active unless `active_camera` set |
| `material <name> { ... }` | PBR material definition |
| `part "<name>" { ... }` | Mesh + transform + material |
| `group "<name>" { ... }` | Transform hierarchy containing parts/groups/instances |
| `instance <source> { ... }` | Instance of an imported asset or named mesh (Phase 0: named primitives) |
| `light <name> { ... }` | Light source |
| `environment { ... }` | World background / HDRI |
| `animate <target> { ... }` | Keyframe tracks for a part, group, or camera (Phase 1.5) |

### `animate` (Phase 1.5)
```
animate "tallbox" {
    interpolation linear;       // linear (default) | step
    pos 0 [-0.5, 0.6, -0.6];
    pos 24 [0.2, 0.6, -0.6];
    rot 0 [0, 18, 0];
    rot 24 [0, 108, 0];
}
```
Cameras can animate `pos`, `target`, and `fov` using the same `<key> <frame> <value>;` syntax.

## Statement fields

### `render`
```
render {
    width 960; height 540; samples 64; seed 42;
    tonemap "agx";          // agx | aces | none (Phase 0)
    max_bounces 8;
    output "render.png";
    // preview defaults applied with --preview: width 480, height 270, samples 16
}
```
All fields optional; CLI flags override script values.

### `camera`
```
camera main {
    type perspective;       // perspective | orthographic
    pos [0, 1.0, 4.0];
    target [0, 1.0, 0];
    up [0, 1, 0];           // default [0, 1, 0]
    fov 40;                 // vertical degrees, perspective only
    aperture 0.0;           // thin-lens radius (Phase 1)
    focus_distance 4.0;     // Phase 1
}
```
An orthographic camera uses `size` instead of `fov`.

### `material`
```
material gold {
    base [1.0, 0.77, 0.34];     // linear RGB or RGBA
    metallic 1.0;               // 0..1, default 0
    roughness 0.15;             // 0..1, default 0.5
    emission [0, 0, 0];         // linear RGB, default [0,0,0]
    emission_strength 1.0;      // default 1
    opacity 1.0;                // default 1
    ior 1.5;                    // default 1.5
    transmission 0.0;           // 0..1 dielectric transmission (Phase 1.4)
    clearcoat 0.0;              // 0..1 clearcoat layer (Phase 1.4)
    clearcoat_roughness 0.03;   // 0..1 clearcoat roughness (Phase 1.4)
    base_texture "albedo.png";          // Phase 1.2 (sRGB PNG/JPG or linear EXR/HDR)
    roughness_texture "rough.png";      // Phase 1.2 (linear G channel)
    metallic_texture "metal.png";       // Phase 1.2 (linear B channel)
    normal_texture "normal.png";        // Phase 1.2 (tangent-space normal map)
    emission_texture "emit.png";        // Phase 1.2 (sRGB/HDR multiplier)
}
```
Reserved for later phases: `subsurface`. Unknown keys are **parse errors** with a hint listing valid keys — critical for agent self-correction.

### `part` / `instance`
```
part "sphere" {
    mesh sphere 0.6;            // see primitives below
    material gold;
    pos [0, 0.6, 0];
    rot [0, 30, 0];             // Euler degrees, XYZ intrinsic
    scale [1, 1, 1];
}
```
Primitive syntax `mesh <primitive> <args...>`:
- `plane <size>` (XZ plane centered at origin, normal +Y)
- `box <width> <height> <depth>` or `box [w, h, d]`
- `sphere <radius>`
- `cylinder <radius> <height>`
- `cone <radius> <height>`
- `torus <major_radius> <minor_radius>`
- `disk <radius>`

`instance <name>` references an imported asset name or a `part` template; Phase 0 supports named primitive parts only.

### `group`
```
group "assembly" {
    pos [1, 0, 0];
    rot [0, 0, 15];
    part "bolt" { mesh cylinder 0.1 0.4; material steel; pos [0, 0.2, 0]; }
    part "head" { mesh box 0.3 0.1 0.3; material steel; pos [0, 0.45, 0]; }
}
```
Child transforms compose with the parent transform.

### `light`
```
light ceiling {
    type area;                  // area | directional | point | environment
    shape rect [2.0, 2.0];      // rect | disk | sphere (area only)
    pos [0, 3.4, 0];
    rot [90, 0, 0];             // area lights emit along local -Z
    color [1.0, 0.95, 0.9];
    power 120.0;                // watts
}
```
- `directional`: `direction [x, y, z]`, `angle <deg>`, `power <W/m²>`.
- `point`: `pos`, `radius`, `color`, `power`.
- `environment` block sets constant world radiance (`color`, `strength`) or an HDRI path (Phase 1).
- Phase 2 modeling & CSG inside `part`:
  - `mesh extrude <depth> [x0, y0, ...];` and `mesh lathe <segments> [r0, y0, ...];`
  - `bevel <amount>;`, `array <count> [dx, dy, dz];`, `radial_array <count> <angle> [ax, ay, az];`, `mirror [nx, ny, nz];`
  - `union <part>;`, `subtract <part>;`, `intersect <part>;`, `visible false;` (cutter geometry)
  - `weld <tol>;`, `repair true;`, `manifold true|false;`, `check_self_intersection true;`, `min_wall_thickness <val>;`
- Phase 2 material node graph inside `material`:
  - `node <base|roughness|metallic|emission|bump> <checker|noise|marble|voronoi|fresnel|ramp> ...;`
- Phase 3 skeletal rigging & morph targets:
  - `skeleton <name> { bone <bname> <parent|none> [px, py, pz] [rx, ry, rz]; ... }`
  - `part` keys: `skeleton <name>;`, `skin auto;`, `morph <mname> [dx, dy, dz];`
  - `animate "<skel>.<bone>" { rot <f> [rx, ry, rz]; }` and `animate "<part>" { morph <mname> <f> <weight>; }`
- Phase 4 stylised analytic sky (Rayleigh/Mie-inspired, not a physical atmosphere), participating media, dispersion & RIS:
  - `environment`: `sky true;`, `sun_direction [x, y, z];`, `turbidity 2.5;`, `fog_density 0.02;`
  - `material`: `dispersion 0.6;` (chromatic refractive dispersion on `transmission > 0`)
  - `render`: `restir true;`
- Step 4 neural rendering (experimental): `render { neural true; upscale 1|2; }` — embedded neural denoiser / 2x super-resolution (GPU WGSL, or CPU inference with the same weights; `--upscale 2` implies neural). See docs/CLI.md.

## Complete Phase 0 example

```
scene "Cornell Box" {
    render { width 640; height 480; samples 64; seed 42; tonemap "agx"; }

    camera main { pos [0, 1.0, 3.6]; target [0, 1.0, 0]; fov 42; }

    material white  { base [0.80, 0.80, 0.80]; roughness 0.9; }
    material red    { base [0.75, 0.12, 0.10]; roughness 0.8; }
    material green  { base [0.12, 0.65, 0.18]; roughness 0.8; }
    material gold   { base [1.00, 0.77, 0.34]; metallic 1.0; roughness 0.15; }
    material lamp   { emission [14.0, 12.5, 10.0]; }

    part "floor"   { mesh plane 8; material white; }
    part "wall_l"  { mesh box 0.1 3.0 3.0; material red;  pos [-1.2, 1.5, 0]; }
    part "wall_r"  { mesh box 0.1 3.0 3.0; material green; pos [ 1.2, 1.5, 0]; }
    part "back"    { mesh box 2.5 3.0 0.1; material white; pos [0, 1.5, -1.5]; }
    part "tallbox" { mesh box 0.6 1.2 0.6; material white; pos [-0.5, 0.6, -0.6]; rot [0, 18, 0]; }
    part "sphere"  { mesh sphere 0.45; material gold; pos [0.45, 0.45, -0.3]; }
    part "bulb"    { mesh box 1.0 0.05 1.0; material lamp; pos [0, 2.9, 0]; }

    light ceiling {
        type area; shape rect [1.0, 1.0]; pos [0, 2.87, 0];
        rot [90, 0, 0]; color [1.0, 0.95, 0.9]; power 60;
    }
    environment { color [0.02, 0.02, 0.025]; strength 1.0; }
}
```

## Error semantics
- Unknown statement, field, or primitive → `DSL002` with line/column, the bad token, and a list of valid options (fuzzy suggestion by edit distance).
- Missing required field (e.g. camera without `pos`/`target`) → `DSL003` with the statement span.
- Invalid literal (negative radius, out-of-range roughness) → `DSL004`.
- Duplicate names in the same scope → `DSL005`.
- Undefined material/light/camera reference → `SCN001` during scene evaluation.
- Every diagnostic is emitted in both human and `--json` form with a stable code.
