struct NeuralParams {
    prev_cam_pos: vec3<f32>,
    prev_fov_tan: f32,
    prev_cam_forward: vec3<f32>,
    prev_ortho_size: f32,
    prev_cam_right: vec3<f32>,
    inv_samples: f32,
    prev_cam_up: vec3<f32>,
    has_prev: u32,

    cur_cam_pos: vec3<f32>,
    prev_has_ortho: u32,
    cur_cam_forward: vec3<f32>,
    full_w: u32,

    full_h: u32,
    in_w: u32,
    in_h: u32,
    out_w: u32,

    out_h: u32,
    in_v4: u32,
    out_v4: u32,
    up_v4: u32,

    skip_v4: u32,
    kh: u32,
    kw: u32,
    src_off: u32,

    skip_off: u32,
    dst_off: u32,
    w_off: u32,
    b_off: u32,

    src_buf_flag: u32,   // 0 = arena_a, 1 = arena_b
    dst_buf_flag: u32,   // 0 = arena_a, 1 = arena_b
    skip_buf_flag: u32,  // 0 = arena_a, 1 = arena_b
    act_silu: u32,       // 0 = none, 1 = silu

    extra_off: u32,      // e.g. A_OUT_LOG or A_XIN
    hist_valid_span: u32,
    tile_y0: u32,
    tile_full_in_h: u32,
};

@group(0) @binding(0) var<uniform> np: NeuralParams;
@group(0) @binding(1) var<storage, read> raw_accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> arena_a: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> arena_b: array<vec4<f32>>;

fn safe_norm(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if l2 > 1e-12 {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn load_arena(flag: u32, idx: u32) -> vec4<f32> {
    if flag == 0u {
        return arena_a[idx];
    }
    return arena_b[idx];
}

fn store_arena(flag: u32, idx: u32, val: vec4<f32>) {
    if flag == 0u {
        arena_a[idx] = val;
    } else {
        arena_b[idx] = val;
    }
}

fn raw_hdr(idx: u32) -> vec3<f32> {
    let c = raw_accum[idx * 4u].xyz * np.inv_samples;
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    if lum >= 0.0 && lum < 1e6 {
        return clamp(c, vec3<f32>(0.0), vec3<f32>(64.0));
    }
    return vec3<f32>(0.0);
}

fn raw_alb_rough(idx: u32) -> vec4<f32> {
    let v = raw_accum[idx * 4u + 1u] * np.inv_samples;
    return vec4<f32>(clamp(v.xyz, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(v.w, 0.04, 1.0));
}

fn raw_nrm_metal(idx: u32) -> vec4<f32> {
    let v = raw_accum[idx * 4u + 2u];
    let n = safe_norm(v.xyz, vec3<f32>(0.0, 1.0, 0.0));
    return vec4<f32>(n, clamp(v.w * np.inv_samples, 0.0, 1.0));
}

fn raw_wpos_hit(idx: u32) -> vec4<f32> {
    let v = raw_accum[idx * 4u + 3u] * np.inv_samples;
    return vec4<f32>(v.xyz, clamp(v.w, 0.0, 1.0));
}

fn demod_denom(alb: vec3<f32>, hit: f32) -> vec3<f32> {
    let safe_alb = clamp(alb, vec3<f32>(0.05), vec3<f32>(1.0));
    return vec3<f32>(1.0) + (safe_alb - vec3<f32>(1.0)) * hit;
}

fn irrad_at(x: i32, y: i32, w: u32, h: u32) -> vec3<f32> {
    let cx = clamp(x, 0i, i32(w) - 1i);
    let cy = clamp(y, 0i, i32(h) - 1i);
    let idx = u32(cy) * w + u32(cx);
    let hdr = raw_hdr(idx);
    let alb = raw_alb_rough(idx).xyz;
    let hit = raw_wpos_hit(idx).w;
    let den = demod_denom(alb, hit);
    return clamp(hdr / den, vec3<f32>(0.0), vec3<f32>(64.0));
}

fn prefilter_irrad_px(gx: u32, gy: u32, w: u32, h: u32) -> vec3<f32> {
    let ix0 = i32(gx);
    let iy0 = i32(gy);
    let c0 = irrad_at(ix0, iy0, w, h);
    let lum0 = dot(c0, vec3<f32>(0.2126, 0.7152, 0.0722));
    var lums = array<f32, 9>();
    var sum_nb = vec3<f32>(0.0);
    var max_nb = 0.0;
    var n = 0u;
    for (var dy = -1i; dy <= 1i; dy += 1i) {
        for (var dx = -1i; dx <= 1i; dx += 1i) {
            let c = irrad_at(ix0 + dx, iy0 + dy, w, h);
            let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
            lums[n] = l;
            if dx != 0i || dy != 0i {
                sum_nb += c;
                max_nb = max(max_nb, l);
            }
            n += 1u;
        }
    }
    for (var i = 0u; i < 8u; i += 1u) {
        for (var j = i + 1u; j < 9u; j += 1u) {
            if lums[j] < lums[i] {
                let tmp = lums[i];
                lums[i] = lums[j];
                lums[j] = tmp;
            }
        }
    }
    let med = lums[4];
    if lum0 > med * 12.0 + 8.0 || lum0 > max_nb * 5.0 + 1.2 {
        return sum_nb * (1.0 / 8.0);
    }
    return c0;
}

// Note: during preprocess pass, @binding(4) (`arena_b`) is bound to `history_buf` (or dummy) when `has_prev != 0u`.
@compute @workgroup_size(8, 8, 1)
fn preprocess_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= np.in_w || gid.y >= np.in_h {
        return;
    }
    let gy_full = gid.y + np.tile_y0;
    let full_in_h = np.tile_full_in_h;
    let idx = gid.y * np.in_w + gid.x;
    let full_idx = gy_full * np.in_w + gid.x;
    let ar = raw_alb_rough(full_idx);
    let nm = raw_nrm_metal(full_idx);
    let wh = raw_wpos_hit(full_idx);

    let irrad = prefilter_irrad_px(gid.x, gy_full, np.in_w, full_in_h);
    let log_irrad = log(vec3<f32>(1.0) + irrad);
    let z = clamp(dot(wh.xyz - np.cur_cam_pos, np.cur_cam_forward), 0.0, 200.0) * wh.w;
    let log_depth = log(1.0 + z) * (1.0 / 5.3);

    var w_hist = vec3<f32>(0.0);
    var h_valid = 0.0;
    if np.has_prev != 0u && wh.w > 0.5 {
        let aspect = f32(np.in_w) / f32(full_in_h);
        let d = wh.xyz - np.prev_cam_pos;
        var ndc_ok = false;
        var ndc_x = 0.0;
        var ndc_y = 0.0;
        if np.prev_has_ortho != 0u {
            let hh = max(np.prev_ortho_size * 0.5, 1e-5);
            let hw = hh * aspect;
            ndc_x = dot(d, np.prev_cam_right) / hw;
            ndc_y = dot(d, np.prev_cam_up) / hh;
            ndc_ok = true;
        } else {
            let z_v = dot(d, np.prev_cam_forward);
            if z_v > 1e-4 {
                ndc_x = (dot(d, np.prev_cam_right) / z_v) / max(np.prev_fov_tan * aspect, 1e-5);
                ndc_y = (dot(d, np.prev_cam_up) / z_v) / max(np.prev_fov_tan, 1e-5);
                ndc_ok = true;
            }
        }
        if ndc_ok {
            let px = (ndc_x * 0.5 + 0.5) * f32(np.in_w);
            let py = (0.5 - ndc_y * 0.5) * f32(full_in_h);
            if px >= 0.0 && px < f32(np.in_w) && py >= 0.0 && py < f32(full_in_h) {
                let fx = px - 0.5;
                let fy = py - 0.5;
                let ix = i32(floor(fx));
                let iy = i32(floor(fy));
                let tx = fx - f32(ix);
                let ty = fy - f32(iy);
                let pos_tol = max(0.06, 0.025 * length(d));

                var h_log_acc = vec3<f32>(0.0);
                var w_tot = 0.0;
                for (var oy = 0i; oy <= 1i; oy += 1i) {
                    let wy = select(ty, 1.0 - ty, oy == 0i);
                    let hy = iy + oy;
                    if hy < 0i || hy >= i32(full_in_h) {
                        continue;
                    }
                    for (var ox = 0i; ox <= 1i; ox += 1i) {
                        let wx = select(tx, 1.0 - tx, ox == 0i);
                        let hx = ix + ox;
                        if hx < 0i || hx >= i32(np.in_w) {
                            continue;
                        }
                        let bw = wx * wy;
                        if bw <= 1e-5 {
                            continue;
                        }
                        // history_buf is bound at @binding(4) (`arena_b`) with stride 4 vec4s/px.
                        let hbase = (u32(hy) * np.in_w + u32(hx)) * 4u;
                        let h0 = arena_b[hbase];
                        let h1 = arena_b[hbase + 1u];
                        let h2 = arena_b[hbase + 2u];
                        let h3 = arena_b[hbase + 3u];
                        if h0.w > 0.5
                            && h3.w > 0.5
                            && dot(nm.xyz, h2.xyz) > 0.85
                            && length(ar.xyz - h1.xyz) < 0.18
                            && length(wh.xyz - h3.xyz) < pos_tol
                        {
                            h_log_acc += h0.xyz * bw;
                            w_tot += bw;
                        }
                    }
                }
                if w_tot > 1e-4 {
                    w_hist = h_log_acc / w_tot;
                    h_valid = 1.0;
                }
            }
        }
    }

    let base_out = np.dst_off + idx * 4u;
    arena_a[base_out] = vec4<f32>(log_irrad, ar.w);
    arena_a[base_out + 1u] = vec4<f32>(ar.xyz, nm.w);
    arena_a[base_out + 2u] = vec4<f32>(nm.xyz, log_depth);
    arena_a[base_out + 3u] = vec4<f32>(w_hist, h_valid);
}

@compute @workgroup_size(8, 8, 1)
fn avg_pool_2x2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= np.out_w || gid.y >= np.out_h || gid.z >= np.out_v4 {
        return;
    }
    let sx0 = gid.x * 2u;
    let sy0 = gid.y * 2u;
    let sx1 = min(sx0 + 1u, np.in_w - 1u);
    let sy1 = min(sy0 + 1u, np.in_h - 1u);
    let c = np.in_v4;
    let v00 = load_arena(np.src_buf_flag, np.src_off + (sy0 * np.in_w + sx0) * c + gid.z);
    let v01 = load_arena(np.src_buf_flag, np.src_off + (sy0 * np.in_w + sx1) * c + gid.z);
    let v10 = load_arena(np.src_buf_flag, np.src_off + (sy1 * np.in_w + sx0) * c + gid.z);
    let v11 = load_arena(np.src_buf_flag, np.src_off + (sy1 * np.in_w + sx1) * c + gid.z);
    let out_idx = np.dst_off + (gid.y * np.out_w + gid.x) * c + gid.z;
    store_arena(np.dst_buf_flag, out_idx, (v00 + v01 + v10 + v11) * 0.25);
}

// 10x10 spatial halo tile x 4 vec4 input chunks = 400 vec4s = 6,400 bytes (< 16 KiB WebGPU limit).
var<workgroup> smem_tile: array<vec4<f32>, 400>;

fn eval_conv_4out(ov_base: u32, stride_w: u32, x4: vec4<f32>, w_off_elem: u32, acc: ptr<function, array<vec4<f32>, 4>>) {
    for (var oi = 0u; oi < 4u; oi += 1u) {
        if ov_base + oi < np.out_v4 {
            let wi = np.w_off + (ov_base + oi) * stride_w + w_off_elem;
            let r0 = vec4<f32>(unpack2x16float(weights_u32[wi]), unpack2x16float(weights_u32[wi + 1u]));
            let r1 = vec4<f32>(unpack2x16float(weights_u32[wi + 2u]), unpack2x16float(weights_u32[wi + 3u]));
            let r2 = vec4<f32>(unpack2x16float(weights_u32[wi + 4u]), unpack2x16float(weights_u32[wi + 5u]));
            let r3 = vec4<f32>(unpack2x16float(weights_u32[wi + 6u]), unpack2x16float(weights_u32[wi + 7u]));
            (*acc)[oi] += vec4<f32>(dot(r0, x4), dot(r1, x4), dot(r2, x4), dot(r3, x4));
        }
    }
}

@compute @workgroup_size(8, 8, 1)
fn conv_layer(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let ov_base = gid.z * 4u;
    let out_v4 = np.out_v4;
    if ov_base >= out_v4 {
        return;
    }
    let kh = np.kh;
    let kw = np.kw;
    let pad = i32(kh / 2u);
    let in_v4 = np.in_v4;
    let stride_w = kh * kw * in_v4 * 8u;

    var acc = array<vec4<f32>, 4>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    for (var oi = 0u; oi < 4u; oi += 1u) {
        if ov_base + oi < out_v4 {
            let bbase = np.b_off + (ov_base + oi) * 4u;
            acc[oi] = vec4<f32>(
                bitcast<f32>(weights_u32[bbase]),
                bitcast<f32>(weights_u32[bbase + 1u]),
                bitcast<f32>(weights_u32[bbase + 2u]),
                bitcast<f32>(weights_u32[bbase + 3u]),
            );
        }
    }

    if np.skip_v4 == 0u {
        let tid = lid.y * 8u + lid.x;
        let bx0 = i32(wgid.x * 8u) - pad;
        let by0 = i32(wgid.y * 8u) - pad;
        for (var iv_chunk = 0u; iv_chunk < in_v4; iv_chunk += 4u) {
            let chunk_n = min(4u, in_v4 - iv_chunk);
            let total_loads = 100u * chunk_n;
            for (var li = tid; li < total_loads; li += 64u) {
                let k = li / 100u;
                let p_idx = li - k * 100u;
                let ty_s = i32(p_idx / 10u);
                let tx_s = i32(p_idx - u32(ty_s) * 10u);
                let sx = u32(clamp(bx0 + tx_s, 0i, i32(np.in_w) - 1i));
                let sy = u32(clamp(by0 + ty_s, 0i, i32(np.in_h) - 1i));
                smem_tile[li] = load_arena(np.src_buf_flag, np.src_off + (sy * np.in_w + sx) * in_v4 + iv_chunk + k);
            }
            workgroupBarrier();

            if gid.x < np.out_w && gid.y < np.out_h {
                for (var ky = 0u; ky < kh; ky += 1u) {
                    let sy_smem = lid.y + ky;
                    for (var kx = 0u; kx < kw; kx += 1u) {
                        let s_px = sy_smem * 10u + lid.x + kx;
                        let tap_base = (ky * kw + kx) * in_v4;
                        for (var k = 0u; k < chunk_n; k += 1u) {
                            let x4 = smem_tile[k * 100u + s_px];
                            let w_off_elem = (tap_base + iv_chunk + k) * 8u;
                            eval_conv_4out(ov_base, stride_w, x4, w_off_elem, &acc);
                        }
                    }
                }
            }
            workgroupBarrier();
        }
    } else if gid.x < np.out_w && gid.y < np.out_h {
        // 1x1 Upsample Nearest2x + Skip Concatenation projection (`up_v4` from `src`, `skip_v4` from `skip`).
        let ux = min((gid.x * np.in_w) / np.out_w, np.in_w - 1u);
        let uy = min((gid.y * np.in_h) / np.out_h, np.in_h - 1u);
        let up_px = np.src_off + (uy * np.in_w + ux) * np.up_v4;
        let sk_px = np.skip_off + (gid.y * np.out_w + gid.x) * np.skip_v4;
        for (var iv = 0u; iv < np.up_v4; iv += 1u) {
            let x4 = load_arena(np.src_buf_flag, up_px + iv);
            eval_conv_4out(ov_base, stride_w, x4, iv * 8u, &acc);
        }
        for (var iv = 0u; iv < np.skip_v4; iv += 1u) {
            let x4 = load_arena(np.skip_buf_flag, sk_px + iv);
            eval_conv_4out(ov_base, stride_w, x4, (np.up_v4 + iv) * 8u, &acc);
        }
    }

    if gid.x >= np.out_w || gid.y >= np.out_h {
        return;
    }

    let px_out_base = np.dst_off + (gid.y * np.out_w + gid.x) * out_v4;
    for (var oi = 0u; oi < 4u; oi += 1u) {
        if ov_base + oi < out_v4 {
            var v = acc[oi];
            if np.act_silu != 0u {
                v = v / (vec4<f32>(1.0) + exp(-clamp(v, vec4<f32>(-24.0), vec4<f32>(24.0))));
            }
            store_arena(np.dst_buf_flag, px_out_base + ov_base + oi, v);
        }
    }
}

fn load_xin_log_irrad(x: i32, y: i32, w: u32, h: u32) -> vec3<f32> {
    let cx = u32(clamp(x, 0i, i32(w) - 1i));
    let cy = u32(clamp(y, 0i, i32(h) - 1i));
    return arena_a[np.extra_off + (cy * w + cx) * 4u].xyz;
}

@compute @workgroup_size(8, 8, 1)
fn kpn_remod_1x(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= np.out_w || gid.y >= np.out_h {
        return;
    }
    let idx = gid.y * np.out_w + gid.x;
    let hbase = np.src_off + idx * 4u;
    let h0 = arena_a[hbase];
    let h1 = arena_a[hbase + 1u];
    let h2 = arena_a[hbase + 2u];
    let h3 = arena_a[hbase + 3u];

    var l = array<f32, 9>();
    l[0] = h0.x; l[1] = h0.y; l[2] = h0.z; l[3] = h0.w;
    l[4] = h1.x; l[5] = h1.y; l[6] = h1.z; l[7] = h1.w;
    l[8] = h2.x;

    var max_l = l[0];
    for (var i = 1u; i < 9u; i += 1u) {
        max_l = max(max_l, l[i]);
    }
    var sum_w = 0.0;
    for (var i = 0u; i < 9u; i += 1u) {
        l[i] = exp(clamp(l[i] - max_l, -30.0, 0.0));
        sum_w += l[i];
    }
    let inv_w = 1.0 / max(sum_w, 1e-8);

    let ix = i32(gid.x);
    let iy = i32(gid.y);
    var kpn_cur = vec3<f32>(0.0);
    var k = 0u;
    for (var dy = -1i; dy <= 1i; dy += 1i) {
        for (var dx = -1i; dx <= 1i; dx += 1i) {
            kpn_cur += load_xin_log_irrad(ix + dx, iy + dy, np.out_w, np.out_h) * (l[k] * inv_w);
            k += 1u;
        }
    }

    let x_temporal = arena_a[np.extra_off + idx * 4u + 3u];
    let w_t = (1.0 / (1.0 + exp(-clamp(h2.y, -24.0, 24.0)))) * x_temporal.w;
    let blended = kpn_cur * (1.0 - w_t) + x_temporal.xyz * w_t;
    let res = 2.0 * tanh(clamp(vec3<f32>(h2.z, h2.w, h3.x), vec3<f32>(-12.0), vec3<f32>(12.0)));
    let pred_log_irrad = clamp(blended + res, vec3<f32>(0.0), vec3<f32>(4.25));

    let full_idx = (gid.y + np.tile_y0) * np.in_w + gid.x;
    let ar = raw_alb_rough(full_idx);
    let hit = raw_wpos_hit(full_idx).w;
    let den = demod_denom(ar.xyz, hit);
    let pred_hdr = clamp((exp(pred_log_irrad) - vec3<f32>(1.0)) * den, vec3<f32>(0.0), vec3<f32>(64.0));

    arena_b[np.dst_off + idx] = vec4<f32>(pred_hdr, 1.0);
    arena_a[np.skip_off + idx] = vec4<f32>(pred_log_irrad, 1.0);
}

fn ps_val(px_base: u32, ch: u32) -> f32 {
    let v = arena_a[px_base + (ch >> 2u)];
    let lane = ch & 3u;
    if lane == 0u { return v.x; }
    if lane == 1u { return v.y; }
    if lane == 2u { return v.z; }
    return v.w;
}

struct Bilat2xOut {
    denom: vec3<f32>,
    w_hist: vec3<f32>,
    h_valid: f32,
};

fn bilateral_half_2x(gx: u32, gy: u32, hx: u32, hy: u32) -> Bilat2xOut {
    let q0 = hy * np.in_w + hx;
    let full_q0 = (hy + np.tile_y0) * np.in_w + hx;
    let x2_0 = arena_a[np.extra_off + q0 * 4u + 2u];
    let n0 = x2_0.xyz;
    let d0 = x2_0.w;
    let h0 = raw_wpos_hit(full_q0).w;

    let fx = (f32(gx) + 0.5) * (f32(np.in_w) / f32(np.out_w)) - 0.5;
    let fy = (f32(gy) + 0.5) * (f32(np.in_h) / f32(np.out_h)) - 0.5;
    let ix = i32(floor(fx));
    let iy = i32(floor(fy));
    let tx = fx - f32(ix);
    let ty = fy - f32(iy);

    var acc_d = vec3<f32>(0.0);
    var acc_wh = vec3<f32>(0.0);
    var acc_hv = 0.0;
    var w_sum = 0.0;
    for (var oy = 0i; oy <= 1i; oy += 1i) {
        let wy = select(ty, 1.0 - ty, oy == 0i);
        let sy = u32(clamp(iy + oy, 0i, i32(np.in_h) - 1i));
        let full_sy = sy + np.tile_y0;
        for (var ox = 0i; ox <= 1i; ox += 1i) {
            let wx = select(tx, 1.0 - tx, ox == 0i);
            let sx = u32(clamp(ix + ox, 0i, i32(np.in_w) - 1i));
            let q = sy * np.in_w + sx;
            let full_idx = full_sy * np.in_w + sx;
            let x2 = arena_a[np.extra_off + q * 4u + 2u];
            let x3 = arena_a[np.extra_off + q * 4u + 3u];
            let ar = raw_alb_rough(full_idx);
            let hit = raw_wpos_hit(full_idx).w;

            let same_hit = abs(hit - h0) < 0.25;
            let same_nrm = dot(x2.xyz, n0) > 0.75;
            let same_dep = abs(x2.w - d0) < 0.06;
            let gate = select(0.02, 1.0, same_hit && same_nrm && same_dep);
            let w = wx * wy * gate;
            acc_d += demod_denom(ar.xyz, hit) * w;
            acc_wh += x3.xyz * w;
            acc_hv += x3.w * w;
            w_sum += w;
        }
    }
    let inv_w = 1.0 / max(w_sum, 1e-6);
    return Bilat2xOut(acc_d * inv_w, acc_wh * inv_w, acc_hv * inv_w);
}

fn load_half_log_irrad(x: i32, y: i32) -> vec3<f32> {
    let cx = u32(clamp(x, 0i, i32(np.in_w) - 1i));
    let cy = u32(clamp(y, 0i, i32(np.in_h) - 1i));
    return arena_a[np.extra_off + (cy * np.in_w + cx) * 4u].xyz;
}

@compute @workgroup_size(8, 8, 1)
fn kpn_remod_2x(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= np.out_w || gid.y >= np.out_h {
        return;
    }
    let hx = min(gid.x >> 1u, np.in_w - 1u);
    let hy = min(gid.y >> 1u, np.in_h - 1u);
    let sub_idx = ((gid.y & 1u) << 1u) | (gid.x & 1u);
    let px_base = np.src_off + (hy * np.in_w + hx) * 16u;

    var l = array<f32, 9>();
    for (var c = 0u; c < 9u; c += 1u) {
        l[c] = ps_val(px_base, c * 4u + sub_idx);
    }
    var max_l = l[0];
    for (var c = 1u; c < 9u; c += 1u) {
        max_l = max(max_l, l[c]);
    }
    var sum_w = 0.0;
    for (var c = 0u; c < 9u; c += 1u) {
        l[c] = exp(clamp(l[c] - max_l, -30.0, 0.0));
        sum_w += l[c];
    }
    let inv_w = 1.0 / max(sum_w, 1e-8);

    // Direct 3x3 half-res KPN over crisp half-res neighbors (zero pre-blur silhouette bleeding).
    let ihx = i32(hx);
    let ihy = i32(hy);
    var kpn_up = vec3<f32>(0.0);
    var k = 0u;
    for (var dy = -1i; dy <= 1i; dy += 1i) {
        for (var dx = -1i; dx <= 1i; dx += 1i) {
            kpn_up += load_half_log_irrad(ihx + dx, ihy + dy) * (l[k] * inv_w);
            k += 1u;
        }
    }

    let bilat = bilateral_half_2x(gid.x, gid.y, hx, hy);
    let w_logit = ps_val(px_base, 12u * 4u + sub_idx);
    let w_t = (1.0 / (1.0 + exp(-clamp(w_logit, -24.0, 24.0)))) * bilat.h_valid;
    let blended = kpn_up * (1.0 - w_t) + bilat.w_hist * w_t;

    let r0 = ps_val(px_base, 9u * 4u + sub_idx);
    let r1 = ps_val(px_base, 10u * 4u + sub_idx);
    let r2 = ps_val(px_base, 11u * 4u + sub_idx);
    let res = 0.35 * tanh(clamp(vec3<f32>(r0, r1, r2), vec3<f32>(-12.0), vec3<f32>(12.0)));
    let pred_log_irrad = clamp(blended + res, vec3<f32>(0.0), vec3<f32>(4.25));

    let pred_hdr = clamp(
        (exp(pred_log_irrad) - vec3<f32>(1.0)) * bilat.denom,
        vec3<f32>(0.0),
        vec3<f32>(64.0),
    );
    let out_idx = gid.y * np.out_w + gid.x;
    arena_b[np.dst_off + out_idx] = vec4<f32>(pred_hdr, 1.0);
    arena_a[np.skip_off + out_idx] = vec4<f32>(pred_log_irrad, 1.0);
}

// Writes temporally saved `pred_log_irrad` + guides into `history_buf` (@binding(4) `arena_b`).
@compute @workgroup_size(8, 8, 1)
fn write_neural_history(@builtin(global_invocation_id) gid: vec3<u32>) {
    let valid_y0 = np.hist_valid_span & 0xffffu;
    let valid_y1 = np.hist_valid_span >> 16u;
    if gid.x >= np.in_w || gid.y >= np.in_h || gid.y < valid_y0 || gid.y >= valid_y1 {
        return;
    }
    let idx = gid.y * np.in_w + gid.x;
    let full_idx = (gid.y + np.tile_y0) * np.in_w + gid.x;
    var pred_log: vec3<f32>;
    if np.kh == 2u {
        let ow = np.out_w;
        let x0 = min(gid.x * 2u, ow - 1u);
        let y0 = min(gid.y * 2u, np.out_h - 1u);
        let x1 = min(x0 + 1u, ow - 1u);
        let y1 = min(y0 + 1u, np.out_h - 1u);
        pred_log = 0.25 * (
            arena_a[np.src_off + y0 * ow + x0].xyz
            + arena_a[np.src_off + y0 * ow + x1].xyz
            + arena_a[np.src_off + y1 * ow + x0].xyz
            + arena_a[np.src_off + y1 * ow + x1].xyz
        );
    } else {
        pred_log = arena_a[np.src_off + idx].xyz;
    }
    let ar = raw_alb_rough(full_idx);
    let nm = raw_nrm_metal(full_idx);
    let wh = raw_wpos_hit(full_idx);
    let hbase = full_idx * 4u;
    arena_b[hbase] = vec4<f32>(pred_log, 1.0);
    arena_b[hbase + 1u] = ar;
    arena_b[hbase + 2u] = nm;
    arena_b[hbase + 3u] = wh;
}
