struct DenoiseParams {
    prev_cam_pos: vec3<f32>,
    prev_fov_tan: f32,
    prev_cam_forward: vec3<f32>,
    prev_ortho_size: f32,
    prev_cam_right: vec3<f32>,
    inv_samples: f32,
    prev_cam_up: vec3<f32>,
    has_prev: u32,
    width: u32,
    height: u32,
    step_size: i32,
    c_phi: f32,
    prev_has_ortho: u32,
    write_history: u32,
    ping_to_pong: u32,
    temporal_alpha: f32,
};

@group(0) @binding(0) var<uniform> dp: DenoiseParams;
@group(0) @binding(1) var<storage, read> raw_accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ping_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> pong_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> history_buf: array<vec4<f32>>;

fn clamp_px(x: i32, y: i32) -> u32 {
    let cx = clamp(x, 0i, i32(dp.width) - 1i);
    let cy = clamp(y, 0i, i32(dp.height) - 1i);
    return u32(cy) * dp.width + u32(cx);
}

fn safe_norm(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if l2 > 1e-12 {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn raw_color(idx: u32) -> vec3<f32> {
    let c = raw_accum[idx * 4u].xyz * dp.inv_samples;
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    if lum >= 0.0 && lum < 1e6 {
        return max(c, vec3<f32>(0.0));
    }
    return vec3<f32>(0.0);
}

fn raw_albedo(idx: u32) -> vec3<f32> {
    return raw_accum[idx * 4u + 1u].xyz * dp.inv_samples;
}

fn raw_normal(idx: u32) -> vec3<f32> {
    return safe_norm(raw_accum[idx * 4u + 2u].xyz, vec3<f32>(0.0, 1.0, 0.0));
}

fn raw_world(idx: u32) -> vec4<f32> {
    return raw_accum[idx * 4u + 3u] * dp.inv_samples;
}

@compute @workgroup_size(8, 8, 1)
fn prefilter_and_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= dp.width || gid.y >= dp.height {
        return;
    }
    let idx = gid.y * dp.width + gid.x;
    let ix0 = i32(gid.x);
    let iy0 = i32(gid.y);

    let c0 = raw_color(idx);
    let lum0 = dot(c0, vec3<f32>(0.2126, 0.7152, 0.0722));

    var lums = array<f32, 9>();
    var nb_cols = array<vec3<f32>, 9>();
    var sum_nb = vec3<f32>(0.0);
    var n = 0u;
    for (var dy = -1i; dy <= 1i; dy += 1i) {
        for (var dx = -1i; dx <= 1i; dx += 1i) {
            let q = clamp_px(ix0 + dx, iy0 + dy);
            let c = raw_color(q);
            nb_cols[n] = c;
            lums[n] = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
            if dx != 0i || dy != 0i {
                sum_nb += c;
            }
            n += 1u;
        }
    }

    var sorted_lums = lums;
    for (var i = 0u; i < 8u; i += 1u) {
        for (var j = i + 1u; j < 9u; j += 1u) {
            if sorted_lums[j] < sorted_lums[i] {
                let tmp = sorted_lums[i];
                sorted_lums[i] = sorted_lums[j];
                sorted_lums[j] = tmp;
            }
        }
    }
    let med = sorted_lums[4];
    let firefly_thresh = med * 2.5 + 0.2;
    var filtered = select(c0, sum_nb * (1.0 / 8.0), lum0 > firefly_thresh);

    if dp.has_prev != 0u {
        let wpos = raw_world(idx);
        if wpos.w > 0.5 {
            var m1 = vec3<f32>(0.0);
            var m2 = vec3<f32>(0.0);
            var valid_nb = 0.0;
            for (var k = 0u; k < 9u; k += 1u) {
                if lums[k] <= firefly_thresh {
                    let c = nb_cols[k];
                    m1 += c;
                    m2 += c * c;
                    valid_nb += 1.0;
                }
            }
            var clip_min = filtered;
            var clip_max = filtered;
            if valid_nb > 0.0 {
                let mu = m1 / valid_nb;
                let var_c = max(m2 / valid_nb - mu * mu, vec3<f32>(0.0));
                let sigma = sqrt(var_c);
                clip_min = max(mu - sigma * 1.25, vec3<f32>(0.0));
                clip_max = mu + sigma * 1.25;
            }

            let cur_a = raw_albedo(idx);
            let cur_n = raw_normal(idx);
            let aspect = f32(dp.width) / f32(dp.height);
            let d = wpos.xyz - dp.prev_cam_pos;
            var ndc_ok = false;
            var ndc_x = 0.0;
            var ndc_y = 0.0;

            if dp.prev_has_ortho != 0u {
                let hh = max(dp.prev_ortho_size * 0.5, 1e-5);
                let hw = hh * aspect;
                ndc_x = dot(d, dp.prev_cam_right) / hw;
                ndc_y = dot(d, dp.prev_cam_up) / hh;
                ndc_ok = true;
            } else {
                let z_v = dot(d, dp.prev_cam_forward);
                if z_v > 1e-4 {
                    ndc_x = (dot(d, dp.prev_cam_right) / z_v) / max(dp.prev_fov_tan * aspect, 1e-5);
                    ndc_y = (dot(d, dp.prev_cam_up) / z_v) / max(dp.prev_fov_tan, 1e-5);
                    ndc_ok = true;
                }
            }

            if ndc_ok {
                let px = (ndc_x * 0.5 + 0.5) * f32(dp.width);
                let py = (0.5 - ndc_y * 0.5) * f32(dp.height);
                if px >= 0.0 && px < f32(dp.width) && py >= 0.0 && py < f32(dp.height) {
                    let fx = px - 0.5;
                    let fy = py - 0.5;
                    let ix = i32(floor(fx));
                    let iy = i32(floor(fy));
                    let tx = fx - f32(ix);
                    let ty = fy - f32(iy);
                    let cam_dist = length(d);
                    let pos_tol = max(0.06, 0.025 * cam_dist);

                    var h_acc = vec3<f32>(0.0);
                    var w_tot = 0.0;
                    for (var oy = 0i; oy <= 1i; oy += 1i) {
                        let wy = select(ty, 1.0 - ty, oy == 0i);
                        let hy = iy + oy;
                        if hy < 0i || hy >= i32(dp.height) {
                            continue;
                        }
                        for (var ox = 0i; ox <= 1i; ox += 1i) {
                            let wx = select(tx, 1.0 - tx, ox == 0i);
                            let hx = ix + ox;
                            if hx < 0i || hx >= i32(dp.width) {
                                continue;
                            }
                            let bw = wx * wy;
                            if bw <= 1e-5 {
                                continue;
                            }
                            let hbase = (u32(hy) * dp.width + u32(hx)) * 4u;
                            let h0 = history_buf[hbase];
                            let h1 = history_buf[hbase + 1u];
                            let h2 = history_buf[hbase + 2u];
                            let h3 = history_buf[hbase + 3u];
                            if h0.w > 0.5
                                && h3.w > 0.5
                                && dot(cur_n, h2.xyz) > 0.85
                                && length(cur_a - h1.xyz) < 0.18
                                && length(wpos.xyz - h3.xyz) < pos_tol
                            {
                                h_acc += h0.xyz * bw;
                                w_tot += bw;
                            }
                        }
                    }
                    if w_tot > 1e-4 {
                        let hist_c = h_acc / w_tot;
                        let clamped_h = clamp(hist_c, clip_min, clip_max);
                        let dist_lum = abs(dot(clamped_h - filtered, vec3<f32>(0.2126, 0.7152, 0.0722)));
                        let span_lum = max(dot(clip_max - clip_min, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
                        // Increase reactivity if history diverged (e.g. moving shadow across static floor).
                        let react = clamp(dist_lum / (span_lum * 0.75 + 0.05), 0.0, 0.65);
                        let alpha = clamp(dp.temporal_alpha + react, dp.temporal_alpha, 0.95);
                        filtered = mix(clamped_h, filtered, alpha);
                    }
                }
            }
        }
    }

    ping_buf[idx] = vec4<f32>(filtered, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn update_history(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= dp.width || gid.y >= dp.height || dp.write_history == 0u {
        return;
    }
    let idx = gid.y * dp.width + gid.x;
    let hbase = idx * 4u;
    let col = ping_buf[idx].xyz;
    let a = raw_albedo(idx);
    let n = raw_normal(idx);
    let wpos = raw_world(idx);
    history_buf[hbase] = vec4<f32>(col, 1.0);
    history_buf[hbase + 1u] = vec4<f32>(a, 0.0);
    history_buf[hbase + 2u] = vec4<f32>(n, 0.0);
    history_buf[hbase + 3u] = wpos;
}

fn bspline_weight(k: i32) -> f32 {
    let a = abs(k);
    if a == 0i {
        return 0.375;
    }
    if a == 1i {
        return 0.25;
    }
    return 0.0625;
}

@compute @workgroup_size(8, 8, 1)
fn atrous_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= dp.width || gid.y >= dp.height {
        return;
    }
    let center_idx = gid.y * dp.width + gid.x;
    let ix0 = i32(gid.x);
    let iy0 = i32(gid.y);
    let forward = dp.ping_to_pong != 0u;

    let c0 = select(pong_buf[center_idx].xyz, ping_buf[center_idx].xyz, forward);
    let a0 = raw_albedo(center_idx);
    let n0 = raw_normal(center_idx);

    var sum = vec3<f32>(0.0);
    var w_sum = 0.0;
    for (var ky = -2i; ky <= 2i; ky += 1i) {
        let wy = bspline_weight(ky);
        for (var kx = -2i; kx <= 2i; kx += 1i) {
            let wx = bspline_weight(kx);
            let q_idx = clamp_px(ix0 + kx * dp.step_size, iy0 + ky * dp.step_size);
            let c1 = select(pong_buf[q_idx].xyz, ping_buf[q_idx].xyz, forward);
            let a1 = raw_albedo(q_idx);
            let n1 = raw_normal(q_idx);

            let dc_v = c0 - c1;
            let dc = dot(dc_v, dc_v);
            let da_v = a0 - a1;
            let da = dot(da_v, da_v);
            let dn = pow(max(dot(n0, n1), 0.0), 16.0);
            let wc = exp(-dc / (dp.c_phi + 1e-4));
            let wa = exp(-da / 0.08);
            let w = wx * wy * wc * wa * dn;
            sum += c1 * w;
            w_sum += w;
        }
    }

    let res = select(c0, sum / w_sum, w_sum > 1e-6);
    let out_vec = vec4<f32>(res, 1.0);
    if forward {
        pong_buf[center_idx] = out_vec;
    } else {
        ping_buf[center_idx] = out_vec;
    }
}
