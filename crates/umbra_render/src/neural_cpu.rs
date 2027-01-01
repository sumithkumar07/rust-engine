//! CPU inference for the embedded neural denoiser / 2x super-resolution
//! (Step 4). This is a pure-Rust forward pass mirroring
//! `crates/umbra_gpu/src/neural.wgsl` + the layer schedule in
//! `crates/umbra_gpu/src/neural.rs`, using the same embedded weights
//! (single source of truth in `crates/umbra_gpu/weights/`, included by
//! relative path so the CPU path also works without the `gpu` feature).
//!
//! It exists so `--neural` works and is verifiable on machines with no
//! GPU adapter. Correctness over speed: NHWC f32 tensors, rayon over
//! rows, weights repacked once to `[tap][in_c][out_c]` for SAXPY inner
//! loops. Expect roughly seconds per 480x270 frame on a multicore CPU
//! versus ~100-200 ms on a discrete GPU (author-measured, unverified).
//!
//! Stateless: no temporal history (the WGSL history channels are fed
//! zeros, exactly like a GPU still / first frame). CPU sequences run
//! the net per frame without temporal reprojection for now.

use std::sync::OnceLock;

use rayon::prelude::*;
use umbra_math::Vec3;
use umbra_scene::Camera;

use crate::{PixelAccum, RenderError};

// Weights are stored base64-encoded (`.uwts.b64`, UTF-8 text) so the
// repository contains no binary blobs; decoded bytes are byte-identical
// to the original `.uwts` files (SHA-256 in weights/README.md).
const UWTS_1X_B64: &str = include_str!("../../umbra_gpu/weights/umbra_1x.uwts.b64");
const UWTS_2X_B64: &str = include_str!("../../umbra_gpu/weights/umbra_2x.uwts.b64");

/// Minimal strict base64 decoder (standard alphabet, `=` padding,
/// ASCII whitespace ignored). No external dependency.
fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    fn val(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a' + 26) as u32),
            b'0'..=b'9' => Some((c - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.len() % 4 != 0 {
        return Err("base64 length not a multiple of 4".to_string());
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for (i, quad) in clean.as_chunks::<4>().0.iter().enumerate() {
        let last = (i + 1) * 4 == clean.len();
        let pad = quad.iter().filter(|&&c| c == b'=').count();
        if pad > 0 && (!last || pad > 2 || quad[..4 - pad].contains(&b'=')) {
            return Err("misplaced base64 padding".to_string());
        }
        let mut acc: u32 = 0;
        for &c in quad {
            acc = (acc << 6)
                | if c == b'=' {
                    0
                } else {
                    val(c).ok_or("invalid base64 character")?
                };
        }
        out.push((acc >> 16) as u8);
        if pad < 2 {
            out.push((acc >> 8) as u8);
        }
        if pad < 1 {
            out.push(acc as u8);
        }
    }
    Ok(out)
}

/// Decoded embedded neural weights (single source of truth for both the
/// CPU forward pass here and the GPU loader in `umbra_gpu`).
pub fn embedded_weights(is_2x: bool) -> Result<&'static [u8], RenderError> {
    static W1: OnceLock<Result<Vec<u8>, String>> = OnceLock::new();
    static W2: OnceLock<Result<Vec<u8>, String>> = OnceLock::new();
    let (cell, b64, label) = if is_2x {
        (&W2, UWTS_2X_B64, "umbra_2x.uwts.b64")
    } else {
        (&W1, UWTS_1X_B64, "umbra_1x.uwts.b64")
    };
    match cell.get_or_init(|| decode_base64(b64)) {
        Ok(bytes) => Ok(bytes),
        Err(e) => Err(RenderError(format!(
            "invalid neural weights ({label}): {e}"
        ))),
    }
}

struct Layer {
    out_c: usize,
    in_c: usize,
    kh: usize,
    kw: usize,
    /// Repacked `[tap][in_c][out_c]`, tap = ky*kw+kx.
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Model {
    layers: Vec<Layer>,
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal half -> normalized float.
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Parse a `UMBRWTS2` blob (same layout the GPU loader accepts) and
/// repack f16 weights for CPU SAXPY. The on-disk order is
/// `[out_v4][tap][in_v4][out_lane][in_lane]` f16 (see `eval_conv_4out`
/// in neural.wgsl); biases are f32.
fn parse_uwts(bytes: &[u8], label: &str) -> Result<Model, RenderError> {
    let err = |m: &str| RenderError(format!("invalid neural weights ({label}): {m}"));
    if bytes.len() < 32 || &bytes[0..8] != b"UMBRWTS2" {
        return Err(err("bad magic"));
    }
    let ru32 = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let layer_count = ru32(24) as usize;
    if layer_count == 0 || layer_count > 64 {
        return Err(err("implausible layer count"));
    }
    let mut off = 32usize;
    let mut layers = Vec::with_capacity(layer_count);
    for _ in 0..layer_count {
        if off + 24 > bytes.len() {
            return Err(err("truncated layer header"));
        }
        let out_c = ru32(off) as usize;
        let in_c = ru32(off + 4) as usize;
        let kh = ru32(off + 8) as usize;
        let kw = ru32(off + 12) as usize;
        let w_words = ru32(off + 16) as usize;
        let b_words = ru32(off + 20) as usize;
        off += 24;
        if out_c == 0 || in_c == 0 || out_c % 4 != 0 || in_c % 4 != 0 || kh == 0 || kw == 0 {
            return Err(err("bad layer shape"));
        }
        let expect_w = out_c
            .checked_mul(in_c)
            .and_then(|v| v.checked_mul(kh * kw))
            .map(|v| v / 2)
            .ok_or_else(|| err("layer size overflow"))?;
        if w_words != expect_w || b_words != out_c {
            return Err(err("layer payload size mismatch"));
        }
        let total = (w_words + b_words)
            .checked_mul(4)
            .ok_or_else(|| err("layer size overflow"))?;
        if off + total > bytes.len() {
            return Err(err("truncated layer payload"));
        }
        let payload = &bytes[off..off + total];
        let half = |idx: usize| -> f32 {
            let word = u32::from_le_bytes([
                payload[idx / 2 * 4],
                payload[idx / 2 * 4 + 1],
                payload[idx / 2 * 4 + 2],
                payload[idx / 2 * 4 + 3],
            ]);
            let h = if idx % 2 == 0 {
                (word & 0xffff) as u16
            } else {
                (word >> 16) as u16
            };
            f16_to_f32(h)
        };
        let taps = kh * kw;
        let mut w = vec![0.0f32; taps * in_c * out_c];
        for out_v4 in 0..out_c / 4 {
            for tap in 0..taps {
                for in_v4 in 0..in_c / 4 {
                    for out_lane in 0..4 {
                        for in_lane in 0..4 {
                            let src = ((out_v4 * taps + tap) * (in_c / 4) + in_v4) * 16
                                + out_lane * 4
                                + in_lane;
                            let oc = out_v4 * 4 + out_lane;
                            let ic = in_v4 * 4 + in_lane;
                            w[(tap * in_c + ic) * out_c + oc] = half(src);
                        }
                    }
                }
            }
        }
        let mut b = Vec::with_capacity(out_c);
        for i in 0..out_c {
            let bo = w_words * 4 + i * 4;
            b.push(f32::from_le_bytes([
                payload[bo],
                payload[bo + 1],
                payload[bo + 2],
                payload[bo + 3],
            ]));
        }
        if w.iter().chain(&b).any(|v| !v.is_finite()) {
            return Err(err("non-finite weight"));
        }
        off += total;
        layers.push(Layer {
            out_c,
            in_c,
            kh,
            kw,
            w,
            b,
        });
    }
    Ok(Model { layers })
}

fn model(is_2x: bool) -> Result<&'static Model, RenderError> {
    static M1: OnceLock<Result<Model, String>> = OnceLock::new();
    static M2: OnceLock<Result<Model, String>> = OnceLock::new();
    let cell = if is_2x { &M2 } else { &M1 };
    let res = cell.get_or_init(|| {
        let label = if is_2x {
            "umbra_2x.uwts.b64"
        } else {
            "umbra_1x.uwts.b64"
        };
        let bytes = embedded_weights(is_2x).map_err(|e| e.0)?;
        parse_uwts(bytes, label).map_err(|e| e.0)
    });
    match res {
        Ok(m) => Ok(m),
        Err(e) => Err(RenderError(e.clone())),
    }
}

/// NHWC f32 tensor.
struct Tensor {
    w: usize,
    h: usize,
    c: usize,
    data: Vec<f32>,
}

impl Tensor {
    fn zeros(w: usize, h: usize, c: usize) -> Self {
        Self {
            w,
            h,
            c,
            data: vec![0.0; w * h * c],
        }
    }
    #[inline]
    fn px(&self, x: usize, y: usize) -> &[f32] {
        let i = (y * self.w + x) * self.c;
        &self.data[i..i + self.c]
    }
}

#[inline]
fn silu(v: f32) -> f32 {
    v / (1.0 + (-v.clamp(-24.0, 24.0)).exp())
}

/// Plain conv, same spatial dims, clamp-to-edge borders (WGSL conv_layer
/// with skip_v4 == 0).
fn conv(input: &Tensor, layer: &Layer, apply_silu: bool) -> Result<Tensor, RenderError> {
    if input.c != layer.in_c {
        return Err(RenderError(format!(
            "neural conv channel mismatch: input {} vs layer {}",
            input.c, layer.in_c
        )));
    }
    let (w, h, oc) = (input.w, input.h, layer.out_c);
    let pad_y = (layer.kh / 2) as i32;
    let pad_x = (layer.kw / 2) as i32;
    let mut out = Tensor::zeros(w, h, oc);
    out.data
        .par_chunks_mut(w * oc)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w {
                let acc = &mut row[x * oc..(x + 1) * oc];
                acc.copy_from_slice(&layer.b);
                for ky in 0..layer.kh {
                    let sy = (y as i32 + ky as i32 - pad_y).clamp(0, h as i32 - 1) as usize;
                    for kx in 0..layer.kw {
                        let sx = (x as i32 + kx as i32 - pad_x).clamp(0, w as i32 - 1) as usize;
                        let tap = ky * layer.kw + kx;
                        let src = input.px(sx, sy);
                        for ic in 0..layer.in_c {
                            let a = src[ic];
                            if a == 0.0 {
                                continue;
                            }
                            let wrow = &layer.w[(tap * layer.in_c + ic) * oc..][..oc];
                            for (o, &wv) in acc.iter_mut().zip(wrow) {
                                *o += a * wv;
                            }
                        }
                    }
                }
                if apply_silu {
                    for o in acc.iter_mut() {
                        *o = silu(*o);
                    }
                }
            }
        });
    Ok(out)
}

/// 1x1 upsample-nearest + skip-concat projection (WGSL conv_layer with
/// skip_v4 != 0). Output dims are the skip tensor's dims.
fn up_conv(up: &Tensor, skip: &Tensor, layer: &Layer) -> Result<Tensor, RenderError> {
    if layer.kh != 1 || layer.kw != 1 || up.c + skip.c != layer.in_c {
        return Err(RenderError(format!(
            "neural up-conv mismatch: up {} + skip {} vs layer {} (k {}x{})",
            up.c, skip.c, layer.in_c, layer.kh, layer.kw
        )));
    }
    let (w, h, oc) = (skip.w, skip.h, layer.out_c);
    let mut out = Tensor::zeros(w, h, oc);
    out.data
        .par_chunks_mut(w * oc)
        .enumerate()
        .for_each(|(y, row)| {
            let uy = ((y * up.h) / h).min(up.h - 1);
            for x in 0..w {
                let ux = ((x * up.w) / w).min(up.w - 1);
                let acc = &mut row[x * oc..(x + 1) * oc];
                acc.copy_from_slice(&layer.b);
                for (base, src) in [(0usize, up.px(ux, uy)), (up.c, skip.px(x, y))] {
                    for (i, &a) in src.iter().enumerate() {
                        if a == 0.0 {
                            continue;
                        }
                        let wrow = &layer.w[(base + i) * oc..][..oc];
                        for (o, &wv) in acc.iter_mut().zip(wrow) {
                            *o += a * wv;
                        }
                    }
                }
                for o in acc.iter_mut() {
                    *o = silu(*o);
                }
            }
        });
    Ok(out)
}

/// 2x2 average pool to floor(w/2) x floor(h/2) (WGSL avg_pool_2x2 with
/// the host-side dims from neural.rs).
fn pool2x2(input: &Tensor) -> Tensor {
    let ow = (input.w / 2).max(1);
    let oh = (input.h / 2).max(1);
    let c = input.c;
    let mut out = Tensor::zeros(ow, oh, c);
    out.data
        .par_chunks_mut(ow * c)
        .enumerate()
        .for_each(|(y, row)| {
            let sy0 = y * 2;
            let sy1 = (sy0 + 1).min(input.h - 1);
            for x in 0..ow {
                let sx0 = x * 2;
                let sx1 = (sx0 + 1).min(input.w - 1);
                let dst = &mut row[x * c..(x + 1) * c];
                let (a, b, d, e) = (
                    input.px(sx0, sy0),
                    input.px(sx1, sy0),
                    input.px(sx0, sy1),
                    input.px(sx1, sy1),
                );
                for i in 0..c {
                    dst[i] = (a[i] + b[i] + d[i] + e[i]) * 0.25;
                }
            }
        });
    out
}

#[inline]
fn clamp3(v: Vec3, lo: f32, hi: f32) -> Vec3 {
    Vec3::new(v.x.clamp(lo, hi), v.y.clamp(lo, hi), v.z.clamp(lo, hi))
}

#[inline]
fn demod_denom(alb: Vec3, hit: f32) -> Vec3 {
    let safe = clamp3(alb, 0.05, 1.0);
    Vec3::ONE + (safe - Vec3::ONE) * hit
}

/// Guide extraction mirroring WGSL raw_* helpers. `accum` is already
/// sample-averaged, so inv_samples == 1 here.
struct Guides {
    hdr: Vec3,
    alb: Vec3,
    rough: f32,
    nrm: Vec3,
    metal: f32,
    wpos: Vec3,
    hit: f32,
}

fn guides(p: &PixelAccum) -> Guides {
    let lum = p.color.x * 0.2126 + p.color.y * 0.7152 + p.color.z * 0.0722;
    let hdr = if (0.0..1e6).contains(&lum) {
        clamp3(p.color, 0.0, 64.0)
    } else {
        Vec3::ZERO
    };
    Guides {
        hdr,
        alb: clamp3(p.albedo, 0.0, 1.0),
        rough: p.roughness.clamp(0.04, 1.0),
        nrm: p.normal.normalize_or(Vec3::Y),
        metal: p.metallic.clamp(0.0, 1.0),
        wpos: p.world_pos,
        hit: p.hit.clamp(0.0, 1.0),
    }
}

fn irrad_at(accum: &[PixelAccum], w: usize, h: usize, x: i32, y: i32) -> Vec3 {
    let cx = x.clamp(0, w as i32 - 1) as usize;
    let cy = y.clamp(0, h as i32 - 1) as usize;
    let g = guides(&accum[cy * w + cx]);
    let den = demod_denom(g.alb, g.hit);
    clamp3(
        Vec3::new(g.hdr.x / den.x, g.hdr.y / den.y, g.hdr.z / den.z),
        0.0,
        64.0,
    )
}

/// WGSL prefilter_irrad_px: median firefly rejection over the 3x3
/// demodulated irradiance neighborhood.
fn prefilter_irrad(accum: &[PixelAccum], w: usize, h: usize, x: usize, y: usize) -> Vec3 {
    let c0 = irrad_at(accum, w, h, x as i32, y as i32);
    let lum = |c: Vec3| c.x * 0.2126 + c.y * 0.7152 + c.z * 0.0722;
    let lum0 = lum(c0);
    let mut lums = [0.0f32; 9];
    let mut sum_nb = Vec3::ZERO;
    let mut max_nb = 0.0f32;
    let mut n = 0;
    for dy in -1..=1i32 {
        for dx in -1..=1i32 {
            let c = irrad_at(accum, w, h, x as i32 + dx, y as i32 + dy);
            let l = lum(c);
            lums[n] = l;
            if dx != 0 || dy != 0 {
                sum_nb += c;
                max_nb = max_nb.max(l);
            }
            n += 1;
        }
    }
    lums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = lums[4];
    if lum0 > med * 12.0 + 8.0 || lum0 > max_nb * 5.0 + 1.2 {
        sum_nb * (1.0 / 8.0)
    } else {
        c0
    }
}

/// WGSL preprocess_input, stateless (history channels zero).
fn preprocess(accum: &[PixelAccum], w: usize, h: usize, cam: &Camera) -> Tensor {
    let mut out = Tensor::zeros(w, h, 16);
    out.data
        .par_chunks_mut(w * 16)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w {
                let g = guides(&accum[y * w + x]);
                let irrad = prefilter_irrad(accum, w, h, x, y);
                let log_irrad = Vec3::new(
                    (1.0 + irrad.x).ln(),
                    (1.0 + irrad.y).ln(),
                    (1.0 + irrad.z).ln(),
                );
                let z = (g.wpos - cam.pos).dot(cam.forward).clamp(0.0, 200.0) * g.hit;
                let log_depth = (1.0 + z).ln() * (1.0 / 5.3);
                let dst = &mut row[x * 16..(x + 1) * 16];
                dst[0..4].copy_from_slice(&[log_irrad.x, log_irrad.y, log_irrad.z, g.rough]);
                dst[4..8].copy_from_slice(&[g.alb.x, g.alb.y, g.alb.z, g.metal]);
                dst[8..12].copy_from_slice(&[g.nrm.x, g.nrm.y, g.nrm.z, log_depth]);
                dst[12..16].copy_from_slice(&[0.0, 0.0, 0.0, 0.0]);
            }
        });
    out
}

fn softmax9(l: &mut [f32; 9]) {
    let max_l = l.iter().copied().fold(f32::MIN, f32::max);
    let mut sum = 0.0;
    for v in l.iter_mut() {
        *v = (*v - max_l).clamp(-30.0, 0.0).exp();
        sum += *v;
    }
    let inv = 1.0 / sum.max(1e-8);
    for v in l.iter_mut() {
        *v *= inv;
    }
}

#[inline]
fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v.clamp(-24.0, 24.0)).exp())
}

/// WGSL kpn_remod_1x.
fn remod_1x(head: &Tensor, xin: &Tensor, accum: &[PixelAccum]) -> Vec<Vec3> {
    let (w, h) = (head.w, head.h);
    let mut out = vec![Vec3::ZERO; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, dst) in row.iter_mut().enumerate() {
            let hp = head.px(x, y);
            let mut l = [0.0f32; 9];
            l.copy_from_slice(&hp[0..9]);
            softmax9(&mut l);
            let mut kpn = Vec3::ZERO;
            let mut k = 0;
            for dy in -1..=1i32 {
                for dx in -1..=1i32 {
                    let cx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let cy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    let xp = xin.px(cx, cy);
                    kpn += Vec3::new(xp[0], xp[1], xp[2]) * l[k];
                    k += 1;
                }
            }
            let xt = xin.px(x, y);
            let w_t = sigmoid(hp[9]) * xt[15];
            let blended = kpn * (1.0 - w_t) + Vec3::new(xt[12], xt[13], xt[14]) * w_t;
            let res = Vec3::new(hp[10], hp[11], hp[12]);
            let res = Vec3::new(
                2.0 * res.x.clamp(-12.0, 12.0).tanh(),
                2.0 * res.y.clamp(-12.0, 12.0).tanh(),
                2.0 * res.z.clamp(-12.0, 12.0).tanh(),
            );
            let pred_log = clamp3(blended + res, 0.0, 4.25);
            let g = guides(&accum[y * w + x]);
            let den = demod_denom(g.alb, g.hit);
            let expm1 = Vec3::new(
                pred_log.x.exp() - 1.0,
                pred_log.y.exp() - 1.0,
                pred_log.z.exp() - 1.0,
            );
            *dst = clamp3(
                Vec3::new(expm1.x * den.x, expm1.y * den.y, expm1.z * den.z),
                0.0,
                64.0,
            );
        }
    });
    out
}

/// WGSL bilateral_half_2x: guide-gated bilinear denom/history at an
/// output pixel, sampled from half-res guides.
#[allow(clippy::too_many_arguments)]
fn bilateral_half_2x(
    xin: &Tensor,
    accum: &[PixelAccum],
    gx: usize,
    gy: usize,
    hx: usize,
    hy: usize,
    out_w: usize,
    out_h: usize,
) -> (Vec3, Vec3, f32) {
    let (iw, ih) = (xin.w, xin.h);
    let x2_0 = xin.px(hx, hy);
    let n0 = Vec3::new(x2_0[8], x2_0[9], x2_0[10]);
    let d0 = x2_0[11];
    let h0 = guides(&accum[hy * iw + hx]).hit;
    let fx = (gx as f32 + 0.5) * (iw as f32 / out_w as f32) - 0.5;
    let fy = (gy as f32 + 0.5) * (ih as f32 / out_h as f32) - 0.5;
    let ix = fx.floor() as i32;
    let iy = fy.floor() as i32;
    let tx = fx - ix as f32;
    let ty = fy - iy as f32;
    let mut acc_d = Vec3::ZERO;
    let mut acc_wh = Vec3::ZERO;
    let mut acc_hv = 0.0f32;
    let mut w_sum = 0.0f32;
    for oy in 0..=1i32 {
        let wy = if oy == 0 { 1.0 - ty } else { ty };
        let sy = (iy + oy).clamp(0, ih as i32 - 1) as usize;
        for ox in 0..=1i32 {
            let wx = if ox == 0 { 1.0 - tx } else { tx };
            let sx = (ix + ox).clamp(0, iw as i32 - 1) as usize;
            let xp = xin.px(sx, sy);
            let g = guides(&accum[sy * iw + sx]);
            let same = (g.hit - h0).abs() < 0.25
                && Vec3::new(xp[8], xp[9], xp[10]).dot(n0) > 0.75
                && (xp[11] - d0).abs() < 0.06;
            let wgt = wx * wy * if same { 1.0 } else { 0.02 };
            acc_d += demod_denom(g.alb, g.hit) * wgt;
            acc_wh += Vec3::new(xp[12], xp[13], xp[14]) * wgt;
            acc_hv += xp[15] * wgt;
            w_sum += wgt;
        }
    }
    let inv = 1.0 / w_sum.max(1e-6);
    (acc_d * inv, acc_wh * inv, acc_hv * inv)
}

/// WGSL kpn_remod_2x. `head` is the 64-channel pixel-shuffle head at
/// half resolution; output is `out_w x out_h`.
fn remod_2x(
    head: &Tensor,
    xin: &Tensor,
    accum: &[PixelAccum],
    out_w: usize,
    out_h: usize,
) -> Vec<Vec3> {
    let (iw, ih) = (head.w, head.h);
    let mut out = vec![Vec3::ZERO; out_w * out_h];
    out.par_chunks_mut(out_w).enumerate().for_each(|(gy, row)| {
        let hy = (gy >> 1).min(ih - 1);
        for (gx, dst) in row.iter_mut().enumerate() {
            let hx = (gx >> 1).min(iw - 1);
            let sub = ((gy & 1) << 1) | (gx & 1);
            let hp = head.px(hx, hy);
            let mut l = [0.0f32; 9];
            for (c, v) in l.iter_mut().enumerate() {
                *v = hp[c * 4 + sub];
            }
            softmax9(&mut l);
            let mut kpn = Vec3::ZERO;
            let mut k = 0;
            for dy in -1..=1i32 {
                for dx in -1..=1i32 {
                    let cx = (hx as i32 + dx).clamp(0, iw as i32 - 1) as usize;
                    let cy = (hy as i32 + dy).clamp(0, ih as i32 - 1) as usize;
                    let xp = xin.px(cx, cy);
                    kpn += Vec3::new(xp[0], xp[1], xp[2]) * l[k];
                    k += 1;
                }
            }
            let (denom, w_hist, h_valid) =
                bilateral_half_2x(xin, accum, gx, gy, hx, hy, out_w, out_h);
            let w_t = sigmoid(hp[48 + sub]) * h_valid;
            let blended = kpn * (1.0 - w_t) + w_hist * w_t;
            let res = Vec3::new(hp[36 + sub], hp[40 + sub], hp[44 + sub]);
            let res = Vec3::new(
                0.35 * res.x.clamp(-12.0, 12.0).tanh(),
                0.35 * res.y.clamp(-12.0, 12.0).tanh(),
                0.35 * res.z.clamp(-12.0, 12.0).tanh(),
            );
            let pred_log = clamp3(blended + res, 0.0, 4.25);
            let expm1 = Vec3::new(
                pred_log.x.exp() - 1.0,
                pred_log.y.exp() - 1.0,
                pred_log.z.exp() - 1.0,
            );
            *dst = clamp3(
                Vec3::new(expm1.x * denom.x, expm1.y * denom.y, expm1.z * denom.z),
                0.0,
                64.0,
            );
        }
    });
    out
}

/// Run neural inference on CPU over sample-averaged `accum` guides at
/// `in_w x in_h`, producing linear HDR colors at `out_w x out_h`
/// (equal to input for 1x, double for 2x). Mirrors the GPU layer
/// schedule in `neural.rs::run_gpu_neural_tile`.
#[allow(clippy::too_many_arguments)]
pub fn run_neural_cpu(
    accum: &[PixelAccum],
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    is_2x: bool,
    cam: &Camera,
) -> Result<Vec<Vec3>, RenderError> {
    let (iw, ih) = (in_w as usize, in_h as usize);
    if iw < 8 || ih < 8 || accum.len() != iw * ih {
        return Err(RenderError(format!(
            "neural CPU input must be >=8x8 with matching guides (got {iw}x{ih}, {} px)",
            accum.len()
        )));
    }
    let expect = if is_2x { (iw * 2, ih * 2) } else { (iw, ih) };
    if (out_w as usize, out_h as usize) != expect {
        return Err(RenderError(format!(
            "neural CPU output {out_w}x{out_h} does not match {}x{} input (2x={is_2x})",
            iw, ih
        )));
    }
    let m = model(is_2x)?;
    let want_layers = if is_2x { 11 } else { 12 };
    if m.layers.len() != want_layers {
        return Err(RenderError(format!(
            "neural model layer count {} != {want_layers}",
            m.layers.len()
        )));
    }
    let l = &m.layers;
    let xin = preprocess(accum, iw, ih, cam);
    let e0 = conv(&conv(&xin, &l[0], true)?, &l[1], true)?;
    let e1 = conv(&conv(&pool2x2(&e0), &l[2], true)?, &l[3], true)?;
    let mid = conv(&conv(&pool2x2(&e1), &l[4], true)?, &l[5], true)?;
    if is_2x {
        let dec1 = conv(&up_conv(&mid, &e1, &l[6])?, &l[7], true)?;
        let dec0 = conv(&up_conv(&dec1, &e0, &l[8])?, &l[9], true)?;
        let head = conv(&dec0, &l[10], false)?;
        Ok(remod_2x(&head, &xin, accum, out_w as usize, out_h as usize))
    } else {
        let mid_b = conv(&mid, &l[6], true)?;
        let dec1 = conv(&up_conv(&mid_b, &e1, &l[7])?, &l[8], true)?;
        let dec0 = conv(&up_conv(&dec1, &e0, &l[9])?, &l[10], true)?;
        let head = conv(&dec0, &l[11], false)?;
        Ok(remod_1x(&head, &xin, accum))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cam() -> Camera {
        Camera {
            pos: Vec3::new(0.0, 1.5, 5.0),
            target: Vec3::ZERO,
            hint_up: Vec3::Y,
            forward: Vec3::new(0.0, 0.0, -1.0),
            right: Vec3::new(1.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y: 45.0,
            orthographic_size: None,
            aperture: 0.0,
            focus_distance: 5.0,
            auto_focus: false,
            exposure: 0.0,
        }
    }

    #[test]
    fn f16_decode_known_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert!((f16_to_f32(0x3555) - 0.33325).abs() < 1e-4);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x0001) > 0.0 && f16_to_f32(0x0001) < 1e-6);
    }

    #[test]
    fn embedded_weights_parse_with_expected_shapes() {
        // Base64 storage decodes to the exact original .uwts bytes
        // (sizes + magic; SHA-256 recorded in weights/README.md).
        let w1 = embedded_weights(false).unwrap();
        assert_eq!(w1.len(), 790_272);
        assert_eq!(&w1[0..8], b"UMBRWTS2");
        let w2 = embedded_weights(true).unwrap();
        assert_eq!(w2.len(), 665_640);
        assert_eq!(&w2[0..8], b"UMBRWTS2");
        assert_eq!(decode_base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(decode_base64("aGk=\n").unwrap(), b"hi");
        assert!(decode_base64("a!k=").is_err());
        assert!(decode_base64("abc").is_err());
        assert!(decode_base64("a===").is_err());
        let m1 = model(false).unwrap();
        assert_eq!(m1.layers.len(), 12);
        assert_eq!((m1.layers[0].in_c, m1.layers[0].out_c), (16, 48));
        assert_eq!((m1.layers[11].in_c, m1.layers[11].out_c), (48, 16));
        let m2 = model(true).unwrap();
        assert_eq!(m2.layers.len(), 11);
        assert_eq!((m2.layers[10].in_c, m2.layers[10].out_c), (48, 64));
    }

    #[test]
    fn cpu_neural_1x_2x_finite_and_deterministic() {
        let (w, h) = (32usize, 24usize);
        let accum: Vec<PixelAccum> = (0..w * h)
            .map(|i| {
                let x = (i % w) as f32 / w as f32;
                PixelAccum {
                    color: Vec3::new(0.4 + x, 0.5, 0.3),
                    albedo: Vec3::new(0.7, 0.5, 0.4),
                    normal: Vec3::Y,
                    roughness: 0.8,
                    metallic: 0.0,
                    world_pos: Vec3::new(x * 2.0 - 1.0, 0.0, 0.0),
                    hit: 1.0,
                }
            })
            .collect();
        let cam = test_cam();
        let a = run_neural_cpu(&accum, 32, 24, 32, 24, false, &cam).unwrap();
        let b = run_neural_cpu(&accum, 32, 24, 32, 24, false, &cam).unwrap();
        assert_eq!(a.len(), 32 * 24);
        assert!(a.iter().all(|c| c.is_finite()));
        assert!(a
            .iter()
            .zip(&b)
            .all(|(p, q)| p.x == q.x && p.y == q.y && p.z == q.z));
        let up = run_neural_cpu(&accum, 32, 24, 64, 48, true, &cam).unwrap();
        assert_eq!(up.len(), 64 * 48);
        assert!(up.iter().all(|c| c.is_finite()));
        // Bad dims are typed errors, never panics.
        assert!(run_neural_cpu(&accum, 32, 24, 30, 24, false, &cam).is_err());
        assert!(run_neural_cpu(&accum[..16], 4, 4, 4, 4, false, &cam).is_err());
    }
}
