use std::f32::consts::{FRAC_PI_2, PI};
use std::path::Path;

use crate::IoError;

pub const MIX_SAMPLE_RATE: u32 = 48_000;
const MAX_WAV_BYTES: u64 = 256 * 1024 * 1024;
const MAX_MIX_SECONDS: f32 = 3600.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioSynthKind {
    Boom,
    Whoosh,
    Chime,
    Pad,
    Kick,
    Click,
}

impl AudioSynthKind {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "boom" => Some(Self::Boom),
            "whoosh" => Some(Self::Whoosh),
            "chime" => Some(Self::Chime),
            "pad" => Some(Self::Pad),
            "kick" => Some(Self::Kick),
            "click" => Some(Self::Click),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Boom => "boom",
            Self::Whoosh => "whoosh",
            Self::Chime => "chime",
            Self::Pad => "pad",
            Self::Kick => "kick",
            Self::Click => "click",
        }
    }

    pub fn default_freq(self) -> f32 {
        match self {
            Self::Boom => 52.0,
            Self::Whoosh => 680.0,
            Self::Chime => 523.25,
            Self::Pad => 220.0,
            Self::Kick => 58.0,
            Self::Click => 1250.0,
        }
    }
}

#[derive(Clone, Debug)]
pub enum AudioSource {
    WavSamples(Vec<[f32; 2]>),
    Synth {
        kind: AudioSynthKind,
        freq: f32,
        seed: u64,
    },
}

#[derive(Clone, Debug)]
pub struct AudioClipSpec {
    pub name: String,
    pub start_sec: f32,
    pub duration_sec: f32,
    pub gain: f32,
    pub pan: f32,
    pub fade_in_sec: f32,
    pub fade_out_sec: f32,
    pub source: AudioSource,
}

#[derive(Clone, Debug)]
pub struct MixedAudio {
    pub sample_rate: u32,
    pub samples: Vec<[f32; 2]>,
    pub integrated_lufs: f32,
    pub peak_dbfs: f32,
    pub duration_sec: f32,
}

/// Decoded WAV plus non-fatal warnings (e.g. >10 min truncation).
/// Truncation must never be silent: callers surface `warnings` as
/// diagnostics so agents know audio was cut.
#[derive(Clone, Debug, Default)]
pub struct WavDecode {
    pub samples: Vec<[f32; 2]>,
    pub warnings: Vec<String>,
}

/// Maximum decoded clip length kept, in seconds (10 minutes at 48 kHz).
pub const MAX_WAV_SECONDS: f64 = 600.0;

pub fn read_wav_stereo_48k(path: &str) -> Result<Vec<[f32; 2]>, IoError> {
    Ok(read_wav_stereo_48k_report(path)?.samples)
}

pub fn read_wav_stereo_48k_report(path: &str) -> Result<WavDecode, IoError> {
    let meta =
        std::fs::metadata(path).map_err(|e| IoError(format!("cannot stat WAV '{path}': {e}")))?;
    if meta.len() > MAX_WAV_BYTES {
        return Err(IoError(format!(
            "WAV '{path}' is {} bytes (exceeds {MAX_WAV_BYTES} limit)",
            meta.len()
        )));
    }
    let bytes =
        std::fs::read(path).map_err(|e| IoError(format!("cannot read WAV '{path}': {e}")))?;
    decode_wav_stereo_48k_report(&bytes, path)
}

pub fn decode_wav_stereo_48k(bytes: &[u8], label: &str) -> Result<Vec<[f32; 2]>, IoError> {
    Ok(decode_wav_stereo_48k_report(bytes, label)?.samples)
}

pub fn decode_wav_stereo_48k_report(bytes: &[u8], label: &str) -> Result<WavDecode, IoError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(IoError(format!(
            "'{label}' is not a valid RIFF/WAVE audio file"
        )));
    }

    let mut pos = 12usize;
    let mut fmt_parsed = None;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos
            .checked_add(chunk_size)
            .ok_or_else(|| IoError(format!("WAV '{label}' chunk size overflow")))?;
        if end > bytes.len() {
            return Err(IoError(format!(
                "WAV '{label}' truncated inside chunk '{}'",
                String::from_utf8_lossy(id)
            )));
        }
        let payload = &bytes[pos..end];
        if id == b"fmt " {
            if payload.len() < 16 {
                return Err(IoError(format!("WAV '{label}' fmt chunk too short")));
            }
            let raw_tag = u16::from_le_bytes([payload[0], payload[1]]);
            let channels = u16::from_le_bytes([payload[2], payload[3]]);
            let sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
            let effective_tag = if raw_tag == 0xFFFE {
                if payload.len() < 40 {
                    return Err(IoError(format!(
                        "WAV '{label}' WAVE_FORMAT_EXTENSIBLE fmt chunk too short"
                    )));
                }
                u16::from_le_bytes([payload[24], payload[25]])
            } else {
                raw_tag
            };
            fmt_parsed = Some((effective_tag, channels, sample_rate, bits_per_sample));
        } else if id == b"data" {
            data_slice = Some(payload);
        }
        pos = end + (chunk_size & 1);
    }

    let (tag, channels, sample_rate, bits) =
        fmt_parsed.ok_or_else(|| IoError(format!("WAV '{label}' missing 'fmt ' chunk")))?;
    let data = data_slice.ok_or_else(|| IoError(format!("WAV '{label}' missing 'data' chunk")))?;

    if channels == 0 || channels > 64 || !(1_000..=384_000).contains(&sample_rate) {
        return Err(IoError(format!(
            "WAV '{label}' has invalid channels={channels} or sample_rate={sample_rate} (supported 1000..=384000)"
        )));
    }
    let bytes_per_sample = match (tag, bits) {
        (1, 8) => 1usize,
        (1, 16) => 2usize,
        (1, 24) => 3usize,
        (1, 32) | (3, 32) => 4usize,
        _ => {
            return Err(IoError(format!(
                "WAV '{label}' unsupported encoding tag={tag} bits={bits} (supports PCM 8/16/24/32 and float32)"
            )));
        }
    };

    let frame_bytes = bytes_per_sample * (channels as usize);
    let total_frames = data.len() / frame_bytes;
    let mut stereo = Vec::with_capacity(total_frames);

    for f in 0..total_frames {
        let base = f * frame_bytes;
        let ch0 = decode_sample(&data[base..base + bytes_per_sample], tag, bits);
        let ch1 = if channels >= 2 {
            let off = base + bytes_per_sample;
            decode_sample(&data[off..off + bytes_per_sample], tag, bits)
        } else {
            ch0
        };
        stereo.push([ch0.clamp(-1.0, 1.0), ch1.clamp(-1.0, 1.0)]);
    }

    let source_seconds = total_frames as f64 / f64::from(sample_rate);
    let mut warnings = Vec::new();
    if source_seconds > MAX_WAV_SECONDS {
        warnings.push(format!(
            "WAV '{label}' is {source_seconds:.1}s; truncated to {MAX_WAV_SECONDS:.0}s (10 minute decode cap) — split the clip or raise the cap deliberately"
        ));
    }
    let cap = (MIX_SAMPLE_RATE as f64 * MAX_WAV_SECONDS) as usize;
    let mut samples = if sample_rate == MIX_SAMPLE_RATE {
        stereo
    } else {
        resample_stereo_linear(&stereo, sample_rate, MIX_SAMPLE_RATE)
    };
    samples.truncate(cap);
    Ok(WavDecode { samples, warnings })
}

fn decode_sample(bytes: &[u8], tag: u16, bits: u16) -> f32 {
    match (tag, bits) {
        (1, 8) => (bytes[0] as f32 - 128.0) / 128.0,
        (1, 16) => i16::from_le_bytes([bytes[0], bytes[1]]) as f32 / 32768.0,
        (1, 24) => {
            let sign = if bytes[2] & 0x80 != 0 { 0xFF } else { 0x00 };
            let v = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], sign]);
            v as f32 / 8_388_608.0
        }
        (1, 32) => {
            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32 / 2_147_483_648.0
        }
        (3, 32) => {
            let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if v.is_finite() {
                v
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}

fn resample_stereo_linear(src: &[[f32; 2]], src_rate: u32, dst_rate: u32) -> Vec<[f32; 2]> {
    if src.is_empty() || src_rate == dst_rate {
        return src.to_vec();
    }
    let ratio = dst_rate as f64 / src_rate as f64;
    // Caller validates rate; still cap resampled length (10 min at 48 kHz)
    // so a tiny declared rate cannot amplify allocation without bound.
    let out_len = (((src.len() as f64) * ratio).round().max(1.0) as usize).min(48_000 * 600);
    let mut out = Vec::with_capacity(out_len);
    let last = src.len() - 1;
    for i in 0..out_len {
        let pos = (i as f64) / ratio;
        let idx = (pos.floor() as usize).min(last);
        let next = (idx + 1).min(last);
        let frac = (pos - idx as f64) as f32;
        let l = src[idx][0] + (src[next][0] - src[idx][0]) * frac;
        let r = src[idx][1] + (src[next][1] - src[idx][1]) * frac;
        out.push([l, r]);
    }
    out
}

pub fn encode_wav_pcm16_bytes(sample_rate: u32, samples: &[[f32; 2]]) -> Result<Vec<u8>, IoError> {
    if sample_rate == 0 {
        return Err(IoError("sample rate must be positive".into()));
    }
    let channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let byte_rate = sample_rate * (channels as u32) * (bits_per_sample as u32 / 8);
    let block_align = channels * (bits_per_sample / 8);
    let data_bytes = (samples.len() as u64) * (block_align as u64);
    let riff_size = 36u64 + data_bytes;
    if riff_size > u32::MAX as u64 {
        return Err(IoError("WAV output exceeds 4 GB RIFF limit".into()));
    }

    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(riff_size as u32).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&(data_bytes as u32).to_le_bytes());

    for &[l, r] in samples {
        let ql = (l.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let qr = (r.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&ql.to_le_bytes());
        buf.extend_from_slice(&qr.to_le_bytes());
    }
    Ok(buf)
}

pub fn write_wav_pcm16(path: &str, sample_rate: u32, samples: &[[f32; 2]]) -> Result<(), IoError> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| IoError(format!("cannot create directory for '{path}': {e}")))?;
        }
    }
    let bytes = encode_wav_pcm16_bytes(sample_rate, samples)?;
    std::fs::write(path, bytes).map_err(|e| IoError(format!("failed to write WAV '{path}': {e}")))
}

pub fn synthesize_sfx(
    kind: AudioSynthKind,
    freq: f32,
    duration_sec: f32,
    seed: u64,
) -> Vec<[f32; 2]> {
    let dur = duration_sec.clamp(0.02, 120.0);
    let len = (dur * MIX_SAMPLE_RATE as f32).round().max(1.0) as usize;
    let base_f = if freq.is_finite() && freq > 10.0 {
        freq.clamp(15.0, 16_000.0)
    } else {
        kind.default_freq()
    };
    let mut out = Vec::with_capacity(len);
    let mut phase_a = 0.0f64;
    let mut phase_b = 0.0f64;
    let mut lp_l = 0.0f32;
    let mut lp_r = 0.0f32;
    let sr = MIX_SAMPLE_RATE as f64;

    for i in 0..len {
        let t = i as f32 / MIX_SAMPLE_RATE as f32;
        let u = i as f32 / len as f32;
        let n_l = hash_noise(seed, i as u64, 0);
        let n_r = hash_noise(seed, i as u64, 1);

        let (l, r) = match kind {
            AudioSynthKind::Boom => {
                let sweep = base_f * (0.45 + 1.45 * (-t * 5.2).exp());
                phase_a += (sweep as f64) / sr;
                phase_b += (sweep as f64 * 2.0) / sr;
                lp_l = lp_l * 0.94 + n_l * 0.06;
                lp_r = lp_r * 0.94 + n_r * 0.06;
                let sub = (phase_a * 2.0 * PI as f64).sin() as f32;
                let overtone = (phase_b * 2.0 * PI as f64).sin() as f32 * 0.25 * (-t * 9.0).exp();
                let env = (1.0 - (-t * 180.0).exp()) * (-t * 2.8 / dur.max(0.25)).exp();
                let sig_l = (sub + overtone + lp_l * 0.35 * (-t * 8.0).exp()) * env * 0.85;
                let sig_r = (sub + overtone + lp_r * 0.35 * (-t * 8.0).exp()) * env * 0.85;
                (sig_l, sig_r)
            }
            AudioSynthKind::Whoosh => {
                let swell = (PI * u).sin().powf(1.3);
                let cutoff = (0.04 + 0.36 * (PI * u).sin()).clamp(0.02, 0.5);
                lp_l += (n_l - lp_l) * cutoff;
                lp_r += (n_r - lp_r) * cutoff;
                let tone_f = base_f * (0.65 + 0.7 * (PI * u).sin());
                phase_a += (tone_f as f64) / sr;
                let airy = (phase_a * 2.0 * PI as f64).sin() as f32 * 0.14;
                let pan_shift = (u - 0.5) * 0.6;
                let g_l = (1.0 - pan_shift).max(0.35);
                let g_r = (1.0 + pan_shift).max(0.35);
                (
                    (lp_l + airy) * swell * g_l * 0.8,
                    (lp_r + airy) * swell * g_r * 0.8,
                )
            }
            AudioSynthKind::Chime => {
                let env = (1.0 - (-t * 260.0).exp()) * (-t * 3.8 / dur.max(0.2)).exp();
                let a = (2.0 * PI * base_f * t).sin();
                let b = (2.0 * PI * (base_f * 1.498) * t).sin() * 0.45 * (-t * 2.0).exp();
                let c = (2.0 * PI * (base_f * 2.0) * t).sin() * 0.30 * (-t * 3.5).exp();
                let d = (2.0 * PI * (base_f * 3.01) * t).sin() * 0.15 * (-t * 6.0).exp();
                let s = (a + b + c + d) * env * 0.42;
                (s, s * 0.98 + b * env * 0.08)
            }
            AudioSynthKind::Pad => {
                let env = (PI * u).sin().powf(0.45);
                let f1 = base_f;
                let f2 = base_f * 1.0035;
                let f5 = base_f * 1.4983;
                let f8 = base_f * 2.0;
                let v1 = (2.0 * PI * f1 * t).sin();
                let v2 = (2.0 * PI * f2 * t).sin();
                let v5 = (2.0 * PI * f5 * t).sin() * 0.55;
                let v8 = (2.0 * PI * f8 * t).sin() * 0.35;
                let l = (v1 * 0.65 + v2 * 0.35 + v5 + v8) * env * 0.28;
                let r = (v1 * 0.35 + v2 * 0.65 + v5 + v8) * env * 0.28;
                (l, r)
            }
            AudioSynthKind::Kick => {
                let sweep = base_f + 135.0 * (-t * 42.0).exp();
                phase_a += (sweep as f64) / sr;
                let body = (phase_a * 2.0 * PI as f64).sin() as f32;
                let snap = n_l * (-t * 140.0).exp() * 0.25;
                let env = (1.0 - (-t * 400.0).exp()) * (-t * 11.0 / dur.max(0.15)).exp();
                let s = (body + snap) * env * 0.9;
                (s, s)
            }
            AudioSynthKind::Click => {
                let env = (-t * 95.0).exp();
                let ping = (2.0 * PI * base_f * t).sin();
                let s = (ping * 0.7 + n_l * 0.3) * env * 0.75;
                (s, s)
            }
        };
        out.push([l, r]);
    }
    out
}

fn hash_noise(seed: u64, idx: u64, ch: u64) -> f32 {
    let mut x =
        seed ^ idx.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ch.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let unit = ((x >> 40) as f32) / 16_777_215.0;
    unit * 2.0 - 1.0
}

pub fn mix_audio_timeline(
    duration_sec: f32,
    target_lufs: f32,
    clips: &[AudioClipSpec],
) -> Result<MixedAudio, IoError> {
    if !duration_sec.is_finite() || duration_sec <= 0.0 || duration_sec > MAX_MIX_SECONDS {
        return Err(IoError(format!(
            "audio mix duration {duration_sec}s must be in (0, {MAX_MIX_SECONDS}]"
        )));
    }
    let total_samples = (duration_sec * MIX_SAMPLE_RATE as f32).round().max(1.0) as usize;
    let mut bus = vec![[0.0f32; 2]; total_samples];

    for (idx, clip) in clips.iter().enumerate() {
        let start_idx = (clip.start_sec.max(0.0) * MIX_SAMPLE_RATE as f32).round() as usize;
        if start_idx >= total_samples {
            continue;
        }
        let samples_owned;
        let clip_samples: &[[f32; 2]] = match &clip.source {
            AudioSource::WavSamples(s) => s.as_slice(),
            AudioSource::Synth { kind, freq, seed } => {
                let d = if clip.duration_sec > 0.0 {
                    clip.duration_sec
                } else {
                    1.0
                };
                samples_owned = synthesize_sfx(*kind, *freq, d, *seed ^ idx as u64);
                samples_owned.as_slice()
            }
        };
        if clip_samples.is_empty() {
            continue;
        }

        let max_len = if clip.duration_sec > 0.0 {
            ((clip.duration_sec * MIX_SAMPLE_RATE as f32).round() as usize).min(clip_samples.len())
        } else {
            clip_samples.len()
        };
        let play_len = max_len.min(total_samples - start_idx);
        if play_len == 0 {
            continue;
        }

        let fade_in_samples = (clip.fade_in_sec.max(0.0) * MIX_SAMPLE_RATE as f32).round() as usize;
        let fade_out_samples =
            (clip.fade_out_sec.max(0.0) * MIX_SAMPLE_RATE as f32).round() as usize;
        let pan = clip.pan.clamp(-1.0, 1.0);
        let theta = (pan + 1.0) * 0.5 * FRAC_PI_2;
        let pan_l = theta.cos() * std::f32::consts::SQRT_2;
        let pan_r = theta.sin() * std::f32::consts::SQRT_2;
        let gain = clip.gain.clamp(0.0, 16.0);

        for i in 0..play_len {
            let mut env = 1.0f32;
            if fade_in_samples > 0 && i < fade_in_samples {
                let u = i as f32 / fade_in_samples as f32;
                env *= 0.5 * (1.0 - (PI * u).cos());
            }
            if fade_out_samples > 0 && i + fade_out_samples >= play_len {
                let rem = play_len - 1 - i;
                let u = rem as f32 / fade_out_samples as f32;
                env *= 0.5 * (1.0 - (PI * u).cos());
            }
            let s = clip_samples[i];
            let dst = &mut bus[start_idx + i];
            dst[0] += s[0] * gain * env * pan_l;
            dst[1] += s[1] * gain * env * pan_r;
        }
    }

    let raw_lufs = measure_bs1770_lufs(&bus);
    if raw_lufs > -68.0 {
        let desired = target_lufs.clamp(-36.0, -6.0);
        let delta_db = desired - raw_lufs;
        let scale = (10.0f32.powf(delta_db / 20.0)).clamp(0.05, 8.0);
        for frame in &mut bus {
            frame[0] = soft_limit(frame[0] * scale);
            frame[1] = soft_limit(frame[1] * scale);
        }
    } else {
        for frame in &mut bus {
            frame[0] = soft_limit(frame[0]);
            frame[1] = soft_limit(frame[1]);
        }
    }

    let integrated_lufs = measure_bs1770_lufs(&bus);
    let mut peak = 0.0f32;
    for &[l, r] in &bus {
        peak = peak.max(l.abs()).max(r.abs());
    }
    let peak_dbfs = if peak > 1e-6 {
        20.0 * peak.log10()
    } else {
        -120.0
    };

    Ok(MixedAudio {
        sample_rate: MIX_SAMPLE_RATE,
        samples: bus,
        integrated_lufs,
        peak_dbfs,
        duration_sec,
    })
}

fn soft_limit(x: f32) -> f32 {
    const THRESHOLD: f32 = 0.84;
    const CEILING: f32 = 0.944;
    let ax = x.abs();
    if ax <= THRESHOLD {
        return x;
    }
    let excess = ax - THRESHOLD;
    let head = CEILING - THRESHOLD;
    let limited = THRESHOLD + head * (excess / head).tanh();
    x.signum() * limited.min(CEILING)
}

#[derive(Default)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// ITU-R BS.1770-4 K-weighted integrated loudness at 48 kHz.
pub fn measure_bs1770_lufs(samples: &[[f32; 2]]) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let make_stage1 = || Biquad {
        b0: 1.535_124_859_586_97,
        b1: -2.691_696_189_406_38,
        b2: 1.198_392_810_852_85,
        a1: -1.690_659_293_182_41,
        a2: 0.732_480_774_215_85,
        z1: 0.0,
        z2: 0.0,
    };
    let make_stage2 = || Biquad {
        b0: 1.0,
        b1: -2.0,
        b2: 1.0,
        a1: -1.990_047_454_833_98,
        a2: 0.990_072_250_366_21,
        z1: 0.0,
        z2: 0.0,
    };

    let mut s1_l = make_stage1();
    let mut s2_l = make_stage2();
    let mut s1_r = make_stage1();
    let mut s2_r = make_stage2();

    let mut powers = Vec::with_capacity(samples.len());
    let mut sum_all = 0.0f64;
    for &[l, r] in samples {
        let yl = s2_l.step(s1_l.step(l as f64));
        let yr = s2_r.step(s1_r.step(r as f64));
        let p = yl * yl + yr * yr;
        sum_all += p;
        powers.push(p);
    }

    let block_len = (MIX_SAMPLE_RATE as usize * 4) / 10; // 400 ms
    let hop = MIX_SAMPLE_RATE as usize / 10; // 100 ms
    if powers.len() >= block_len {
        let mut gated = Vec::new();
        let mut start = 0usize;
        while start + block_len <= powers.len() {
            let mean_p: f64 =
                powers[start..start + block_len].iter().sum::<f64>() / (block_len as f64);
            let lufs = -0.691 + 10.0 * mean_p.max(1e-12).log10();
            if lufs > -70.0 {
                gated.push(mean_p);
            }
            start += hop;
        }
        if !gated.is_empty() {
            let mean_abs: f64 = gated.iter().sum::<f64>() / (gated.len() as f64);
            let abs_lufs = -0.691 + 10.0 * mean_abs.max(1e-12).log10();
            let rel_thresh = abs_lufs - 10.0;
            let rel_blocks: Vec<f64> = gated
                .into_iter()
                .filter(|&p| (-0.691 + 10.0 * p.max(1e-12).log10()) > rel_thresh)
                .collect();
            if !rel_blocks.is_empty() {
                let final_p = rel_blocks.iter().sum::<f64>() / (rel_blocks.len() as f64);
                return (-0.691 + 10.0 * final_p.max(1e-12).log10()) as f32;
            }
        }
    }

    let mean_p = sum_all / (powers.len() as f64);
    if mean_p <= 1e-12 {
        -120.0
    } else {
        (-0.691 + 10.0 * mean_p.log10()) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_pcm16_roundtrip_and_resampling_work() {
        let dir = std::env::temp_dir().join(format!("umbra_audio_test_{}", std::process::id()));
        let wav_path = dir.join("tone.wav");
        let sr = 24_000u32;
        let samples: Vec<[f32; 2]> = (0..12_000)
            .map(|i| {
                let s = (2.0 * PI * 440.0 * i as f32 / sr as f32).sin() * 0.4;
                [s, -s]
            })
            .collect();
        write_wav_pcm16(&wav_path.to_string_lossy(), sr, &samples).unwrap();
        let decoded = read_wav_stereo_48k(&wav_path.to_string_lossy()).unwrap();
        assert_eq!(decoded.len(), 24_000);
        let peak = decoded.iter().map(|s| s[0].abs()).fold(0.0f32, f32::max);
        assert!(
            (peak - 0.4).abs() < 0.02,
            "unexpected resampled peak {peak}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn synth_mix_is_deterministic_and_loudness_normalized() {
        let clips = vec![
            AudioClipSpec {
                name: "bed".into(),
                start_sec: 0.0,
                duration_sec: 2.0,
                gain: 0.5,
                pan: 0.0,
                fade_in_sec: 0.1,
                fade_out_sec: 0.2,
                source: AudioSource::Synth {
                    kind: AudioSynthKind::Pad,
                    freq: 220.0,
                    seed: 7,
                },
            },
            AudioClipSpec {
                name: "hit".into(),
                start_sec: 0.5,
                duration_sec: 0.8,
                gain: 1.0,
                pan: -0.2,
                fade_in_sec: 0.01,
                fade_out_sec: 0.15,
                source: AudioSource::Synth {
                    kind: AudioSynthKind::Boom,
                    freq: 55.0,
                    seed: 9,
                },
            },
        ];
        let a = mix_audio_timeline(2.0, -16.0, &clips).unwrap();
        let b = mix_audio_timeline(2.0, -16.0, &clips).unwrap();
        assert_eq!(a.samples.len(), 96_000);
        assert_eq!(a.samples, b.samples);
        assert!(
            (a.integrated_lufs - (-16.0)).abs() < 2.5,
            "LUFS={}",
            a.integrated_lufs
        );
        assert!(a.peak_dbfs <= -0.45, "peak_dbfs={}", a.peak_dbfs);
    }

    #[test]
    fn malformed_wav_is_rejected() {
        assert!(decode_wav_stereo_48k(b"RIFF\x00\x00\x00\x00AVI ", "bad").is_err());
        assert!(decode_wav_stereo_48k(b"RIFF\x04\x00\x00\x00WAVE", "nofmt").is_err());
    }
}

#[cfg(test)]
mod wav_truncation_tests {
    use super::*;

    fn wav_bytes(rate: u32, seconds: f32) -> Vec<u8> {
        let n = (rate as f32 * seconds) as usize;
        let samples = vec![[0.1f32, 0.1]; n];
        encode_wav_pcm16_bytes(rate, &samples).unwrap()
    }

    #[test]
    fn over_ten_minutes_warns_and_truncates() {
        // 601 s at 8 kHz resamples past the 10-minute 48 kHz cap.
        let bytes = wav_bytes(8_000, 601.0);
        let out = decode_wav_stereo_48k_report(&bytes, "long.wav").unwrap();
        assert_eq!(out.samples.len(), 48_000 * 600);
        assert_eq!(out.warnings.len(), 1);
        assert!(out.warnings[0].contains("truncated"), "{}", out.warnings[0]);
        // Short clip: no warning.
        let short = decode_wav_stereo_48k_report(&wav_bytes(48_000, 1.0), "s.wav").unwrap();
        assert!(short.warnings.is_empty());
        assert_eq!(short.samples.len(), 48_000);
    }
}
