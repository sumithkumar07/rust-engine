#![forbid(unsafe_code)]

use std::fmt;

use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};

pub mod audio;
pub mod fbx;
pub mod gltf;
pub mod obj;
pub mod package;
pub mod ply;
pub mod stl;
pub mod threemf;
pub mod usd;
pub mod volume;
pub mod zip_store;

pub use audio::{
    decode_wav_stereo_48k, decode_wav_stereo_48k_report, encode_wav_pcm16_bytes,
    measure_bs1770_lufs, mix_audio_timeline, read_wav_stereo_48k, read_wav_stereo_48k_report,
    synthesize_sfx, write_wav_pcm16, AudioClipSpec, AudioSource, AudioSynthKind, MixedAudio,
    WavDecode, MAX_WAV_SECONDS, MIX_SAMPLE_RATE,
};
pub use fbx::{export_fbx, import_fbx};
pub use gltf::{
    export_glb, import_gltf, ImportedAsset, ImportedLight, ImportedLightKind, ImportedMaterial,
    ImportedMesh,
};
pub use obj::{export_obj, import_obj};
pub use package::{pack_scene, verify_and_unpack, PackageReport};
pub use ply::{export_ply, import_ply};
pub use stl::{export_stl, import_stl};
pub use threemf::export_3mf;
pub use usd::{export_usda, export_usdc, import_usd};
pub use volume::{
    export_alembic_cache, export_vdb_grid, import_alembic_cache, import_vdb_grid, VoxelGrid,
};

#[derive(Debug)]
pub struct IoError(pub String);

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for IoError {}

pub fn write_png_rgb(path: &str, width: u32, height: u32, pixels: &[u8]) -> Result<(), IoError> {
    if pixels.len() != (width as usize) * (height as usize) * 3 {
        return Err(IoError(format!(
            "pixel buffer size {} does not match {width}x{height} RGB",
            pixels.len()
        )));
    }
    // Fast compression + borrowed pixels: PNG encode was the dominant
    // short-sequence cost; pixels are identical, only file bytes differ.
    let file = std::fs::File::create(path)
        .map_err(|e| IoError(format!("failed to write '{path}': {e}")))?;
    let enc = PngEncoder::new_with_quality(
        std::io::BufWriter::new(file),
        CompressionType::Fast,
        FilterType::Adaptive,
    );
    enc.write_image(pixels, width, height, ExtendedColorType::Rgb8)
        .map_err(|e| IoError(format!("failed to write '{path}': {e}")))
}

pub fn read_texture_rgba32f(path: &str, srgb: bool) -> Result<(u32, u32, Vec<[f32; 4]>), IoError> {
    let img =
        image::open(path).map_err(|e| IoError(format!("cannot decode image '{path}': {e}")))?;
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 || w > 8192 || h > 8192 {
        return Err(IoError(format!(
            "texture '{path}' dimensions {w}x{h} outside 1..=8192"
        )));
    }
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_hdr = matches!(ext.as_str(), "exr" | "hdr");
    let rgba = img.to_rgba32f();
    let mut pixels = Vec::with_capacity((w as usize) * (h as usize));
    for p in rgba.pixels() {
        let [mut r, mut g, mut b, a] = p.0;
        if srgb && !is_hdr {
            r = srgb_to_linear(r);
            g = srgb_to_linear(g);
            b = srgb_to_linear(b);
        }
        pixels.push([r.max(0.0), g.max(0.0), b.max(0.0), a.clamp(0.0, 1.0)]);
    }
    Ok((w, h, pixels))
}

fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    let mut padded = bytes.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for v in h {
        out.push_str(&format!("{v:08x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_reference() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn png_roundtrip() {
        let path = std::env::temp_dir().join("umbra_io_roundtrip.png");
        let path_str = path.to_string_lossy().to_string();
        let pixels = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 64, 32];
        write_png_rgb(&path_str, 2, 2, &pixels).unwrap();
        let img = image::open(&path).unwrap().to_rgb8();
        assert_eq!(img.dimensions(), (2, 2));
        assert_eq!(img.as_raw(), &pixels);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn texture_loads_png_with_srgb_and_linear() {
        let path = std::env::temp_dir().join("umbra_io_tex.png");
        let path_str = path.to_string_lossy().to_string();
        let pixels = vec![128u8, 255, 0, 255, 0, 128, 128, 255];
        write_png_rgb(&path_str, 2, 1, &[128, 255, 0, 255, 0, 128]).unwrap();
        let _ = pixels;
        let (w, h, lin) = read_texture_rgba32f(&path_str, true).unwrap();
        assert_eq!((w, h), (2, 1));
        assert!(lin[0][0] < 0.25 && lin[0][0] > 0.18);
        assert!((lin[0][1] - 1.0).abs() < 1e-4);

        let (_, _, raw) = read_texture_rgba32f(&path_str, false).unwrap();
        assert!((raw[0][0] - (128.0 / 255.0)).abs() < 1e-3);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn texture_loads_exr_hdr_linearly() {
        let path = std::env::temp_dir().join("umbra_io_hdr.exr");
        let path_str = path.to_string_lossy().to_string();
        let raw = vec![4.5f32, 0.25, 12.0, 1.0, 0.5, 1.5, 0.0, 1.0];
        let img = image::Rgba32FImage::from_raw(2, 1, raw).unwrap();
        image::DynamicImage::ImageRgba32F(img).save(&path).unwrap();

        let (w, h, px) = read_texture_rgba32f(&path_str, true).unwrap();
        assert_eq!((w, h), (2, 1));
        assert!((px[0][0] - 4.5).abs() < 1e-3);
        assert!((px[0][2] - 12.0).abs() < 1e-2);
        assert!((px[1][1] - 1.5).abs() < 1e-3);
        let _ = std::fs::remove_file(&path);
    }
}
