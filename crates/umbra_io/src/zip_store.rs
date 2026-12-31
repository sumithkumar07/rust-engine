#![forbid(unsafe_code)]

use crate::IoError;

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

pub fn write_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();

    for &(name, data) in entries {
        let name_bytes = name.as_bytes();
        let crc = crc32(data);
        let size = data.len() as u32;
        let offset = out.len() as u32;

        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&size.to_le_bytes());
        cd.extend_from_slice(&size.to_le_bytes());
        cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&offset.to_le_bytes());
        cd.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = cd.len() as u32;
    out.extend_from_slice(&cd);

    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

pub fn read_stored_zip(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, IoError> {
    let mut cur = 0usize;
    let mut out = Vec::new();
    while cur + 4 <= bytes.len() {
        let sig = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        if sig != 0x0403_4b50 {
            break;
        }
        if cur + 30 > bytes.len() {
            return Err(IoError("truncated ZIP local header".into()));
        }
        let method = u16::from_le_bytes(bytes[cur + 8..cur + 10].try_into().unwrap());
        if method != 0 {
            return Err(IoError(format!(
                "unsupported ZIP compression method {method}"
            )));
        }
        let expected_crc = u32::from_le_bytes(bytes[cur + 14..cur + 18].try_into().unwrap());
        let size = u32::from_le_bytes(bytes[cur + 18..cur + 22].try_into().unwrap()) as usize;
        let name_len = u16::from_le_bytes(bytes[cur + 26..cur + 28].try_into().unwrap()) as usize;
        let extra_len = u16::from_le_bytes(bytes[cur + 28..cur + 30].try_into().unwrap()) as usize;
        cur += 30;
        if cur
            .checked_add(name_len)
            .and_then(|n| n.checked_add(extra_len))
            .and_then(|n| n.checked_add(size))
            .is_none_or(|end| end > bytes.len())
        {
            return Err(IoError("truncated ZIP entry payload".into()));
        }
        let name = std::str::from_utf8(&bytes[cur..cur + name_len])
            .map_err(|_| IoError("invalid UTF-8 entry name in ZIP".into()))?
            .to_string();
        cur += name_len + extra_len;
        let data = bytes[cur..cur + size].to_vec();
        if crc32(&data) != expected_crc {
            return Err(IoError(format!("CRC mismatch in ZIP entry '{name}'")));
        }
        cur += size;
        out.push((name, data));
    }
    Ok(out)
}
