//! The DXBC container: a header, then a table of FourCC-tagged parts.
//!
//! ```text
//! 0x00  "DXBC"
//! 0x04  digest[16]
//! 0x14  version major u16, minor u16
//! 0x18  total size u32
//! 0x1C  part count u32
//! 0x20  part offsets u32[count]
//! part: fourcc[4], size u32, data[size]
//! ```

use crate::ShaderError;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct FourCC(pub [u8; 4]);

impl FourCC {
    pub const DXIL: FourCC = FourCC(*b"DXIL");
    /// Native code another compiler made, in place of `DXIL` (VIctory upstream 0b35b7f).
    pub const ACCC: FourCC = FourCC(*b"ACCC");
    pub const STAT: FourCC = FourCC(*b"STAT");
    pub const RTS0: FourCC = FourCC(*b"RTS0");
    pub const PSV0: FourCC = FourCC(*b"PSV0");
    pub const ISG1: FourCC = FourCC(*b"ISG1");
    pub const OSG1: FourCC = FourCC(*b"OSG1");
    /// Per-primitive outputs of a mesh shader.
    pub const PSG1: FourCC = FourCC(*b"PSG1");
    pub const SFI0: FourCC = FourCC(*b"SFI0");
    pub const HASH: FourCC = FourCC(*b"HASH");
    pub const ILDB: FourCC = FourCC(*b"ILDB");
    pub const ILDN: FourCC = FourCC(*b"ILDN");
}

impl std::fmt::Debug for FourCC {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self)
    }
}

impl std::fmt::Display for FourCC {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for &b in &self.0 {
            let c = if b.is_ascii_graphic() { b as char } else { '.' };
            write!(f, "{c}")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Part<'a> {
    pub fourcc: FourCC,
    /// Offset of the part header within the container.
    pub offset: usize,
    pub data: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct Container<'a> {
    pub digest: [u8; 16],
    pub version: (u16, u16),
    pub parts: Vec<Part<'a>>,
}

const HEADER_SIZE: usize = 0x20;
const MAX_PARTS: usize = 256;

impl<'a> Container<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, ShaderError> {
        if data.len() < HEADER_SIZE || &data[0..4] != b"DXBC" {
            return Err(ShaderError::NotDxbc);
        }
        let digest = data[4..20].try_into().expect("16 bytes");
        let version = (u16_at(data, 0x14)?, u16_at(data, 0x16)?);
        let total = u32_at(data, 0x18)? as usize;
        if total > data.len() || total < HEADER_SIZE {
            return Err(ShaderError::Malformed("container size disagrees with data"));
        }
        let data = &data[..total];
        let count = u32_at(data, 0x1C)? as usize;
        if count > MAX_PARTS {
            return Err(ShaderError::Malformed("implausible part count"));
        }
        let mut parts = Vec::with_capacity(count);
        for i in 0..count {
            let offset = u32_at(data, HEADER_SIZE + 4 * i)? as usize;
            let fourcc = FourCC(
                data.get(offset..offset + 4)
                    .ok_or(ShaderError::Malformed("part header out of bounds"))?
                    .try_into()
                    .expect("4 bytes"),
            );
            let size = u32_at(data, offset + 4)? as usize;
            let body = data
                .get(offset + 8..offset + 8 + size)
                .ok_or(ShaderError::Malformed("part data out of bounds"))?;
            parts.push(Part {
                fourcc,
                offset,
                data: body,
            });
        }
        Ok(Container {
            digest,
            version,
            parts,
        })
    }

    pub fn part(&self, fourcc: FourCC) -> Option<&Part<'a>> {
        self.parts.iter().find(|p| p.fourcc == fourcc)
    }
}

pub(crate) fn u16_at(data: &[u8], at: usize) -> Result<u16, ShaderError> {
    data.get(at..at + 2)
        .map(|b| u16::from_le_bytes(b.try_into().expect("2 bytes")))
        .ok_or(ShaderError::Malformed("truncated"))
}

pub(crate) fn u32_at(data: &[u8], at: usize) -> Result<u32, ShaderError> {
    data.get(at..at + 4)
        .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
        .ok_or(ShaderError::Malformed("truncated"))
}

pub(crate) fn u64_at(data: &[u8], at: usize) -> Result<u64, ShaderError> {
    data.get(at..at + 8)
        .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
        .ok_or(ShaderError::Malformed("truncated"))
}

/// Builds a container from parts. Sizes come from our own encoder; use
/// [`try_build`] for data that came from outside the process.
pub fn build(parts: &[(FourCC, &[u8])]) -> Vec<u8> {
    try_build(parts).expect("DXBC parts fit in a container")
}

/// Builds a checked DXBC container, rejecting sizes the format cannot hold.
pub fn try_build(parts: &[(FourCC, &[u8])]) -> Result<Vec<u8>, ShaderError> {
    if parts.len() > MAX_PARTS {
        return Err(ShaderError::Malformed("implausible part count"));
    }
    let table = HEADER_SIZE
        .checked_add(
            parts
                .len()
                .checked_mul(4)
                .ok_or(ShaderError::Malformed("part table too large"))?,
        )
        .ok_or(ShaderError::Malformed("part table too large"))?;
    let total = parts.iter().try_fold(table, |total, (_, data)| {
        total
            .checked_add(8)
            .and_then(|n| n.checked_add(data.len()))
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or(ShaderError::Malformed("container too large"))
    })?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| ShaderError::Malformed("container allocation failed"))?;
    out.resize(total, 0);
    out[..4].copy_from_slice(b"DXBC");
    out[4..20].fill(0);
    out[0x14..0x16].copy_from_slice(&1u16.to_le_bytes());
    out[0x18..0x1c].copy_from_slice(&(total as u32).to_le_bytes());
    out[0x1c..0x20].copy_from_slice(&(parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (i, (_, data)) in parts.iter().enumerate() {
        out[HEADER_SIZE + 4 * i..HEADER_SIZE + 4 * (i + 1)]
            .copy_from_slice(&(offset as u32).to_le_bytes());
        offset += 8 + data.len();
    }
    for (i, (fourcc, data)) in parts.iter().enumerate() {
        let offset = u32::from_le_bytes(
            out[HEADER_SIZE + 4 * i..HEADER_SIZE + 4 * (i + 1)]
                .try_into()
                .expect("four bytes"),
        ) as usize;
        out[offset..offset + 4].copy_from_slice(&fourcc.0);
        out[offset + 4..offset + 8].copy_from_slice(&(data.len() as u32).to_le_bytes());
        out[offset + 8..offset + 8 + data.len()].copy_from_slice(data);
    }
    Ok(out)
}

/// Wraps a serialized FSPX native compute program in the `ACCC` container the
/// shader translator already consumes.
pub fn build_accc(part: &[u8]) -> Result<Vec<u8>, ShaderError> {
    if !part.starts_with(b"FSPX") {
        return Err(ShaderError::Malformed("ACCC part is not FSPX"));
    }
    try_build(&[(FourCC::ACCC, part)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_parts() {
        let bytes = build(&[(FourCC::SFI0, &[1, 2, 3, 4]), (FourCC::HASH, &[9; 20])]);
        let c = Container::parse(&bytes).unwrap();
        assert_eq!(c.parts.len(), 2);
        assert_eq!(c.part(FourCC::SFI0).unwrap().data, &[1, 2, 3, 4]);
        assert_eq!(c.part(FourCC::HASH).unwrap().data.len(), 20);
        assert!(c.part(FourCC::DXIL).is_none());
    }

    #[test]
    fn builds_a_checked_accc_container() {
        let part = b"FSPX synthetic payload";
        let bytes = build_accc(part).unwrap();
        let c = Container::parse(&bytes).unwrap();
        assert_eq!(c.parts.len(), 1);
        assert_eq!(c.part(FourCC::ACCC).unwrap().data, part);
        assert!(c.part(FourCC::DXIL).is_none());
        assert!(build_accc(b"not FSPX").is_err());
        assert!(try_build(&vec![(FourCC::HASH, &[][..]); MAX_PARTS + 1]).is_err());
    }

    #[test]
    fn rejects_bad_input() {
        assert_eq!(Container::parse(b"nope").unwrap_err(), ShaderError::NotDxbc);
        let mut bytes = build(&[(FourCC::SFI0, &[0; 8])]);
        let last = bytes.len() - 1;
        bytes[0x20] = 0xFF; // corrupt the first part offset
        assert!(Container::parse(&bytes).is_err());
        bytes.truncate(last);
        assert!(Container::parse(&bytes).is_err());
    }
}
