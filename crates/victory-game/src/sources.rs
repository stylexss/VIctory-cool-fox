//! Shader containers in an engine file: deflate-packed SGD5 records and
//! uncompressed DXBC containers. This is the read-only source scan used by the
//! offline pre-build and by runtime pipeline deserialization.

use std::borrow::Cow;

use crate::sgd5::{self, Record};

/// A container in a file, as stored or packed in a record.
#[derive(Debug, Clone, Copy)]
pub enum Source<'a> {
    Raw { offset: usize, data: &'a [u8] },
    Packed(Record<'a>),
}

impl<'a> Source<'a> {
    /// The container bytes, limited to the size their DXBC header declares.
    pub fn bytes(&self) -> Option<Cow<'a, [u8]>> {
        match self {
            Source::Raw { data, .. } => {
                let total = u32::from_le_bytes(data.get(0x18..0x1c)?.try_into().ok()?) as usize;
                (total >= 0x20 && total <= data.len()).then(|| Cow::Borrowed(&data[..total]))
            }
            Source::Packed(record) => record.unpack().map(Cow::Owned),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Source::Raw { offset, .. } => format!("@{offset:#x}"),
            Source::Packed(record) => {
                format!("@{:#x} {}", record.offset, record.name.unwrap_or("?"))
            }
        }
    }
}

/// Every packed record and every plausibly bounded raw DXBC container in a
/// file. Full validation (parts, native programs) is left to the caller.
pub fn sources(file: &[u8]) -> Vec<Source<'_>> {
    let mut out = Vec::new();
    if sgd5::is_sgd5(file) {
        out.extend(sgd5::records(file).map(Source::Packed));
    }
    out.extend(
        memchr::memmem::find_iter(file, b"DXBC")
            .filter(|&offset| {
                file.get(offset..offset + 0x20).is_some_and(|head| {
                    let total = u32::from_le_bytes(head[0x18..0x1c].try_into().unwrap()) as usize;
                    total >= 0x20 && total <= file.len() - offset
                })
            })
            .map(|offset| Source::Raw {
                offset,
                data: &file[offset..],
            }),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_container(body: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0u8; 0x20];
        bytes[..4].copy_from_slice(b"DXBC");
        let total = (bytes.len() + body.len()) as u32;
        bytes[0x18..0x1c].copy_from_slice(&total.to_le_bytes());
        bytes.extend(body);
        bytes
    }

    #[test]
    fn raw_containers_are_bounded_and_corrupt_headers_are_skipped() {
        let first = raw_container(b"first");
        let second = raw_container(b"second");
        let mut file = vec![0x5a; 7];
        file.extend(&first);
        file.extend([0; 3]);
        file.extend(&second);
        let mut found = Vec::new();
        for source in sources(&file) {
            if let Some(bytes) = source.bytes() {
                found.push(bytes);
            }
        }
        assert_eq!(
            found,
            [
                Cow::Borrowed(first.as_slice()),
                Cow::Borrowed(second.as_slice())
            ]
        );

        let mut bad = first;
        bad[0x18..0x1c].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(sources(&bad).is_empty());
    }
}
