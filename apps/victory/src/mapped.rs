//! A file mapped into memory, so archives of any size can be scanned
//! page by page without reading them whole into RAM first.
//!
//! Windows maps the file read-only (`CreateFileMappingW`/`MapViewOfFile`);
//! other systems fall back to a whole read, where the survey runs only on
//! small files anyway.

use std::fs::File;
use std::io;
use std::path::Path;

/// A mapped file. `as_slice` borrows for as long as this lives.
pub(crate) struct Map {
    /// Windows: the mapped view and the mapping handle, released on drop
    /// (the view first, then the handle); `None` for a file with no bytes
    /// to map. Never read: the pair exists for its `Drop`.
    #[cfg(windows)]
    #[allow(dead_code)]
    windows: Option<(View, Handle)>,
    /// The mapped bytes; `'static` is a lie the drop of `windows` hides:
    /// `Map` unmaps before a borrower of `bytes` could outlive it.
    #[cfg(windows)]
    bytes: &'static [u8],
    /// Other systems: the file read whole.
    #[cfg(not(windows))]
    bytes: Vec<u8>,
}

#[cfg(windows)]
struct Handle(*mut std::ffi::c_void);
#[cfg(windows)]
struct View(*const u8);
#[cfg(windows)]
impl Drop for View {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a base returned by `MapViewOfFile` and not
        // unmapped anywhere else; the length is not needed to unmap.
        unsafe { ffi::UnmapViewOfFile(self.0 as *const _) };
    }
}
#[cfg(windows)]
impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a handle returned by `CreateFileMappingW`,
        // closed here and nowhere else. Closing after unmapping is safe.
        unsafe { ffi::CloseHandle(self.0 as *const _) };
    }
}

/// The Windows file-mapping calls, as the raw FFI knows them.
#[cfg(windows)]
mod ffi {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub(crate) fn CreateFileMappingW(
            file: *const c_void,
            attributes: *const c_void,
            protect: u32,
            maximum_size_high: u32,
            maximum_size_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        pub(crate) fn MapViewOfFile(
            mapping: *const c_void,
            access: u32,
            file_offset_high: u32,
            file_offset_low: u32,
            number_of_bytes: usize,
        ) -> *mut c_void;
        pub(crate) fn UnmapViewOfFile(base: *const c_void) -> i32;
        pub(crate) fn CloseHandle(handle: *const c_void) -> i32;
    }
}

#[cfg(windows)]
const PAGE_READONLY: u32 = 0x02;
#[cfg(windows)]
const FILE_MAP_READ: u32 = 0x04;

impl Map {
    /// Maps `path` read-only; the length is that of the file.
    pub(crate) fn open(path: &Path) -> io::Result<Map> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Map::from_file(file, len)
    }

    #[cfg(windows)]
    fn from_file(file: File, len: u64) -> io::Result<Map> {
        use std::os::windows::io::AsRawHandle;
        // A file with no bytes cannot be mapped; there is nothing to scan.
        if len == 0 {
            return Ok(Map {
                windows: None,
                bytes: &[],
            });
        }
        // SAFETY: a handle from `File::as_raw_handle` is a valid file
        // handle, owned by the `File` which outlives the mapping made
        // from it; the name is null (an unnamed mapping) and the maximum
        // size of zero maps the whole file.
        let mapping = unsafe {
            ffi::CreateFileMappingW(
                file.as_raw_handle() as *const _,
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `mapping` is a valid mapping handle just returned;
        // zero bytes maps the whole file, and the offset is zero.
        let view = unsafe { ffi::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
        if view.is_null() {
            let err = io::Error::last_os_error();
            // SAFETY: `mapping` was returned above and is closed nowhere else.
            unsafe { ffi::CloseHandle(mapping) };
            return Err(err);
        }
        // SAFETY: `view` spans `len` readable bytes for as long as the view
        // lives, and it is never written.
        let bytes = unsafe { std::slice::from_raw_parts(view as *const u8, len as usize) };
        Ok(Map {
            // Tuple fields drop left to right: the view unmaps before the
            // mapping handle closes.
            windows: Some((View(view as *const u8), Handle(mapping))),
            bytes,
        })
    }

    #[cfg(not(windows))]
    fn from_file(mut file: File, _len: u64) -> io::Result<Map> {
        use std::io::Read;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Ok(Map { bytes })
    }

    /// The file's bytes, for as long as `self` lives.
    pub(crate) fn as_slice(&self) -> &[u8] {
        #[cfg(windows)]
        {
            self.bytes
        }
        #[cfg(not(windows))]
        {
            &self.bytes
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mapped file reads back byte for byte, and a missing file is an
    /// error and nothing else.
    #[test]
    fn map_reads_back() {
        let path = std::env::temp_dir().join("victory-map-test.bin");
        std::fs::write(&path, b"victory map test bytes").unwrap();
        let map = Map::open(&path).unwrap();
        assert_eq!(map.as_slice(), b"victory map test bytes");
        drop(map);
        std::fs::write(&path, b"").unwrap();
        let empty = Map::open(&path).unwrap();
        assert_eq!(empty.as_slice(), b"");
        drop(empty);
        std::fs::remove_file(&path).unwrap();
        assert!(Map::open(&path).is_err());
    }
}
